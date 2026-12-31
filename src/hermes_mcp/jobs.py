"""Run-backed job store for async `hermes_ask` calls, with a durable JSONL log.

When a caller invokes `hermes_ask(prompt, async_mode=True)`, the server
records a job, returns its id immediately, and a watcher thread starts a
Hermes gateway run (`POST /v1/runs`) and polls `GET /v1/runs/{run_id}` until
it settles. The caller polls `hermes_check(job_id)` to retrieve the result, or
calls `hermes_cancel(job_id)` to stop the run and release the result.

Job records carry `hermes_run_id` (the gateway run they wrap) and `run_status`
(the last status we saw from `get_run`), so `hermes_cancel` knows whether to
interrupt with `/stop` (running) or `/cancel` (queued).

Durability: when constructed with a `log_path` (the server passes
`Config.job_log_path`, default `./jobs.jsonl`, override `HERMES_MCP_JOB_LOG`),
every state change is appended as one JSON object per line, and the log is
reloaded on construction — later lines win, then the TTL reap and `max_jobs`
cap apply. In-memory state stays the hot path: reads never touch the disk,
and a failed append degrades to a warning rather than failing the job.
`reset_all` truncates the log so a restart cannot resurrect a wiped queue.
`JobStore()` with no `log_path` (the test default) never touches the disk.

About cancellation: `mark_cancelled` is still a **local tombstone** — it
updates this server's bookkeeping so `hermes_check` returns `status:
cancelled`, and `mark_completed`/`mark_failed` refuse to overwrite a terminal
status (so a late-finishing watcher can't undo a cancellation). Actually
interrupting the gateway run is the caller's job (see `server.hermes_cancel`,
which calls `stop_run`/`cancel_queued_run` first). A run stopped remotely
settles as `cancelled`, and the watcher's `mark_cancelled` then no-ops.

Time bookkeeping uses `time.time()` (wall clock, epoch seconds) so the
values can be surfaced to callers via `to_dict()`. The TTL reap accepts the
small risk of system-clock jumps in exchange for code simplicity — this is a
personal MCP bridge, not a billing system.

Thread-safety: all reads and writes happen under a single `threading.Lock`.
Mutations are short (dict updates plus one small file append), so contention
is negligible.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import IO, Literal

logger = logging.getLogger(__name__)
JobStatus = Literal["pending", "running", "completed", "failed", "cancelled", "unknown"]

TERMINAL_STATUSES: frozenset[JobStatus] = frozenset({"completed", "failed", "cancelled"})
_VALID_STATUSES: frozenset[str] = frozenset(
    ("pending", "running", "completed", "failed", "cancelled", "unknown")
)

DEFAULT_TTL_SECONDS = 24 * 60 * 60
MAX_JOBS = 1000


@dataclass
class Job:
    """A single async hermes_ask call, backed by one gateway run."""

    job_id: str
    created_at: float
    status: JobStatus = "pending"
    result: str | None = None
    error: str | None = None
    finished_at: float | None = None
    prompt_chars: int = 0
    session_id: str | None = None
    # Gateway run this job wraps (None until start_run succeeds) and the last
    # run status we observed (queued/running/... — drives stop-vs-cancel).
    hermes_run_id: str | None = None
    run_status: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serializable shape returned to the MCP client.

        Always includes `job_id`, `status`, `created_at`, `prompt_chars`.
        Includes `session_id`, `hermes_run_id`, and `run_status` only when
        set, `finished_at` only when terminal, and `result`/`error` only when
        applicable.
        """
        d: dict[str, object] = {
            "job_id": self.job_id,
            "status": self.status,
            "created_at": self.created_at,
            "prompt_chars": self.prompt_chars,
        }
        if self.session_id is not None:
            d["session_id"] = self.session_id
        if self.hermes_run_id is not None:
            d["hermes_run_id"] = self.hermes_run_id
        if self.run_status is not None:
            d["run_status"] = self.run_status
        if self.finished_at is not None:
            d["finished_at"] = self.finished_at
        if self.result is not None:
            d["result"] = self.result
        if self.error is not None:
            d["error"] = self.error
        return d

    def to_record(self) -> dict[str, object]:
        """Full-state snapshot for the JSONL log (every field, nulls included),
        so a reload reconstructs the job exactly."""
        return {
            "job_id": self.job_id,
            "created_at": self.created_at,
            "status": self.status,
            "result": self.result,
            "error": self.error,
            "finished_at": self.finished_at,
            "prompt_chars": self.prompt_chars,
            "session_id": self.session_id,
            "hermes_run_id": self.hermes_run_id,
            "run_status": self.run_status,
        }


def _opt_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _opt_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def job_from_record(record: object) -> Job | None:
    """Rebuild a `Job` from one JSONL snapshot, or None if unusable.

    Malformed lines (crash-truncated writes, hand edits) are skipped by the
    caller rather than aborting the whole reload.
    """
    if not isinstance(record, dict):
        return None
    job_id = record.get("job_id")
    if not isinstance(job_id, str) or not job_id:
        return None
    created_at = _opt_float(record.get("created_at"))
    if created_at is None:
        return None
    status = record.get("status")
    if status not in _VALID_STATUSES:
        return None
    prompt_chars = record.get("prompt_chars")
    return Job(
        job_id=job_id,
        created_at=created_at,
        status=status,
        result=_opt_str(record.get("result")),
        error=_opt_str(record.get("error")),
        finished_at=_opt_float(record.get("finished_at")),
        prompt_chars=prompt_chars if isinstance(prompt_chars, int) else 0,
        session_id=_opt_str(record.get("session_id")),
        hermes_run_id=_opt_str(record.get("hermes_run_id")),
        run_status=_opt_str(record.get("run_status")),
    )


@dataclass
class JobStore:
    """Thread-safe store of `Job` records: memory is the hot path, the JSONL
    log (optional) makes state survive restarts.

    `ttl_seconds` controls how long terminal jobs stay queryable; expired
    entries are reaped lazily on the next `get`/`create` call (no background
    sweeper, no extra thread to manage).
    """

    ttl_seconds: int = DEFAULT_TTL_SECONDS
    max_jobs: int = MAX_JOBS
    log_path: str | None = None
    _jobs: dict[str, Job] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        if self.log_path:
            with self._lock:
                self._reload_locked()

    def create(self, prompt_chars: int = 0, session_id: str | None = None) -> Job:
        """Allocate a new pending job and return it."""
        now = time.time()
        with self._lock:
            self._reap_locked(now)
            if len(self._jobs) >= self.max_jobs:
                # Refuse rather than silently evicting in-flight work.
                raise RuntimeError(
                    f"job store at capacity ({self.max_jobs}); "
                    "wait for jobs to complete or restart the server"
                )
            if self._jobs:
                newest = max(job.created_at for job in self._jobs.values())
                if now <= newest:
                    # Strictly increasing created_at keeps "newest first"
                    # listings and per-session "last job" well-defined even
                    # when two jobs land inside one clock tick.
                    now = newest + 1e-6
            job = Job(
                job_id=uuid.uuid4().hex,
                created_at=now,
                prompt_chars=prompt_chars,
                session_id=session_id,
            )
            self._jobs[job.job_id] = job
            self._append_locked(job)
            return job

    def get(self, job_id: str) -> Job | None:
        """Look up a job by id. Returns `None` if unknown or already reaped."""
        now = time.time()
        with self._lock:
            self._reap_locked(now)
            return self._jobs.get(job_id)

    def mark_running(self, job_id: str) -> None:
        """Transition pending -> running. Refuses to rewind from terminal states."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if job.status == "pending":
                job.status = "running"
                self._append_locked(job)

    def attach_run(self, job_id: str, run_id: str) -> bool:
        """Record the gateway run id on the job. Returns True if stored.

        Records even on an already-cancelled job: a cancel can race the
        run's admission, and dropping the id would orphan a live run. No-op
        for unknown ids (reset raced the watcher).
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if job.hermes_run_id == run_id:
                return False
            job.hermes_run_id = run_id
            self._append_locked(job)
            return True

    def update_run_status(self, job_id: str, run_status: str) -> bool:
        """Store the last observed gateway run status. Returns True if changed.

        Unchanged values are not re-appended, so a long `running` phase does
        not grow the log.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.run_status == run_status:
                return False
            job.run_status = run_status
            self._append_locked(job)
            return True

    def mark_completed(self, job_id: str, result: str) -> bool:
        """Stash a successful result. No-op if the job is already terminal
        (e.g. cancelled). Returns True if the state changed."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status in TERMINAL_STATUSES:
                return False
            job.status = "completed"
            job.result = result
            job.finished_at = time.time()
            self._append_locked(job)
            return True

    def mark_failed(self, job_id: str, error: str) -> bool:
        """Stash a failure. No-op if the job is already terminal. Returns
        True if the state changed."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status in TERMINAL_STATUSES:
                return False
            job.status = "failed"
            job.error = error
            job.finished_at = time.time()
            self._append_locked(job)
            return True

    def mark_cancelled(self, job_id: str) -> bool:
        """Mark a job as cancelled (tombstone). No-op if unknown or already
        terminal. Returns True if the state changed.

        Important: does NOT itself stop the gateway run — callers interrupt
        the run remotely first (see `server.hermes_cancel`). This only pins
        the local bookkeeping so a late result cannot resurrect the job.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status in TERMINAL_STATUSES:
                return False
            job.status = "cancelled"
            job.finished_at = time.time()
            self._append_locked(job)
            return True

    def list_jobs(
        self,
        session_id: str | None = None,
        status: str | None = None,
    ) -> list[Job]:
        """Snapshot of jobs, newest first, optionally filtered by `session_id`
        and/or `status`. `None` means "no filter" for either."""
        now = time.time()
        with self._lock:
            self._reap_locked(now)
            jobs = [
                job
                for job in self._jobs.values()
                if (session_id is None or job.session_id == session_id)
                and (status is None or job.status == status)
            ]
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs

    def sessions_summary(self) -> list[dict[str, object]]:
        """One entry per session_id seen: `{"session_id", "job_count",
        "last_status"}` — `last_status` is the status of that session's most
        recently created job. Most recently active session first."""
        now = time.time()
        with self._lock:
            self._reap_locked(now)
            best: dict[str, Job] = {}
            counts: dict[str, int] = {}
            for job in self._jobs.values():
                if job.session_id is None:
                    continue
                counts[job.session_id] = counts.get(job.session_id, 0) + 1
                current = best.get(job.session_id)
                if current is None or job.created_at > current.created_at:
                    best[job.session_id] = job
        summary: list[dict[str, object]] = [
            {
                "session_id": sid,
                "job_count": counts[sid],
                "last_status": best[sid].status,
            }
            for sid in best
        ]
        summary.sort(key=lambda entry: best[str(entry["session_id"])].created_at, reverse=True)
        return summary

    def reset_all(self) -> tuple[int, dict[JobStatus, int]]:
        """Drop every job from the store (and truncate the JSONL log).
        Returns `(cleared, by_status)`.

        Expired terminal jobs are reaped first (matching `create`/`get`) so
        the returned counts reflect only jobs that were actually live in the
        store when the caller asked — not zombies waiting for the next
        lazy-reap pass.

        Like `mark_cancelled`, this does NOT stop any in-flight gateway runs.
        Watchers whose jobs were wiped will find an unknown id on their next
        store access and exit without resurrecting anything.

        Intended for clearing a stuck or cluttered queue when the operator
        wants a clean slate without restarting the server process.
        """
        now = time.time()
        with self._lock:
            self._reap_locked(now)
            by_status: dict[JobStatus, int] = {}
            for job in self._jobs.values():
                by_status[job.status] = by_status.get(job.status, 0) + 1
            cleared = len(self._jobs)
            self._jobs.clear()
            if cleared:
                self._truncate_log_locked()
        if cleared:
            logger.info("job store reset: cleared %d job(s) by_status=%s", cleared, by_status)
        return cleared, by_status

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def _reap_locked(self, now: float) -> None:
        """Drop terminal jobs older than `ttl_seconds`. Caller must hold the lock."""
        cutoff = now - self.ttl_seconds
        stale = [
            jid
            for jid, job in self._jobs.items()
            if job.finished_at is not None and job.finished_at < cutoff
        ]
        for jid in stale:
            del self._jobs[jid]
        if stale:
            logger.debug("job store reaped %d expired job(s)", len(stale))

    # --- JSONL log -------------------------------------------------------------

    def _append_locked(self, job: Job) -> None:
        """Append one full-state snapshot line for `job`. Caller must hold the
        lock. A failed append logs a warning and degrades to in-memory-only
        (durability must never take the live queue down)."""
        if not self.log_path:
            return
        try:
            line = json.dumps(job.to_record(), ensure_ascii=False)
            with open(self.log_path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError as exc:
            logger.warning("failed to persist job %s to %s: %s", job.job_id, self.log_path, exc)

    def _truncate_log_locked(self) -> None:
        """Empty the log after a reset. Caller must hold the lock."""
        if not self.log_path:
            return
        try:
            with open(self.log_path, "w", encoding="utf-8"):
                pass
        except OSError as exc:
            logger.warning("failed to truncate job log %s: %s", self.log_path, exc)

    def _reload_locked(self) -> None:
        """Load the JSONL log into memory. Caller must hold the lock.

        Later lines win (each is a full snapshot), malformed lines are
        skipped, expired terminal jobs are dropped, and `max_jobs` caps the
        result keeping the newest entries.
        """
        path = self.log_path
        if not path or not os.path.exists(path):
            return
        loaded: dict[str, Job] = {}
        skipped = 0
        try:
            handle: IO[str] = open(path, encoding="utf-8")
        except OSError as exc:
            logger.warning("failed to open job log %s: %s", path, exc)
            return
        with handle:
            for record in _iter_records(handle):
                job = job_from_record(record)
                if job is None:
                    skipped += 1
                    continue
                loaded[job.job_id] = job
        if skipped:
            logger.warning("job log %s: skipped %d malformed line(s)", path, skipped)
        now = time.time()
        live = [
            job
            for job in loaded.values()
            if job.finished_at is None or job.finished_at >= now - self.ttl_seconds
        ]
        if len(live) > self.max_jobs:
            live.sort(key=lambda j: j.created_at, reverse=True)
            live = live[: self.max_jobs]
        self._jobs = {job.job_id: job for job in live}
        if loaded:
            logger.info("reloaded %d job(s) from %s", len(self._jobs), path)


def _iter_records(handle: IO[str]) -> Iterator[object]:
    """Yield the parsed JSON object for each non-blank line; undecodable
    lines (crash-truncated writes, hand edits) yield None so the caller can
    count them as skipped."""
    for raw in handle:
        line = raw.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            logger.debug("skipping malformed job log line: %s", exc)
            record = None
        yield record
