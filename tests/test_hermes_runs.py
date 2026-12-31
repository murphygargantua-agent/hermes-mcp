"""Runs-backend integration tests against a scripted fake Hermes client.

No network: `FakeHermesClient` implements the same surface the server drives
(`start_run` / `get_run` / `stop_run` / `cancel_queued_run` / `ask`) and
records every call. Covers run start/poll to completion, per-session
serialization vs. cross-session parallelism, real stop-on-cancel (including
the /cancel -> /stop 409 fallback), durable JSONL reload across a simulated
restart, and the hermes_sessions_list / hermes_jobs_list tools.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

from hermes_mcp.config import Config
from hermes_mcp.hermes_client import HermesAPIError, HermesError
from hermes_mcp.jobs import JobStore
from hermes_mcp.server import build_app

VALID_ENV: dict[str, str] = {
    "OAUTH_CLIENT_ID": "hermes-mcp-runs-test",
    "OAUTH_CLIENT_SECRET": "x" * 32,
    "OAUTH_ISSUER_URL": "https://hermes.example.com",
    "HERMES_API_KEY": "k" * 32,
}

TERMINAL = frozenset({"completed", "failed", "cancelled"})


def _config() -> Config:
    return Config.from_env(VALID_ENV)


class FakeHermesClient:
    """Scripted `/v1/runs` double; every call is recorded, nothing hits the network.

    Each started run walks a status script queued with `script()`; the last
    entry repeats forever. An optional `hold` pins the run at a fixed status
    until an Event is set (a long-running run). `stop_run` settles the run as
    `cancelled`; `cancel_queued_run` only accepts a run that is still `queued`
    and answers 409 otherwise — mirroring the real gateway.
    """

    def __init__(self) -> None:
        self.starts: list[tuple[str, str | None]] = []
        self.asks: list[tuple[str, str | None]] = []
        self.stops: list[str] = []
        self.cancels: list[str] = []
        self.events: list[tuple[str, str]] = []
        # Number of upcoming get_run calls to fail with a transient HermesError.
        self.poll_failures = 0
        self.default_output = "ok"
        self._counter = 0
        self._scripts: dict[str, list[dict[str, object]]] = {}
        self._idx: dict[str, int] = {}
        self._current: dict[str, str] = {}
        self._holds: dict[str, tuple[str, threading.Event]] = {}
        self._pending_scripts: list[list[dict[str, object]]] = []
        self._pending_holds: list[tuple[str, threading.Event] | None] = []

    # --- test-facing controls ---------------------------------------------------

    def script(
        self,
        *statuses: dict[str, object],
        hold: tuple[str, threading.Event] | None = None,
    ) -> None:
        """Queue a status script (and optional hold) for the NEXT started run.
        With no statuses, queues the default immediate-completion script."""
        entries = list(statuses) or [{"status": "completed", "output": self.default_output}]
        self._pending_scripts.append(entries)
        self._pending_holds.append(hold)

    # --- HermesClient surface ---------------------------------------------------

    def ask(
        self, prompt: str, session_id: str | None = None, toolsets: list[str] | None = None
    ) -> str:
        del toolsets
        self.asks.append((prompt, session_id))
        return "sync answer"

    def start_run(self, prompt: str, session_id: str | None = None) -> str:
        self._counter += 1
        run_id = f"run_{self._counter}"
        self.starts.append((prompt, session_id))
        self.events.append(("start", run_id))
        if self._pending_scripts:
            script = self._pending_scripts.pop(0)
            hold = self._pending_holds.pop(0)
        else:
            script = [{"status": "completed", "output": self.default_output}]
            hold = None
        self._scripts[run_id] = script
        self._idx[run_id] = 0
        self._current[run_id] = str(script[0].get("status", "queued"))
        if hold is not None:
            self._holds[run_id] = hold
        return run_id

    def get_run(self, run_id: str) -> dict[str, object]:
        if self.poll_failures > 0:
            self.poll_failures -= 1
            raise HermesError("hermes gateway request failed: transient blip")
        hold = self._holds.get(run_id)
        if hold is not None and not hold[1].is_set():
            self._current[run_id] = hold[0]
            return {"run_id": run_id, "object": "hermes.run", "status": hold[0]}
        script = self._scripts[run_id]
        idx = min(self._idx[run_id], len(script) - 1)
        self._idx[run_id] = idx + 1
        payload = dict(script[idx])
        run_status = str(payload.get("status"))
        self._current[run_id] = run_status
        if run_status in TERMINAL:
            self.events.append(("terminal", run_id))
        return {"run_id": run_id, "object": "hermes.run", **payload}

    def stop_run(self, run_id: str) -> dict[str, object]:
        self.stops.append(run_id)
        self._settle_cancelled(run_id)
        return {"run_id": run_id, "status": "stopping"}

    def cancel_queued_run(self, run_id: str) -> dict[str, object]:
        self.cancels.append(run_id)
        if self._current.get(run_id) != "queued":
            raise HermesAPIError(
                "hermes gateway returned HTTP 409; see DEBUG logs for the response body.",
                status_code=409,
                code="run_not_cancellable",
            )
        self._settle_cancelled(run_id)
        return {"run_id": run_id, "status": "cancelled"}

    def _settle_cancelled(self, run_id: str) -> None:
        self._scripts[run_id] = [{"status": "cancelled"}]
        self._idx[run_id] = 0
        self._current[run_id] = "cancelled"
        self._holds.pop(run_id, None)


# --- helpers -------------------------------------------------------------------


def _build(fake: FakeHermesClient, jobs: JobStore) -> object:
    """build_app wired to the fake with a fast watcher poll cadence."""
    return build_app(_config(), fake, jobs=jobs, run_poll_interval=0.01)


def _tool(mcp: object, name: str) -> Callable[..., str]:
    tool = mcp._tool_manager.get_tool(name)  # type: ignore[attr-defined]
    assert tool is not None, f"tool {name} not registered"
    fn = tool.fn
    assert callable(fn)
    return fn  # type: ignore[no-any-return]


def _wait_for(predicate: Callable[[], bool], message: str, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out after {timeout}s waiting for: {message}")


def _await_job(jobs: JobStore, job_id: str, timeout: float = 2.0) -> None:
    _wait_for(
        lambda: (job := jobs.get(job_id)) is not None and job.status in TERMINAL,
        f"job {job_id} to finish",
        timeout,
    )


def _await_run_status(jobs: JobStore, job_id: str, run_status: str, timeout: float = 2.0) -> None:
    _wait_for(
        lambda: (job := jobs.get(job_id)) is not None and job.run_status == run_status,
        f"job {job_id} run_status == {run_status!r}",
        timeout,
    )


def _await_attached_run(jobs: JobStore, job_id: str, timeout: float = 2.0) -> str:
    result: list[str] = []

    def attached() -> bool:
        job = jobs.get(job_id)
        if job is not None and job.hermes_run_id:
            result.append(job.hermes_run_id)
            return True
        return False

    _wait_for(attached, f"job {job_id} to attach its run")
    return result[0]


# --- registration + descriptions -----------------------------------------------


def test_new_tools_registered_and_cancel_description_stops_the_run() -> None:
    mcp = build_app(_config(), FakeHermesClient(), jobs=JobStore())
    names = {t.name for t in mcp._tool_manager.list_tools()}
    assert {
        "hermes_ask",
        "hermes_check",
        "hermes_cancel",
        "hermes_reset",
        "hermes_sessions_list",
        "hermes_jobs_list",
    } <= names
    cancel = mcp._tool_manager.get_tool("hermes_cancel")
    assert cancel is not None
    # The description must promise a real interruption, not a local release.
    assert "STOPS the Hermes run" in (cancel.description or "")


# --- run start / poll -----------------------------------------------------------


def test_async_job_starts_run_and_polls_to_completion() -> None:
    fake = FakeHermesClient()
    jobs = JobStore()
    mcp = _build(fake, jobs)
    ask = _tool(mcp, "hermes_ask")
    check = _tool(mcp, "hermes_check")

    payload = json.loads(ask(prompt="do the thing", session_id="sess-a", async_mode=True))
    assert payload["status"] == "pending"
    _await_job(jobs, payload["job_id"])

    result = json.loads(check(job_id=payload["job_id"]))
    assert result["status"] == "completed"
    assert result["result"] == "ok"
    assert result["hermes_run_id"] == "run_1"
    assert result["session_id"] == "sess-a"
    assert fake.starts == [("do the thing", "sess-a")]


def test_watcher_walks_queued_and_running_before_completing() -> None:
    fake = FakeHermesClient()
    fake.script(
        {"status": "queued"},
        {"status": "running"},
        {"status": "completed", "output": "done eventually"},
    )
    jobs = JobStore()
    mcp = _build(fake, jobs)
    ask = _tool(mcp, "hermes_ask")

    payload = json.loads(ask(prompt="slow", async_mode=True))
    _await_job(jobs, payload["job_id"])
    job = jobs.get(payload["job_id"])
    assert job is not None
    assert job.status == "completed"
    assert job.result == "done eventually"
    assert job.run_status == "completed"  # terminal status was recorded too


def test_transient_poll_errors_are_retried_then_persistently_fail() -> None:
    fake = FakeHermesClient()
    jobs = JobStore()
    mcp = _build(fake, jobs)
    ask = _tool(mcp, "hermes_ask")
    check = _tool(mcp, "hermes_check")

    # Two blips < the 3-strike limit: the job still completes.
    fake.poll_failures = 2
    flaky = json.loads(ask(prompt="flaky", async_mode=True))
    _await_job(jobs, flaky["job_id"])
    assert json.loads(check(job_id=flaky["job_id"]))["status"] == "completed"

    # Endless blips: the watcher gives up and fails the job with the error.
    fake.poll_failures = 10
    broken = json.loads(ask(prompt="broken", async_mode=True))
    _await_job(jobs, broken["job_id"])
    failed = json.loads(check(job_id=broken["job_id"]))
    assert failed["status"] == "failed"
    assert "transient blip" in failed["error"]


# --- per-session serialization ---------------------------------------------------


def test_same_session_jobs_run_one_at_a_time() -> None:
    fake = FakeHermesClient()
    jobs = JobStore()
    mcp = _build(fake, jobs)
    ask = _tool(mcp, "hermes_ask")

    release_a = threading.Event()
    fake.script(hold=("running", release_a))  # job A: long-running
    fake.script()  # job B: instant

    a = json.loads(ask(prompt="a", session_id="s", async_mode=True))
    _await_attached_run(jobs, a["job_id"])  # A's watcher now holds the session lock

    b = json.loads(ask(prompt="b", session_id="s", async_mode=True))
    time.sleep(0.1)
    # B must wait for A: no second run started, B still pending.
    assert len(fake.starts) == 1
    job_b = jobs.get(b["job_id"])
    assert job_b is not None
    assert job_b.status == "pending"

    release_a.set()
    _await_job(jobs, a["job_id"])
    _await_job(jobs, b["job_id"])

    assert len(fake.starts) == 2
    # Strict non-overlap: A's run reached a terminal status before B started.
    assert fake.events.index(("terminal", "run_1")) < fake.events.index(("start", "run_2"))
    assert ("terminal", "run_2") in fake.events
    assert jobs.get(a["job_id"]).status == "completed"  # type: ignore[union-attr]
    assert jobs.get(b["job_id"]).status == "completed"  # type: ignore[union-attr]


def test_different_sessions_run_in_parallel() -> None:
    fake = FakeHermesClient()
    jobs = JobStore()
    mcp = _build(fake, jobs)
    ask = _tool(mcp, "hermes_ask")

    release_a = threading.Event()
    fake.script(hold=("running", release_a))  # alpha: long-running
    fake.script()  # beta: instant

    a = json.loads(ask(prompt="a", session_id="alpha", async_mode=True))
    _await_attached_run(jobs, a["job_id"])

    b = json.loads(ask(prompt="b", session_id="beta", async_mode=True))
    # beta must finish while alpha is still mid-flight — a global lock would
    # deadlock this assertion.
    _await_job(jobs, b["job_id"])
    job_a = jobs.get(a["job_id"])
    assert job_a is not None
    assert job_a.status == "running"

    release_a.set()
    _await_job(jobs, a["job_id"])
    assert len(fake.starts) == 2


def test_sync_ask_waits_for_async_job_on_same_session() -> None:
    """Sync hermes_ask shares the per-session lock with async watchers: it
    must not run its ask() while another job holds the session."""
    fake = FakeHermesClient()
    jobs = JobStore()
    mcp = _build(fake, jobs)
    async_ask = _tool(mcp, "hermes_ask")
    sync_ask = _tool(mcp, "hermes_ask")

    release = threading.Event()
    fake.script(hold=("running", release))
    a = json.loads(async_ask(prompt="blocking", session_id="s", async_mode=True))
    _await_attached_run(jobs, a["job_id"])  # watcher holds the session lock

    box: dict[str, str] = {}

    def call_sync() -> None:
        box["out"] = sync_ask(prompt="sync", session_id="s", toolsets=None)

    thread = threading.Thread(target=call_sync, daemon=True)
    thread.start()
    time.sleep(0.1)
    assert "out" not in box  # still blocked behind the async run
    assert fake.asks == []

    release.set()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert box["out"] == "sync answer"
    assert fake.asks == [("sync", "s")]
    _await_job(jobs, a["job_id"])


# --- real cancellation ------------------------------------------------------------


def test_cancel_stops_running_run_then_keeps_job_cancelled() -> None:
    fake = FakeHermesClient()
    jobs = JobStore()
    mcp = _build(fake, jobs)
    ask = _tool(mcp, "hermes_ask")
    cancel = _tool(mcp, "hermes_cancel")
    check = _tool(mcp, "hermes_check")

    release = threading.Event()
    fake.script(hold=("running", release))
    payload = json.loads(ask(prompt="long", session_id="s", async_mode=True))
    _await_attached_run(jobs, payload["job_id"])
    _await_run_status(jobs, payload["job_id"], "running")

    result = json.loads(cancel(job_id=payload["job_id"]))
    assert result["status"] == "cancelled"
    assert result["hermes_run_id"] == "run_1"
    # The run was really interrupted on the gateway, not just tombstoned.
    assert fake.stops == ["run_1"]
    assert fake.cancels == []

    # Even if the run settles afterwards, the cancellation sticks.
    release.set()
    time.sleep(0.05)
    assert json.loads(check(job_id=payload["job_id"]))["status"] == "cancelled"


def test_cancel_withdraws_queued_run_via_cancel_endpoint() -> None:
    fake = FakeHermesClient()
    jobs = JobStore()
    mcp = _build(fake, jobs)
    ask = _tool(mcp, "hermes_ask")
    cancel = _tool(mcp, "hermes_cancel")

    fake.script({"status": "queued"})  # never starts on its own
    payload = json.loads(ask(prompt="queued", async_mode=True))
    _await_attached_run(jobs, payload["job_id"])
    _await_run_status(jobs, payload["job_id"], "queued")

    result = json.loads(cancel(job_id=payload["job_id"]))
    assert result["status"] == "cancelled"
    # Queued runs are withdrawn via /cancel; /stop was not needed.
    assert fake.cancels == ["run_1"]
    assert fake.stops == []


def test_cancel_falls_back_to_stop_when_queued_cancel_gets_409() -> None:
    """Local view says queued, but the run started meanwhile: /cancel answers
    409 run_not_cancellable and hermes_cancel must fall back to /stop."""
    fake = FakeHermesClient()
    jobs = JobStore()
    mcp = _build(fake, jobs)
    ask = _tool(mcp, "hermes_ask")
    cancel = _tool(mcp, "hermes_cancel")

    release = threading.Event()
    fake.script(hold=("running", release))
    payload = json.loads(ask(prompt="race", async_mode=True))
    _await_attached_run(jobs, payload["job_id"])
    _await_run_status(jobs, payload["job_id"], "running")
    # Stale local view: last observed status was queued.
    assert jobs.update_run_status(payload["job_id"], "queued") is True

    result = json.loads(cancel(job_id=payload["job_id"]))
    assert result["status"] == "cancelled"
    assert fake.cancels == ["run_1"]  # tried first...
    assert fake.stops == ["run_1"]  # ...fell back to stop on the 409

    release.set()
    time.sleep(0.05)
    assert jobs.get(payload["job_id"]).status == "cancelled"  # type: ignore[union-attr]


def test_cancel_unknown_and_completed_jobs() -> None:
    fake = FakeHermesClient()
    jobs = JobStore()
    mcp = _build(fake, jobs)
    ask = _tool(mcp, "hermes_ask")
    cancel = _tool(mcp, "hermes_cancel")

    assert json.loads(cancel(job_id="nope")) == {"job_id": "nope", "status": "unknown"}

    payload = json.loads(ask(prompt="quick", async_mode=True))
    _await_job(jobs, payload["job_id"])
    result = json.loads(cancel(job_id=payload["job_id"]))
    assert result["status"] == "completed"
    assert result["result"] == "ok"
    assert fake.stops == []  # finished runs are never interrupted retroactively
    assert fake.cancels == []


# --- durable JSONL reload ----------------------------------------------------------


def test_jobs_survive_restart_via_jsonl_log(tmp_path: Path) -> None:
    log = tmp_path / "jobs.jsonl"

    # First process: run a job to completion against a persisting store.
    jobs1 = JobStore(log_path=str(log))
    mcp1 = _build(FakeHermesClient(), jobs1)
    ask1 = _tool(mcp1, "hermes_ask")
    payload = json.loads(ask1(prompt="persist me", session_id="persist", async_mode=True))
    _await_job(jobs1, payload["job_id"])
    assert log.read_text(encoding="utf-8").strip()

    # "Restart": fresh store and app from the same log; no new gateway calls.
    fake2 = FakeHermesClient()
    jobs2 = JobStore(log_path=str(log))
    mcp2 = _build(fake2, jobs2)
    jobs_list = _tool(mcp2, "hermes_jobs_list")
    check2 = _tool(mcp2, "hermes_check")

    listed = json.loads(jobs_list())
    assert listed["count"] == 1
    job = listed["jobs"][0]
    assert job["job_id"] == payload["job_id"]
    assert job["status"] == "completed"
    assert job["result"] == "ok"
    assert job["session_id"] == "persist"
    assert job["hermes_run_id"] == "run_1"
    assert json.loads(check2(job_id=payload["job_id"]))["status"] == "completed"
    assert fake2.starts == []  # reload must not trigger any run


def test_reset_truncates_log_across_restart(tmp_path: Path) -> None:
    log = tmp_path / "jobs.jsonl"
    jobs1 = JobStore(log_path=str(log))
    mcp1 = _build(FakeHermesClient(), jobs1)
    ask1 = _tool(mcp1, "hermes_ask")
    reset1 = _tool(mcp1, "hermes_reset")
    payload = json.loads(ask1(prompt="temp", async_mode=True))
    _await_job(jobs1, payload["job_id"])

    assert json.loads(reset1())["cleared"] == 1
    assert log.read_text(encoding="utf-8") == ""

    jobs2 = JobStore(log_path=str(log))
    assert len(jobs2) == 0
    mcp2 = _build(FakeHermesClient(), jobs2)
    assert json.loads(_tool(mcp2, "hermes_check")(job_id=payload["job_id"]))["status"] == "unknown"


# --- sessions / jobs listing --------------------------------------------------------


def test_sessions_and_jobs_listing_tools() -> None:
    fake = FakeHermesClient()
    jobs = JobStore()
    mcp = _build(fake, jobs)
    ask = _tool(mcp, "hermes_ask")
    sessions_list = _tool(mcp, "hermes_sessions_list")
    jobs_list = _tool(mcp, "hermes_jobs_list")

    # Sequential submissions so the queued scripts match the runs 1:1.
    fake.script({"status": "completed", "output": "first"})
    a1 = json.loads(ask(prompt="a1", session_id="alpha", async_mode=True))
    _await_job(jobs, a1["job_id"])

    fake.script()  # default completion
    a2 = json.loads(ask(prompt="a2", session_id="alpha", async_mode=True))
    _await_job(jobs, a2["job_id"])

    fake.script({"status": "failed", "error": "boom"})
    b1 = json.loads(ask(prompt="b1", session_id="beta", async_mode=True))
    _await_job(jobs, b1["job_id"])

    fake.script()
    n1 = json.loads(ask(prompt="n1", async_mode=True))  # sessionless
    _await_job(jobs, n1["job_id"])

    sessions = json.loads(sessions_list())
    assert sessions["count"] == 2  # sessionless jobs belong to no session
    by_id = {entry["session_id"]: entry for entry in sessions["sessions"]}
    assert by_id["alpha"] == {
        "session_id": "alpha",
        "job_count": 2,
        "last_status": "completed",
    }
    assert by_id["beta"] == {"session_id": "beta", "job_count": 1, "last_status": "failed"}
    # Most recently active session first (beta's job was created last).
    assert sessions["sessions"][0]["session_id"] == "beta"

    everything = json.loads(jobs_list())
    assert everything["count"] == 4
    assert everything["jobs"][0]["job_id"] == n1["job_id"]  # newest first

    alpha = json.loads(jobs_list(session_id="alpha"))
    assert alpha["count"] == 2
    assert {job["job_id"] for job in alpha["jobs"]} == {a1["job_id"], a2["job_id"]}

    failed = json.loads(jobs_list(status="failed"))
    assert failed["count"] == 1
    assert failed["jobs"][0]["job_id"] == b1["job_id"]
    assert failed["jobs"][0]["error"] == "boom"

    no_match = json.loads(jobs_list(session_id="beta", status="completed"))
    assert no_match == {"jobs": [], "count": 0}
