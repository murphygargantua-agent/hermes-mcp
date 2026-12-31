from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_mcp.jobs import Job, JobStore


def test_create_returns_pending_job_with_unique_id() -> None:
    store = JobStore()
    a = store.create(prompt_chars=10, session_id="sess-1")
    b = store.create()
    assert a.status == "pending"
    assert a.prompt_chars == 10
    assert a.session_id == "sess-1"
    assert a.result is None
    assert a.error is None
    assert a.created_at > 0
    assert a.finished_at is None
    assert a.job_id != b.job_id
    assert len(store) == 2


def test_get_unknown_returns_none() -> None:
    assert JobStore().get("does-not-exist") is None


def test_mark_running_transitions_pending_to_running() -> None:
    store = JobStore()
    job = store.create()
    store.mark_running(job.job_id)
    after = store.get(job.job_id)
    assert after is not None
    assert after.status == "running"


def test_mark_running_does_not_overwrite_terminal_state() -> None:
    """If the worker completes before mark_running fires (improbable but
    racy), the completed state must survive — no rewinding to 'running'."""
    store = JobStore()
    job = store.create()
    store.mark_completed(job.job_id, "done")
    store.mark_running(job.job_id)
    after = store.get(job.job_id)
    assert after is not None
    assert after.status == "completed"


def test_mark_completed_stores_result_and_finishes() -> None:
    store = JobStore()
    job = store.create()
    assert store.mark_completed(job.job_id, "the result") is True
    after = store.get(job.job_id)
    assert after is not None
    assert after.status == "completed"
    assert after.result == "the result"
    assert after.finished_at is not None


def test_mark_failed_stores_error_and_finishes() -> None:
    store = JobStore()
    job = store.create()
    assert store.mark_failed(job.job_id, "boom") is True
    after = store.get(job.job_id)
    assert after is not None
    assert after.status == "failed"
    assert after.error == "boom"
    assert after.finished_at is not None


def test_mark_unknown_id_is_noop() -> None:
    """Marking an unknown id must not raise — the worker thread cannot know
    if its job was reaped between create and finish."""
    store = JobStore()
    assert store.mark_completed("nope", "x") is False
    assert store.mark_failed("nope", "x") is False
    assert store.mark_cancelled("nope") is False
    store.mark_running("nope")  # void return, just shouldn't raise


# --- terminal-state guards (a late worker must not clobber a cancellation) ---


def test_mark_completed_refuses_to_overwrite_cancelled() -> None:
    """The headline cancellation guarantee: once the user cancels, a
    late-finishing worker thread cannot resurrect the result."""
    store = JobStore()
    job = store.create()
    assert store.mark_cancelled(job.job_id) is True
    assert store.mark_completed(job.job_id, "ghost result") is False
    after = store.get(job.job_id)
    assert after is not None
    assert after.status == "cancelled"
    assert after.result is None


def test_mark_failed_refuses_to_overwrite_cancelled() -> None:
    store = JobStore()
    job = store.create()
    store.mark_cancelled(job.job_id)
    assert store.mark_failed(job.job_id, "ghost error") is False
    after = store.get(job.job_id)
    assert after is not None
    assert after.status == "cancelled"
    assert after.error is None


def test_mark_completed_refuses_to_overwrite_failed() -> None:
    store = JobStore()
    job = store.create()
    store.mark_failed(job.job_id, "first failure")
    assert store.mark_completed(job.job_id, "would-be result") is False
    after = store.get(job.job_id)
    assert after is not None
    assert after.status == "failed"


def test_mark_cancelled_refuses_to_overwrite_completed() -> None:
    store = JobStore()
    job = store.create()
    store.mark_completed(job.job_id, "done")
    assert store.mark_cancelled(job.job_id) is False
    after = store.get(job.job_id)
    assert after is not None
    assert after.status == "completed"


def test_mark_cancelled_refuses_to_overwrite_failed() -> None:
    store = JobStore()
    job = store.create()
    store.mark_failed(job.job_id, "boom")
    assert store.mark_cancelled(job.job_id) is False
    after = store.get(job.job_id)
    assert after is not None
    assert after.status == "failed"


def test_mark_cancelled_is_idempotent() -> None:
    store = JobStore()
    job = store.create()
    assert store.mark_cancelled(job.job_id) is True
    assert store.mark_cancelled(job.job_id) is False  # already cancelled
    after = store.get(job.job_id)
    assert after is not None
    assert after.status == "cancelled"


def test_reset_all_clears_every_job_and_reports_counts() -> None:
    store = JobStore()
    pending = store.create()
    running = store.create()
    store.mark_running(running.job_id)
    done = store.create()
    store.mark_completed(done.job_id, "ok")
    boom = store.create()
    store.mark_failed(boom.job_id, "boom")
    cancelled = store.create()
    store.mark_cancelled(cancelled.job_id)

    cleared, by_status = store.reset_all()
    assert cleared == 5
    assert by_status == {
        "pending": 1,
        "running": 1,
        "completed": 1,
        "failed": 1,
        "cancelled": 1,
    }
    assert len(store) == 0
    # All ids must now be unknown.
    for job in (pending, running, done, boom, cancelled):
        assert store.get(job.job_id) is None


def test_reset_all_on_empty_store_returns_empty_counts() -> None:
    assert JobStore().reset_all() == (0, {})


def test_reset_all_does_not_break_worker_finishing_late() -> None:
    """A worker thread whose job was wiped must safely no-op on mark_completed,
    matching the existing 'mark_unknown_id_is_noop' invariant."""
    store = JobStore()
    job = store.create()
    store.mark_running(job.job_id)
    store.reset_all()
    # Worker still believes the job exists; these are the calls it would make.
    assert store.mark_completed(job.job_id, "late result") is False
    assert store.mark_failed(job.job_id, "late error") is False


def test_reset_all_reaps_expired_terminal_jobs_before_counting() -> None:
    """Expired terminal jobs should be reaped first, not counted toward the
    reset summary — keeps the count honest about what was actually live."""
    store = JobStore(ttl_seconds=10)
    stale = store.create()
    store.mark_completed(stale.job_id, "ancient")
    store._jobs[stale.job_id].finished_at = time.time() - 3600  # 1h ago

    fresh = store.create()  # still pending, never finishes -> never reaped

    cleared, by_status = store.reset_all()
    assert cleared == 1
    assert by_status == {"pending": 1}
    assert len(store) == 0
    # The fresh id is gone too (full wipe), but the stale one was reaped, not
    # counted as "completed".
    assert store.get(fresh.job_id) is None


def test_mark_cancelled_works_on_pending_and_running() -> None:
    store = JobStore()
    pending = store.create()
    running = store.create()
    store.mark_running(running.job_id)
    assert store.mark_cancelled(pending.job_id) is True
    assert store.mark_cancelled(running.job_id) is True
    assert store.get(pending.job_id) is not None
    assert store.get(running.job_id) is not None
    assert store.get(pending.job_id).status == "cancelled"  # type: ignore[union-attr]
    assert store.get(running.job_id).status == "cancelled"  # type: ignore[union-attr]


# --- TTL + capacity ----------------------------------------------------------


def test_ttl_reaps_terminal_jobs() -> None:
    """A completed job older than `ttl_seconds` is dropped on the next access."""
    store = JobStore(ttl_seconds=10)
    job = store.create()
    # Pin finished_at into the past so we don't have to sleep in tests.
    store._jobs[job.job_id].status = "completed"
    store._jobs[job.job_id].finished_at = time.time() - 3600  # 1h ago
    # Force a reap by triggering get() — lazy cleanup runs first.
    assert store.get(job.job_id) is None
    assert len(store) == 0


def test_ttl_reaps_cancelled_jobs() -> None:
    """Cancelled jobs are terminal and should be reaped on the same schedule
    as completed/failed."""
    store = JobStore(ttl_seconds=10)
    job = store.create()
    store.mark_cancelled(job.job_id)
    store._jobs[job.job_id].finished_at = time.time() - 3600
    assert store.get(job.job_id) is None


def test_ttl_does_not_reap_in_flight_jobs() -> None:
    """A still-running job has finished_at=None and must never be reaped,
    no matter how long it's been running."""
    store = JobStore(ttl_seconds=1)
    job = store.create()
    # Backdate created_at — in-flight jobs don't have finished_at set yet.
    store._jobs[job.job_id].created_at = time.time() - 999_999
    assert store.get(job.job_id) is not None


def test_capacity_limit_refuses_new_creates() -> None:
    store = JobStore(max_jobs=2)
    store.create()
    store.create()
    with pytest.raises(RuntimeError, match="capacity"):
        store.create()


# --- to_dict shape -----------------------------------------------------------


def test_to_dict_always_includes_required_fields() -> None:
    """Pending job: always-present fields are job_id, status, created_at,
    prompt_chars. session_id only when supplied."""
    job = Job(job_id="abc", created_at=1234.5)
    d = job.to_dict()
    assert d == {
        "job_id": "abc",
        "status": "pending",
        "created_at": 1234.5,
        "prompt_chars": 0,
    }


def test_to_dict_includes_session_id_when_set() -> None:
    job = Job(job_id="abc", created_at=1.0, session_id="sess", prompt_chars=42)
    d = job.to_dict()
    assert d["session_id"] == "sess"
    assert d["prompt_chars"] == 42


def test_to_dict_includes_finished_at_only_when_terminal() -> None:
    store = JobStore()
    job = store.create()
    assert "finished_at" not in job.to_dict()
    store.mark_completed(job.job_id, "ok")
    after = store.get(job.job_id)
    assert after is not None
    assert "finished_at" in after.to_dict()


def test_to_dict_includes_result_or_error_appropriately() -> None:
    job = Job(job_id="abc", created_at=0.0)
    job.status = "completed"
    job.result = "hi"
    assert job.to_dict()["result"] == "hi"
    job.status = "failed"
    job.result = None
    job.error = "boom"
    assert job.to_dict()["error"] == "boom"
    assert "result" not in job.to_dict()


def test_to_dict_cancelled_has_no_result_or_error() -> None:
    """Cancellation is a 'release', not a failure — no error field."""
    store = JobStore()
    job = store.create()
    store.mark_cancelled(job.job_id)
    d = store.get(job.job_id).to_dict()  # type: ignore[union-attr]
    assert d["status"] == "cancelled"
    assert "result" not in d
    assert "error" not in d
    assert "finished_at" in d


# --- run linkage (hermes_run_id / run_status) ---------------------------------


def test_to_dict_includes_run_fields_when_set() -> None:
    job = Job(job_id="abc", created_at=1.0, hermes_run_id="run_1", run_status="running")
    d = job.to_dict()
    assert d["hermes_run_id"] == "run_1"
    assert d["run_status"] == "running"


def test_to_dict_omits_run_fields_when_unset() -> None:
    d = Job(job_id="abc", created_at=1.0).to_dict()
    assert "hermes_run_id" not in d
    assert "run_status" not in d


def test_attach_run_records_and_dedupes() -> None:
    store = JobStore()
    job = store.create()
    assert store.attach_run(job.job_id, "run_1") is True
    after = store.get(job.job_id)
    assert after is not None
    assert after.hermes_run_id == "run_1"
    assert store.attach_run(job.job_id, "run_1") is False  # unchanged -> no write
    assert store.attach_run("no-such-job", "run_1") is False


def test_attach_run_records_even_after_cancel() -> None:
    """A hermes_cancel racing run admission must not orphan the live run:
    the id is still recorded even though the job is already terminal."""
    store = JobStore()
    job = store.create()
    store.mark_cancelled(job.job_id)
    assert store.attach_run(job.job_id, "run_orphan") is True
    after = store.get(job.job_id)
    assert after is not None
    assert after.hermes_run_id == "run_orphan"
    assert after.status == "cancelled"


def test_update_run_status_tracks_changes_only() -> None:
    store = JobStore()
    job = store.create()
    assert store.update_run_status(job.job_id, "queued") is True
    assert store.update_run_status(job.job_id, "queued") is False  # unchanged
    assert store.update_run_status(job.job_id, "running") is True
    assert store.update_run_status("no-such-job", "running") is False
    after = store.get(job.job_id)
    assert after is not None
    assert after.run_status == "running"


# --- listing -----------------------------------------------------------------


def test_list_jobs_filters_by_session_and_status_newest_first() -> None:
    store = JobStore()
    a1 = store.create(session_id="s1")
    a2 = store.create(session_id="s1")
    b1 = store.create(session_id="s2")
    c = store.create()  # no session
    store.mark_completed(a1.job_id, "one")
    store.mark_failed(b1.job_id, "boom")
    store.mark_completed(c.job_id, "no-session")

    assert [j.job_id for j in store.list_jobs()] == [c.job_id, b1.job_id, a2.job_id, a1.job_id]
    assert [j.job_id for j in store.list_jobs(session_id="s1")] == [a2.job_id, a1.job_id]
    assert [j.job_id for j in store.list_jobs(status="completed")] == [c.job_id, a1.job_id]
    assert [j.job_id for j in store.list_jobs(session_id="s2", status="failed")] == [b1.job_id]
    assert store.list_jobs(session_id="s1", status="failed") == []


def test_sessions_summary_counts_and_last_status() -> None:
    store = JobStore()
    s1a = store.create(session_id="s1")
    s1b = store.create(session_id="s1")
    s2 = store.create(session_id="s2")
    store.create()  # sessionless jobs belong to no session
    store.mark_completed(s1a.job_id, "old")
    store.mark_running(s1b.job_id)
    store.mark_failed(s2.job_id, "boom")

    summary = store.sessions_summary()
    by_id = {entry["session_id"]: entry for entry in summary}
    assert set(by_id) == {"s1", "s2"}
    assert by_id["s1"] == {"session_id": "s1", "job_count": 2, "last_status": "running"}
    assert by_id["s2"] == {"session_id": "s2", "job_count": 1, "last_status": "failed"}
    # Most recently active session first (s2's job was created last).
    assert [entry["session_id"] for entry in summary] == ["s2", "s1"]


def test_sessions_summary_on_empty_store() -> None:
    assert JobStore().sessions_summary() == []


# --- durable JSONL log --------------------------------------------------------


def test_log_path_defaults_to_none_for_bare_store() -> None:
    """Bare JobStore() (the test default) never touches the disk; the
    './jobs.jsonl' default lives in Config.job_log_path, applied by build_app."""
    assert JobStore().log_path is None


def test_log_persists_every_state_change_and_reloads(tmp_path: Path) -> None:
    import json as _json

    path = str(tmp_path / "jobs.jsonl")
    store = JobStore(log_path=path)
    a = store.create(prompt_chars=5, session_id="sess-1")
    b = store.create()
    store.mark_running(a.job_id)
    store.attach_run(a.job_id, "run_1")
    store.update_run_status(a.job_id, "running")
    store.mark_completed(b.job_id, "done")

    lines = [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 6  # one snapshot per state change
    for line in lines:
        assert isinstance(_json.loads(line), dict)

    reloaded = JobStore(log_path=path)
    assert len(reloaded) == 2
    ja = reloaded.get(a.job_id)
    assert ja is not None
    assert ja.status == "running"
    assert ja.session_id == "sess-1"
    assert ja.prompt_chars == 5
    assert ja.hermes_run_id == "run_1"
    assert ja.run_status == "running"
    assert ja.result is None
    jb = reloaded.get(b.job_id)
    assert jb is not None
    assert jb.status == "completed"
    assert jb.result == "done"
    assert jb.finished_at is not None


def test_reload_latest_line_wins(tmp_path: Path) -> None:
    import json as _json

    now = time.time()
    path = tmp_path / "jobs.jsonl"
    pending = Job(job_id="j1", created_at=now - 10.0).to_record()
    done = Job(
        job_id="j1",
        created_at=now - 10.0,
        status="completed",
        result="final",
        finished_at=now,
    ).to_record()
    path.write_text(_json.dumps(pending) + "\n" + _json.dumps(done) + "\n", encoding="utf-8")

    reloaded = JobStore(log_path=str(path))
    job = reloaded.get("j1")
    assert job is not None
    assert job.status == "completed"
    assert job.result == "final"


def test_reload_skips_malformed_lines(tmp_path: Path) -> None:
    import json as _json

    now = time.time()
    path = tmp_path / "jobs.jsonl"
    good = Job(job_id="j1", created_at=now - 10.0, status="completed", result="ok", finished_at=now)
    path.write_text(
        _json.dumps(good.to_record())
        + "\n"
        + '{"job_id": "trunc'  # crash-truncated write
        + "\n"
        + "this is not json at all\n"
        + '{"no_job_id": true}\n'
        + "\n",  # blank lines are fine
        encoding="utf-8",
    )
    reloaded = JobStore(log_path=str(path))
    assert len(reloaded) == 1
    job = reloaded.get("j1")
    assert job is not None
    assert job.result == "ok"


def test_reload_drops_expired_terminal_jobs(tmp_path: Path) -> None:
    import json as _json
    import time as _time

    path = tmp_path / "jobs.jsonl"
    store = JobStore(log_path=str(path))
    job = store.create()
    store.mark_completed(job.job_id, "ancient")

    records = [_json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    records[-1]["finished_at"] = _time.time() - 3600  # 1h ago
    path.write_text("\n".join(_json.dumps(r) for r in records) + "\n", encoding="utf-8")

    reloaded = JobStore(log_path=str(path), ttl_seconds=10)
    assert reloaded.get(job.job_id) is None
    assert len(reloaded) == 0


def test_reset_truncates_log_so_restart_cannot_resurrect(tmp_path: Path) -> None:
    path = tmp_path / "jobs.jsonl"
    store = JobStore(log_path=str(path))
    store.create()
    store.create()
    assert path.read_text(encoding="utf-8").strip()

    cleared, _ = store.reset_all()
    assert cleared == 2
    assert path.read_text(encoding="utf-8") == ""

    assert len(JobStore(log_path=str(path))) == 0
