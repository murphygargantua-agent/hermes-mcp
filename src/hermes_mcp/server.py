"""FastMCP server exposing `hermes_ask` / `hermes_check` / `hermes_cancel`
/ `hermes_reset` / `hermes_sessions_list` / `hermes_jobs_list` over Streamable
HTTP, gated by OAuth 2.1.

`build_app()` constructs a FastMCP instance wired up with our static-client
OAuth provider. FastMCP itself adds the bearer-validation middleware and the
authorization endpoints (`/authorize`, `/token`, `/.well-known/...`).
`build_http_app()` wraps that into the ASGI app we actually serve, with the
authorization-server metadata corrected to advertise only the one /token
client-auth method the static client accepts.

Job state lives in the shared `JobStore` owned by `build_app`; the tools are
tightly coupled around its lifecycle (submit / poll / interrupt / clean-slate /
list). Jobs are backed by Hermes gateway runs: async `hermes_ask` starts a run
via `POST /v1/runs` and a watcher thread polls `GET /v1/runs/{run_id}` until it
settles, recording `hermes_run_id` on the job.

Concurrency: one Hermes session runs one job at a time — sync `hermes_ask`
and every async watcher for the same `session_id` serialize on a per-session
lock — while jobs from different sessions (or with no session) run in
parallel. `hermes_cancel` deliberately does NOT take that lock; it interrupts
the run remotely first (`/stop` for running runs, `/cancel` for queued ones)
and only then tombstones the job locally.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from typing import Literal

import uvicorn
from mcp.server.auth.handlers.metadata import MetadataHandler
from mcp.server.auth.routes import build_metadata, cors_middleware
from mcp.server.auth.settings import (
    AuthSettings,
    ClientRegistrationOptions,
    RevocationOptions,
)
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import AnyHttpUrl
from starlette.applications import Starlette
from starlette.routing import Route

from .config import Config, LogLevel
from .hermes_client import TERMINAL_RUN_STATUSES, HermesAPIError, HermesClient, HermesError
from .jobs import TERMINAL_STATUSES, JobStore
from .oauth import TOKEN_ENDPOINT_AUTH_METHOD, StaticClientProvider

UvicornLogLevel = Literal["critical", "error", "warning", "info", "debug"]
_UVICORN_LEVELS: dict[LogLevel, UvicornLogLevel] = {
    "DEBUG": "debug",
    "INFO": "info",
    "WARNING": "warning",
    "ERROR": "error",
    "CRITICAL": "critical",
}


def _uvicorn_log_level(level: LogLevel) -> UvicornLogLevel:
    return _UVICORN_LEVELS[level]


logger = logging.getLogger(__name__)

# Consecutive get_run failures tolerated before a watcher gives up and marks
# the job failed — one dropped poll (gateway restarting, transient network)
# must not kill a job whose run is still going.
_MAX_RUN_POLL_ERRORS = 3

_TOOL_DESCRIPTION = """\
Delegate a task to Hermes Agent on this user's mini-PC.

Use this when the user asks for things the calling LLM cannot do directly
itself:
  - Scheduling cron jobs / recurring tasks
  - Browser-driven web search and scraping
  - Sending email
  - Creating, saving, or editing local documents
  - Anything that should persist after this chat ends (Hermes memory, skills)
  - Sending WhatsApp / Slack messages via Hermes's messaging gateway

Args:
  prompt: Natural-language instruction for Hermes.
  session_id: Optional. Pass the same id across multiple calls in one chat
    to let Hermes remember prior steps (e.g. draft -> refine -> save).
  toolsets: Optional. Restrict Hermes to specific toolsets for this call.
  async_mode: Optional. Default False. Decides whether `hermes_ask` blocks
    on the result or returns a job id immediately. Read this carefully —
    picking wrong on a long task hits the MCP client's per-tool-call
    timeout and the user sees a tool-execution error. Timeouts vary by
    client (Claude.ai / Claude Desktop is ~2 minutes; Codex CLI, Cursor,
    and others differ); when uncertain, prefer async.

    USE async_mode=True (the safer default for non-trivial work) WHEN ANY
    of these are true about the user's request:
      - Three or more distinct external actions (e.g. "create 5 folders",
        "send 3 emails", "open N Linear issues")
      - Browser-driven work (each page load adds 5-10 seconds; almost any
        scraping or research task should be async)
      - Drive folder trees, document generation, or multi-recipient outreach
      - Multi-step agentic work where Hermes will chain several tool calls
        before responding
      - Anything you'd estimate could take more than ~30 seconds
      - Tasks that may require user approval on Telegram (those buttons
        add latency unpredictably)
      - You're not sure. False async costs you a polling loop. False sync
        costs you the whole task hitting the client's timeout and side
        effects (emails sent, files created) being partial and unreported.

    USE async_mode=False (sync) ONLY when ALL of these are true:
      - Exactly one external action (one email, one message, one cron,
        one file save) OR no external action at all (a question Hermes
        can answer from its own knowledge / skills)
      - You confidently expect the response in under ~30 seconds
      - There are no Telegram-approval-gated tools likely to fire

  Async behavior: `hermes_ask` returns a JSON string
  {"job_id":"...","status":"pending"} immediately; the Hermes gateway run
  starts right away in the background. Jobs sharing the same session_id run
  one at a time (a later job waits for the earlier one to finish); jobs with
  different session_ids (or none) run in parallel. Poll
  `hermes_check(job_id)` every 5-10 seconds (not faster) for the result.
  Call `hermes_cancel(job_id)` if the user no longer wants the result — it
  STOPS the Hermes run (interrupting work in progress) and then marks the
  job cancelled; side effects Hermes already completed are not undone.

Returns:
  Sync mode: Hermes's final answer text.
  Async mode: JSON string {"job_id":"<id>","status":"pending"}.
"""

_CHECK_TOOL_DESCRIPTION = """\
Check the status of an async hermes_ask job.

Use this only with a `job_id` returned by a prior `hermes_ask(..., async_mode=True)`
call. Polls this server's job store (backed by a Hermes gateway run) for the result.

Polling guidance: wait at least 5-10 seconds between calls; Hermes jobs that
need async mode typically take minutes, not seconds, and tight polling just
burns the user's tokens. `completed`, `failed`, `cancelled`, and `unknown`
are all terminal — do not keep polling after seeing them. `unknown` means
one of: the id was never issued by this server, the result was reaped
(24h after a terminal state) or the job log was cleared, or the job was
wiped by a `hermes_reset` call. Polling will never turn `unknown` back into
a result.

Args:
  job_id: The job id returned by the original async hermes_ask call.
Returns:
  JSON string with `job_id`, `status` (one of `pending`, `running`,
  `completed`, `failed`, `cancelled`, `unknown`), `created_at` (epoch
  seconds), `prompt_chars`, and:
    - `session_id` if the caller supplied one
    - `hermes_run_id` and `run_status` once the gateway run has started
      (`run_status` is the gateway's own view: queued, running,
      waiting_for_approval, stopping, ...)
    - `finished_at` (epoch seconds) once terminal
    - `result` on completed
    - `error` on failed
  Jobs are kept ~24 hours after they reach a terminal state (and survive a
  server restart via the job log).
"""

_RESET_TOOL_DESCRIPTION = """\
Clear ALL jobs from this server's job store (and truncate its on-disk job
log).

Use this to recover from a cluttered or stuck queue when you want a clean
slate without restarting the server process. After this returns, every
prior `job_id` becomes `unknown` on `hermes_check` / `hermes_cancel`, and a
restart will not bring them back.

IMPORTANT — same caveat as hermes_cancel, but for every job at once:
  - Does NOT stop in-flight Hermes runs. Any run already admitted keeps
    executing on the gateway until it finishes or is stopped some other
    way. Side effects (emails sent, files created, etc.) happen anyway.
  - Watchers whose jobs were wiped exit quietly on their next store access;
    they cannot resurrect a wiped job.
  - **All MCP callers share this job store.** Resetting wipes jobs
    submitted by other MCP-client sessions (Claude, Codex, Cursor, etc.)
    and by any background Hermes-agent workflow that uses this same MCP.
    Treat it as a global operation, not a per-session one. Confirm with
    the user before calling it if there is any chance other work is in
    flight that they care about.
  - Use sparingly. Prefer `hermes_cancel(job_id)` for individual jobs you
    know about. Reach for `hermes_reset` only when the queue is in a state
    you don't want to reason about job-by-job.

Returns:
  JSON string with `cleared` (total jobs removed) and `by_status` (a map
  of prior status -> count). Example:
    {"cleared": 4, "by_status": {"running": 1, "pending": 3}}
  An empty store returns {"cleared": 0, "by_status": {}}.
"""

_CANCEL_TOOL_DESCRIPTION = """\
Cancel an async hermes_ask job — this STOPS the Hermes run, it does not just
release the bookkeeping.

What it does, in order:
  1. Interrupts the underlying gateway run:
       - run still queued  -> POST /v1/runs/{id}/cancel (withdrawn before it
         ever starts)
       - run running       -> POST /v1/runs/{id}/stop (the agent is
         hard-interrupted mid-turn)
     If the first endpoint answers 409 (state changed under us), the other
     endpoint is tried once before giving up on the remote stop.
  2. Marks the job `cancelled` in this server's store. Subsequent
     `hermes_check` calls return `status: cancelled`.

Caveats:
  - The remote stop is best-effort. If the gateway cannot be reached, the
    job is still marked cancelled locally and the run may keep going until
    it finishes on its own.
  - Work Hermes already completed before the stop (emails sent, files
    created, calendar events scheduled, ...) is NOT undone. If that work
    needs undoing, do it explicitly — e.g. ask Hermes to delete the Drive
    folder it just created.
  - A job that finishes racing this call cannot resurrect itself: terminal
    statuses are never overwritten.

Cancelling an already-terminal job (completed, failed, cancelled) is a
no-op; an id this server never issued returns `status: unknown`.

Args:
  job_id: The job id returned by the original async hermes_ask call.
Returns:
  JSON string with the same shape as `hermes_check`. If the job was
  still in flight, `status` will be `cancelled`. If it was already
  terminal, the existing status is returned unchanged.
"""

_SESSIONS_TOOL_DESCRIPTION = """\
List every Hermes session id this server has seen across its jobs, with a
per-session job count and the status of that session's most recent job.

Use this to discover which session_id to pass to `hermes_ask` when a chat has
been delegating work across several calls, or to check whether a session's
last job finished before submitting the next sequential job to it.

Sessions run their jobs one at a time; different sessions run in parallel.

Returns:
  JSON string `{"sessions": [...], "count": N}` where each entry is
  `{"session_id": "...", "job_count": N, "last_status": "..."}`,
  most recently active session first. `last_status` is one of `pending`,
  `running`, `completed`, `failed`, `cancelled`. Jobs submitted without a
  session_id are not listed (they belong to no session). An empty server
  returns `{"sessions": [], "count": 0}`.
"""

_JOBS_TOOL_DESCRIPTION = """\
List async hermes_ask jobs known to this server, newest first, optionally
filtered by session and/or status.

Use this instead of `hermes_check` when you have lost track of job ids
(e.g. after a client reconnect), or to find a session's in-flight job before
submitting the next one.

Args:
  session_id: Optional. Only jobs submitted with this session_id.
  status: Optional. Only jobs in this status — one of `pending`, `running`,
    `completed`, `failed`, `cancelled`.
Returns:
  JSON string `{"jobs": [...], "count": N}`; each job has the same shape
  `hermes_check` returns (`job_id`, `status`, `created_at`, `prompt_chars`,
  plus `session_id` / `hermes_run_id` / `run_status` / `finished_at` /
  `result` / `error` when applicable). Newest first. A filter that matches
  nothing returns `{"jobs": [], "count": 0}`.
"""


def _build_transport_security(config: Config) -> TransportSecuritySettings:
    """Allowed-host list passed to FastMCP. Always includes localhost so the
    `hermes-mcp doctor` flow and curl smoke tests still work; appends any
    user-supplied hostnames (typically the public tunnel domain).
    """
    hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*", *config.allowed_hosts]
    origins = [
        "http://127.0.0.1:*",
        "http://localhost:*",
        "http://[::1]:*",
        *(f"https://{h}" for h in config.allowed_hosts if "://" not in h),
        *(h for h in config.allowed_hosts if "://" in h),
    ]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=hosts,
        allowed_origins=origins,
    )


def _interrupt_run(client: HermesClient, run_id: str, *, queued: bool) -> None:
    """Best-effort remote interruption of a gateway run. Never raises.

    `queued=True` means the last observed run status was `queued`, so try
    `/cancel` (withdraw) first and fall back to `/stop`; otherwise try
    `/stop` first and fall back to `/cancel`. The gateway answers 409 when
    the chosen endpoint does not apply to the run's current state
    (`run_not_cancellable` / `run_not_active`), which is what the fallback
    keys off. Any other failure is logged and gives up — the caller still
    tombstones the job locally either way.

    Must NOT be called while holding the session lock: it would block
    behind the watcher it is trying to stop.
    """
    ops: tuple[tuple[str, Callable[[str], dict[str, object]]], ...]
    if queued:
        ops = (("cancel", client.cancel_queued_run), ("stop", client.stop_run))
    else:
        ops = (("stop", client.stop_run), ("cancel", client.cancel_queued_run))
    for name, op in ops:
        try:
            op(run_id)
        except HermesAPIError as exc:
            if exc.status_code == 409:
                logger.debug(
                    "run %s not interruptible via /%s (HTTP 409); trying the other endpoint",
                    run_id,
                    name,
                )
                continue
            logger.info("could not %s Hermes run %s: %s", name, run_id, exc)
            return
        except HermesError as exc:
            logger.info("could not %s Hermes run %s: %s", name, run_id, exc)
            return
        except Exception as exc:
            logger.warning(
                "unexpected error interrupting Hermes run %s: %s", run_id, type(exc).__name__
            )
            return
        logger.info("interrupted Hermes run %s via /%s", run_id, name)
        return


def _finish_from_run(
    jobs: JobStore, job_id: str, run_status: str, status: dict[str, object]
) -> None:
    """Map a terminal gateway run status onto the job record.

    `completed` carries `output` (the final text), `failed` carries `error`,
    `cancelled` is a plain tombstone (no result, no error), and anything
    else terminal (e.g. `interrupted` after a gateway restart) lands as
    `failed` with the gateway's error when present. mark_* methods refuse to
    overwrite an already-terminal job, so a run settling after a local
    cancel is a harmless no-op.
    """
    if run_status == "completed":
        output = status.get("output")
        jobs.mark_completed(job_id, output if isinstance(output, str) else "")
        return
    if run_status == "failed":
        error = status.get("error")
        jobs.mark_failed(job_id, error if isinstance(error, str) and error else "hermes run failed")
        return
    if run_status == "cancelled":
        jobs.mark_cancelled(job_id)
        return
    error = status.get("error")
    jobs.mark_failed(
        job_id,
        error if isinstance(error, str) and error else f"hermes run ended as {run_status}",
    )


def _watch_run(
    client: HermesClient,
    jobs: JobStore,
    job_id: str,
    prompt: str,
    session_id: str | None,
    session_lock: threading.Lock | None,
    poll_interval: float,
) -> None:
    """Background worker for one async hermes_ask: serialize on the session
    lock, start a gateway run, poll it to a terminal status, stash the outcome.

    Runs in a daemon thread spawned by `hermes_ask(..., async_mode=True)`.
    Any HermesError or unexpected exception is captured into the job record;
    nothing is re-raised because there's no caller to receive it. If the job
    vanished (`hermes_reset`) or became terminal (`hermes_cancel`) at any
    point, the watcher exits without resurrecting it — and if the cancel
    raced the run's admission, the just-started run is stopped on the way out.
    """
    if session_lock is not None:
        session_lock.acquire()
    try:
        job = jobs.get(job_id)
        if job is None or job.status in TERMINAL_STATUSES:
            return  # cancelled or reset before the run ever started
        run_id = client.start_run(prompt, session_id=session_id)
        jobs.attach_run(job_id, run_id)
        jobs.mark_running(job_id)
        job = jobs.get(job_id)
        if job is None:
            return
        if job.status in TERMINAL_STATUSES:
            # Cancelled while start_run was in flight: stop the run we just
            # admitted so it doesn't execute unattended.
            _interrupt_run(client, run_id, queued=False)
            return
        consecutive_errors = 0
        while True:
            job = jobs.get(job_id)
            if job is None or job.status in TERMINAL_STATUSES:
                return  # cancelled or reset mid-poll
            try:
                status = client.get_run(run_id)
            except HermesError as exc:
                consecutive_errors += 1
                if consecutive_errors >= _MAX_RUN_POLL_ERRORS:
                    logger.info("run watcher for job %s gave up: %s", job_id, exc)
                    jobs.mark_failed(job_id, str(exc))
                    return
                logger.debug(
                    "run poll error for job %s (%d/%d): %s",
                    job_id,
                    consecutive_errors,
                    _MAX_RUN_POLL_ERRORS,
                    exc,
                )
            except Exception as exc:
                logger.exception("run watcher for job %s crashed", job_id)
                jobs.mark_failed(job_id, f"unexpected error: {type(exc).__name__}")
                return
            else:
                consecutive_errors = 0
                run_status = str(status.get("status") or "unknown")
                jobs.update_run_status(job_id, run_status)
                if run_status in TERMINAL_RUN_STATUSES:
                    _finish_from_run(jobs, job_id, run_status, status)
                    return
            time.sleep(poll_interval)
    except HermesError as exc:
        logger.info("async job %s failed to start: %s", job_id, exc)
        jobs.mark_failed(job_id, str(exc))
    except Exception as exc:
        # Final boundary for the watcher thread — nothing else will catch this.
        logger.exception("async job %s crashed", job_id)
        jobs.mark_failed(job_id, f"unexpected error: {type(exc).__name__}")
    finally:
        if session_lock is not None:
            session_lock.release()


def build_app(
    config: Config,
    client: HermesClient,
    jobs: JobStore | None = None,
    run_poll_interval: float = 1.0,
) -> FastMCP:
    """Create a FastMCP server with the hermes_ask, hermes_check,
    hermes_cancel, hermes_reset, hermes_sessions_list, and hermes_jobs_list
    tools wired up.

    `jobs` is exposed so tests can inject a store with a short TTL, a small
    capacity, or a JSONL log path. In normal use a fresh `JobStore` is
    created per app instance, persisting to `config.job_log_path`.

    `run_poll_interval` is the watcher's `get_run` polling cadence in
    seconds (tests pass a tiny value).
    """
    provider = StaticClientProvider(
        client_id=config.oauth_client_id,
        client_secret=config.oauth_client_secret,
        bearer_token=config.mcp_bearer_token,
        allowed_redirect_uris=frozenset(config.allowed_redirect_uris),
    )

    issuer_url = AnyHttpUrl(config.oauth_issuer_url)
    resource_server_url = AnyHttpUrl(f"{config.oauth_issuer_url}/mcp")

    mcp: FastMCP = FastMCP(
        "hermes-mcp",
        host=config.bind_host,
        port=config.bind_port,
        log_level=config.log_level,
        stateless_http=False,
        auth_server_provider=provider,
        auth=AuthSettings(
            issuer_url=issuer_url,
            resource_server_url=resource_server_url,
            client_registration_options=ClientRegistrationOptions(enabled=False),
            revocation_options=RevocationOptions(enabled=False),
        ),
        transport_security=_build_transport_security(config),
    )

    job_store = jobs if jobs is not None else JobStore(log_path=config.job_log_path or None)

    # Per-session serialization: one Hermes session runs one job at a time
    # (sync ask and every async watcher for that session queue on the same
    # lock); different sessions run in parallel. Locks are never evicted —
    # bounded by the number of distinct session ids seen this process.
    session_locks: dict[str, threading.Lock] = {}
    session_locks_guard = threading.Lock()

    def _session_lock_for(session_id: str | None) -> threading.Lock | None:
        if not session_id:
            return None
        with session_locks_guard:
            lock = session_locks.get(session_id)
            if lock is None:
                lock = threading.Lock()
                session_locks[session_id] = lock
            return lock

    @mcp.tool(description=_TOOL_DESCRIPTION)
    def hermes_ask(
        prompt: str,
        session_id: str | None = None,
        toolsets: list[str] | None = None,
        async_mode: bool = False,
    ) -> str:
        # HermesError propagates; FastMCP wraps any Exception in ToolError.
        if not async_mode:
            lock = _session_lock_for(session_id)
            if lock is not None:
                lock.acquire()
            try:
                return client.ask(prompt, session_id=session_id, toolsets=toolsets)
            finally:
                if lock is not None:
                    lock.release()

        job = job_store.create(prompt_chars=len(prompt), session_id=session_id)
        logger.info(
            "async job %s queued (prompt_chars=%d session=%s)",
            job.job_id,
            len(prompt),
            "y" if session_id else "n",
        )
        thread = threading.Thread(
            target=_watch_run,
            args=(
                client,
                job_store,
                job.job_id,
                prompt,
                session_id,
                _session_lock_for(session_id),
                run_poll_interval,
            ),
            name=f"hermes-job-{job.job_id[:8]}",
            daemon=True,
        )
        thread.start()
        return json.dumps({"job_id": job.job_id, "status": "pending"})

    @mcp.tool(description=_CHECK_TOOL_DESCRIPTION)
    def hermes_check(job_id: str) -> str:
        job = job_store.get(job_id)
        if job is None:
            return json.dumps({"job_id": job_id, "status": "unknown"})
        return json.dumps(job.to_dict())

    @mcp.tool(description=_RESET_TOOL_DESCRIPTION)
    def hermes_reset() -> str:
        cleared, by_status = job_store.reset_all()
        return json.dumps({"cleared": cleared, "by_status": by_status})

    @mcp.tool(description=_CANCEL_TOOL_DESCRIPTION)
    def hermes_cancel(job_id: str) -> str:
        job = job_store.get(job_id)
        if job is None:
            # Unknown id — never issued by this server, reaped, or wiped by
            # hermes_reset.
            return json.dumps({"job_id": job_id, "status": "unknown"})
        run_id = job.hermes_run_id
        if run_id and job.status not in TERMINAL_STATUSES:
            # Interrupt the gateway run FIRST, then tombstone locally. No
            # session lock here on purpose: this must not queue behind the
            # watcher it is trying to stop.
            _interrupt_run(client, run_id, queued=(job.run_status == "queued"))
        changed = job_store.mark_cancelled(job_id)
        job = job_store.get(job_id)
        if job is None:  # pragma: no cover - reap cannot hit a fresh tombstone
            return json.dumps({"job_id": job_id, "status": "unknown"})
        if changed:
            logger.info("async job %s cancelled by caller", job_id)
        return json.dumps(job.to_dict())

    @mcp.tool(description=_SESSIONS_TOOL_DESCRIPTION)
    def hermes_sessions_list() -> str:
        sessions = job_store.sessions_summary()
        return json.dumps({"sessions": sessions, "count": len(sessions)})

    @mcp.tool(description=_JOBS_TOOL_DESCRIPTION)
    def hermes_jobs_list(session_id: str | None = None, status: str | None = None) -> str:
        matches = job_store.list_jobs(session_id=session_id, status=status)
        return json.dumps({"jobs": [job.to_dict() for job in matches], "count": len(matches)})

    return mcp


def build_http_app(mcp: FastMCP, config: Config) -> Starlette:
    """The ASGI app to serve. Same as `mcp.streamable_http_app()`, except the
    authorization-server metadata advertises only `client_secret_post`: the
    SDK hard-codes `client_secret_basic` too, which our static client rejects
    (the SDK's `ClientAuthenticator` only checks the one registered method),
    so a client that picked it would fail to log in.
    """
    app = mcp.streamable_http_app()
    metadata = build_metadata(
        AnyHttpUrl(config.oauth_issuer_url),
        None,
        ClientRegistrationOptions(enabled=False),
        RevocationOptions(enabled=False),
    )
    metadata.token_endpoint_auth_methods_supported = [TOKEN_ENDPOINT_AUTH_METHOD]
    # First match wins, so this shadows the SDK's route of the same path.
    app.router.routes.insert(
        0,
        Route(
            "/.well-known/oauth-authorization-server",
            endpoint=cors_middleware(MetadataHandler(metadata).handle, ["GET", "OPTIONS"]),
            methods=["GET", "OPTIONS"],
        ),
    )
    return app


def serve(config: Config, client: HermesClient) -> None:
    mcp = build_app(config, client)
    logger.info(
        "hermes-mcp listening on %s:%d (transport=streamable-http, oauth issuer=%s, "
        "redirect_uris=%s, bearer=%s, job_log=%s)",
        config.bind_host,
        config.bind_port,
        config.oauth_issuer_url,
        ",".join(config.allowed_redirect_uris),
        "enabled" if config.mcp_bearer_token else "disabled",
        config.job_log_path or "disabled",
    )
    uvicorn.run(
        build_http_app(mcp, config),
        host=config.bind_host,
        port=config.bind_port,
        log_level=_uvicorn_log_level(config.log_level),
    )
