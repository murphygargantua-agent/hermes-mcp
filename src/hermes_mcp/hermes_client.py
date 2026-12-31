"""HTTP client for the Hermes Agent gateway's durable `/v1/runs` API.

Each `hermes_ask` call becomes a run on the running hermes-gateway (default
`http://127.0.0.1:8642`):

  - ``POST /v1/runs`` (``{"input": "<text>"}``) admits the prompt and returns
    ``{"run_id", "status"}`` immediately — no long-lived HTTP request ties a
    caller to the run's duration.
  - ``GET /v1/runs/{run_id}`` returns the pollable status dict
    (``queued`` / ``running`` / ``waiting_for_approval`` / ``stopping`` /
    ``completed`` / ``failed`` / ``cancelled`` / ``interrupted``; on terminal
    statuses also ``output``, ``error``, ``session_id``, ``usage``).
  - ``POST /v1/runs/{run_id}/stop`` interrupts a running run.
  - ``POST /v1/runs/{run_id}/cancel`` withdraws a still-queued run (409
    ``run_not_cancellable`` once it has started).

The gateway runs the same `AIAgent.run_conversation` loop that drives
Telegram, so any MCP client (Claude, Codex, Cursor, ...) — talking through
this bridge — gets the same brain (skills, sessions, tool execution) Hermes
already has loaded.

`ask()` keeps the old blocking contract for sync `hermes_ask`: it starts a
run and polls ``get_run`` until the run reaches a terminal status (bounded by
`timeout_seconds` total).

Security:
  - HTTPS-or-localhost; the gateway is bound to 127.0.0.1 by default.
  - Bearer auth via `API_SERVER_KEY` (configured here as `HERMES_API_KEY`).
  - Prompt bodies are NOT logged at INFO level (privacy by default).
  - Gateway response bodies are NOT echoed in user-visible errors.
"""

from __future__ import annotations

import json
import logging
import time
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

DEFAULT_POLL_INTERVAL_SECONDS = 1.0

# Run statuses the gateway never leaves again. `interrupted` is a gateway
# shutdown outcome; everything else (queued, running, waiting_for_approval,
# stopping) still means "keep polling".
TERMINAL_RUN_STATUSES: frozenset[str] = frozenset(
    {"completed", "failed", "cancelled", "interrupted"}
)


class HermesError(Exception):
    """Raised when a hermes gateway call fails."""


class HermesAPIError(HermesError):
    """A gateway HTTP error that carries the status code and machine-readable
    `code` so callers can branch (e.g. fall back from /cancel to /stop on 409).

    The response body is still never echoed into the message.
    """

    def __init__(self, message: str, *, status_code: int, code: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def _error_code(response: httpx.Response) -> str | None:
    """Best-effort extraction of the gateway's machine-readable error `code`.

    Tolerates both `{"error": {"code": ...}}` and `{"code": ...}` shapes; any
    parsing failure yields None (the code is informational only).
    """
    try:
        payload: object = response.json()
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    error: object = payload.get("error")
    if isinstance(error, dict):
        inner: object = error.get("code")
        if isinstance(inner, str):
            return inner
    code: object = payload.get("code")
    return code if isinstance(code, str) else None


class HermesClient:
    """Calls the gateway's `/v1/runs` endpoints."""

    def __init__(
        self,
        api_url: str,
        api_key: str,
        model: str,
        timeout_seconds: int,
        *,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
    ) -> None:
        if not api_url:
            raise ValueError("api_url is required")
        if not api_key:
            raise ValueError("api_key is required")
        self._runs_url = api_url.rstrip("/") + "/v1/runs"
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds
        self._poll_interval = poll_interval_seconds

    # --- HTTP plumbing ---------------------------------------------------------

    def _headers(self, session_id: str | None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if session_id:
            headers["X-Hermes-Session-Id"] = session_id
        return headers

    def _request(
        self,
        method: str,
        url: str,
        *,
        body: dict[str, object] | None = None,
        session_id: str | None = None,
        expect: tuple[int, ...] = (200,),
    ) -> dict[str, object]:
        """Perform one runs request and return the parsed JSON object.

        Raises `HermesAPIError` (a `HermesError`) for unexpected HTTP statuses
        and `HermesError` for transport/parse failures. Response bodies never
        reach user-visible error strings — they land in DEBUG logs only.
        """
        logger.debug("hermes runs request method=%s url=%s", method, url)
        try:
            response = httpx.request(
                method,
                url,
                json=body,
                headers=self._headers(session_id),
                timeout=self._timeout,
                follow_redirects=False,
            )
        except httpx.TimeoutException as exc:
            raise HermesError(f"hermes gateway timed out after {self._timeout}s") from exc
        except httpx.HTTPError as exc:
            raise HermesError(f"hermes gateway request failed: {exc}") from exc

        if response.status_code == 401:
            raise HermesError(
                "hermes gateway rejected the API key (401). "
                "Check HERMES_API_KEY matches API_SERVER_KEY in ~/.hermes/.env."
            )
        if response.status_code not in expect:
            # Don't echo the body — a misbehaving gateway could put sensitive
            # content (or attacker-controlled bytes) there. Body lands in DEBUG.
            logger.debug("hermes gateway error body: %s", response.text[:1000])
            raise HermesAPIError(
                f"hermes gateway returned HTTP {response.status_code}; "
                "see DEBUG logs for the response body.",
                status_code=response.status_code,
                code=_error_code(response),
            )
        try:
            data = response.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise HermesError(f"hermes gateway returned malformed response: {exc}") from exc
        if not isinstance(data, dict):
            raise HermesError(
                f"hermes gateway returned malformed response: "
                f"expected a JSON object, got {type(data).__name__}"
            )
        return data

    # --- run lifecycle ---------------------------------------------------------

    def start_run(self, prompt: str, session_id: str | None = None) -> str:
        """Admit `prompt` as a new run; return its `run_id` immediately.

        When `session_id` is provided it is forwarded as
        `X-Hermes-Session-Id`, so the gateway threads the run into an
        existing conversation session.
        """
        logger.info(
            "hermes run start endpoint=%s prompt_chars=%d session=%s timeout=%ds",
            self._runs_url,
            len(prompt),
            "y" if session_id else "n",
            self._timeout,
        )
        data = self._request(
            "POST",
            self._runs_url,
            body={"input": prompt},
            session_id=session_id,
            expect=(200, 202),
        )
        run_id = data.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise HermesError("hermes gateway returned malformed response: missing run_id")
        return run_id

    def get_run(self, run_id: str) -> dict[str, object]:
        """Fetch the pollable status dict for `run_id`."""
        data = self._request("GET", f"{self._runs_url}/{quote(run_id, safe='')}")
        if not isinstance(data.get("status"), str):
            raise HermesError("hermes gateway returned malformed response: missing status")
        return data

    def stop_run(self, run_id: str) -> dict[str, object]:
        """Interrupt a running run (`POST /v1/runs/{run_id}/stop`).

        Returns the gateway's status dict (e.g. `{"run_id", "status":
        "stopping"}`); a run that already finished comes back as its terminal
        status. Raises `HermesAPIError` (409 `run_not_active`) when the
        gateway no longer has the run in-process.
        """
        logger.info("hermes run stop run_id=%s", run_id)
        return self._request("POST", f"{self._runs_url}/{quote(run_id, safe='')}/stop")

    def cancel_queued_run(self, run_id: str) -> dict[str, object]:
        """Withdraw a still-queued run (`POST /v1/runs/{run_id}/cancel`).

        Once the run has started the gateway answers 409
        `run_not_cancellable`; use `stop_run` for that case.
        """
        logger.info("hermes run cancel run_id=%s", run_id)
        return self._request("POST", f"{self._runs_url}/{quote(run_id, safe='')}/cancel")

    # --- blocking convenience --------------------------------------------------

    def ask(
        self,
        prompt: str,
        session_id: str | None = None,
        toolsets: list[str] | None = None,
    ) -> str:
        """Start a run for `prompt` and block until it produces a final answer.

        If `session_id` is provided, it is forwarded as `X-Hermes-Session-Id`
        so the gateway threads the call into an existing session. Polls
        `get_run` every `poll_interval_seconds` until the run reaches a
        terminal status, capped at `timeout_seconds` in total.

        `toolsets` is accepted for backward-compat but ignored — toolset
        selection now lives in Hermes config (`platform_toolsets.api_server`),
        and the runs API has no toolset parameter.
        """
        del toolsets

        run_id = self.start_run(prompt, session_id=session_id)
        deadline = time.monotonic() + self._timeout
        while True:
            status = self.get_run(run_id)
            run_status = str(status.get("status"))
            if run_status == "completed":
                output = status.get("output")
                if not isinstance(output, str):
                    raise HermesError("hermes gateway returned malformed response: missing output")
                return output.strip()
            if run_status == "failed":
                raise HermesError(f"hermes run {run_id} failed: {_run_error(status)}")
            if run_status in {"cancelled", "interrupted"}:
                raise HermesError(
                    f"hermes run {run_id} ended as {run_status} before producing a result"
                )
            if time.monotonic() >= deadline:
                raise HermesError(
                    f"hermes gateway timed out after {self._timeout}s waiting for run {run_id}"
                )
            logger.debug(
                "hermes run %s status=%s; polling again in %.1fs",
                run_id,
                run_status,
                self._poll_interval,
            )
            time.sleep(self._poll_interval)


def _run_error(status: dict[str, object]) -> str:
    """Human-readable failure text from a terminal run status."""
    error = status.get("error")
    if isinstance(error, str) and error.strip():
        return error.strip()
    return "unknown error"
