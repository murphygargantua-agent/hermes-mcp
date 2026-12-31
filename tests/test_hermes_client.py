from __future__ import annotations

from typing import Any

import httpx
import pytest

from hermes_mcp.hermes_client import HermesAPIError, HermesClient, HermesError

RUNS_URL = "http://127.0.0.1:8642/v1/runs"


def _client(timeout: int = 60, poll_interval: float = 0.01) -> HermesClient:
    return HermesClient(
        api_url="http://127.0.0.1:8642",
        api_key="k" * 32,
        model="hermes-agent",
        timeout_seconds=timeout,
        poll_interval_seconds=poll_interval,
    )


def _start_response(run_id: str = "run_1", status: str = "queued") -> httpx.Response:
    return httpx.Response(202, json={"run_id": run_id, "status": status})


def _status_response(status: str, **fields: object) -> httpx.Response:
    body: dict[str, object] = {"object": "hermes.run", "run_id": "run_1", "status": status}
    body.update(fields)
    return httpx.Response(200, json=body)


def _install(monkeypatch: pytest.MonkeyPatch, handler: Any) -> list[dict[str, Any]]:
    """Route httpx.request through `handler(method, url, kwargs)`; return the
    call-capture list (one dict per request, in order)."""
    captured: list[dict[str, Any]] = []

    def fake_request(method: str, url: str, **kwargs: Any) -> httpx.Response:
        captured.append({"method": method, "url": url, **kwargs})
        return handler(method, url, kwargs)

    monkeypatch.setattr("hermes_mcp.hermes_client.httpx.request", fake_request)
    return captured


def _one(response: httpx.Response) -> Any:
    """Handler returning a single canned response for any request."""

    def handler(_method: str, _url: str, _kwargs: dict[str, Any]) -> httpx.Response:
        return response

    return handler


def _ask_handler(poll_responses: list[httpx.Response]) -> Any:
    """Handler for ask(): POST /v1/runs admits the run, GETs walk the script.
    The last poll response repeats forever."""

    def handler(_method: str, url: str, _kwargs: dict[str, Any]) -> httpx.Response:
        if url == RUNS_URL:
            return _start_response()
        return poll_responses.pop(0) if len(poll_responses) > 1 else poll_responses[0]

    return handler


def test_constructor_validates_required_args() -> None:
    with pytest.raises(ValueError, match="api_url is required"):
        HermesClient(api_url="", api_key="k", model="m", timeout_seconds=10)
    with pytest.raises(ValueError, match="api_key is required"):
        HermesClient(api_url="http://localhost", api_key="", model="m", timeout_seconds=10)


# --- start_run ----------------------------------------------------------------


def test_start_run_posts_runs_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _install(monkeypatch, _one(_start_response("run_abc")))
    assert _client().start_run("ping") == "run_abc"
    assert len(captured) == 1
    call = captured[0]
    assert call["method"] == "POST"
    assert call["url"] == RUNS_URL
    assert call["json"] == {"input": "ping"}
    assert call["headers"]["Authorization"] == "Bearer " + "k" * 32
    assert "X-Hermes-Session-Id" not in call["headers"]


def test_start_run_forwards_session_id(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _install(monkeypatch, _one(_start_response()))
    _client().start_run("ping", session_id="sess-1")
    assert captured[0]["headers"]["X-Hermes-Session-Id"] == "sess-1"


def test_start_run_rejects_missing_run_id(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _one(httpx.Response(202, json={"status": "queued"})))
    with pytest.raises(HermesError, match="malformed"):
        _client().start_run("ping")


# --- get_run / stop_run / cancel_queued_run -----------------------------------


def test_get_run_fetches_pollable_status(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _install(monkeypatch, _one(_status_response("running")))
    out = _client().get_run("run_1")
    assert out["status"] == "running"
    assert captured[0]["method"] == "GET"
    assert captured[0]["url"] == RUNS_URL + "/run_1"


def test_get_run_rejects_missing_status(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _one(httpx.Response(200, json={"run_id": "run_1"})))
    with pytest.raises(HermesError, match="malformed"):
        _client().get_run("run_1")


def test_stop_run_posts_stop_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _install(monkeypatch, _one(_status_response("stopping")))
    out = _client().stop_run("run_1")
    assert out["status"] == "stopping"
    assert captured[0]["method"] == "POST"
    assert captured[0]["url"] == RUNS_URL + "/run_1/stop"


def test_cancel_queued_run_posts_cancel_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _install(monkeypatch, _one(_status_response("cancelled")))
    out = _client().cancel_queued_run("run_1")
    assert out["status"] == "cancelled"
    assert captured[0]["method"] == "POST"
    assert captured[0]["url"] == RUNS_URL + "/run_1/cancel"


def test_cancel_queued_run_409_raises_api_error_with_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gateway answers 409 run_not_cancellable once a run has started;
    the code and status must survive so callers can fall back to /stop."""
    secret = "GATEWAY_RESPONSE_BODY_SHOULD_NOT_LEAK"
    _install(
        monkeypatch,
        _one(
            httpx.Response(
                409,
                json={"error": {"code": "run_not_cancellable", "message": secret}},
            )
        ),
    )
    with pytest.raises(HermesAPIError) as excinfo:
        _client().cancel_queued_run("run_1")
    assert excinfo.value.status_code == 409
    assert excinfo.value.code == "run_not_cancellable"
    assert isinstance(excinfo.value, HermesError)  # still catchable generically
    assert secret not in str(excinfo.value)


# --- ask() (start + poll to terminal) -----------------------------------------


def test_ask_polls_until_completed(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _install(
        monkeypatch,
        _ask_handler(
            [
                _status_response("queued"),
                _status_response("running"),
                _status_response("completed", output="hi from hermes"),
            ]
        ),
    )
    assert _client().ask("ping") == "hi from hermes"
    starts = [c for c in captured if c["method"] == "POST" and c["url"] == RUNS_URL]
    polls = [c for c in captured if c["method"] == "GET"]
    assert len(starts) == 1
    assert len(polls) == 3


def test_ask_strips_whitespace(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(
        monkeypatch,
        _ask_handler([_status_response("completed", output="  spaced out  \n")]),
    )
    assert _client().ask("ping") == "spaced out"


def test_ask_forwards_session_id(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _install(monkeypatch, _ask_handler([_status_response("completed", output="ok")]))
    _client().ask("ping", session_id="sess-1")
    start = next(c for c in captured if c["method"] == "POST")
    assert start["headers"]["X-Hermes-Session-Id"] == "sess-1"


def test_ask_accepts_toolsets_but_ignores_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """Backward-compat: sync hermes_ask still passes toolsets, but the runs
    API has no toolset parameter — the body stays {"input": ...}."""
    captured = _install(monkeypatch, _ask_handler([_status_response("completed", output="ok")]))
    assert _client().ask("ping", toolsets=["hermes-telegram"]) == "ok"
    start = next(c for c in captured if c["method"] == "POST")
    assert start["json"] == {"input": "ping"}


def test_ask_failed_run_raises_with_gateway_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(
        monkeypatch,
        _ask_handler([_status_response("failed", error="agent exploded")]),
    )
    with pytest.raises(HermesError, match="agent exploded"):
        _client().ask("ping")


def test_ask_failed_run_without_error_still_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _ask_handler([_status_response("failed")]))
    with pytest.raises(HermesError, match="unknown error"):
        _client().ask("ping")


def test_ask_cancelled_run_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _ask_handler([_status_response("cancelled")]))
    with pytest.raises(HermesError, match="ended as cancelled"):
        _client().ask("ping")


def test_ask_keeps_polling_through_non_terminal_statuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """waiting_for_approval and stopping are not terminal — ask must not
    mistake them for an ending."""
    _install(
        monkeypatch,
        _ask_handler(
            [
                _status_response("waiting_for_approval"),
                _status_response("stopping"),
                _status_response("completed", output="approved and done"),
            ]
        ),
    )
    assert _client().ask("ping") == "approved and done"


def test_ask_times_out_on_endless_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """timeout_seconds bounds the whole start+poll cycle."""
    _install(monkeypatch, _ask_handler([_status_response("running")]))
    with pytest.raises(HermesError, match="timed out after 0s waiting for run"):
        _client(timeout=0).ask("ping")


# --- transport and gateway failures -------------------------------------------


def test_ask_translates_401_to_actionable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _one(httpx.Response(401, text="unauthorized")))
    with pytest.raises(HermesError, match="rejected the API key"):
        _client().ask("ping")


def test_ask_propagates_non_200(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _one(httpx.Response(500, text="boom")))
    with pytest.raises(HermesError, match="returned HTTP 500"):
        _client().ask("ping")


def test_ask_translates_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_kw: object) -> httpx.Response:
        raise httpx.ConnectTimeout("slow")

    monkeypatch.setattr("hermes_mcp.hermes_client.httpx.request", boom)
    with pytest.raises(HermesError, match="timed out after"):
        _client().ask("ping")


def test_ask_translates_transport_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_kw: object) -> httpx.Response:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr("hermes_mcp.hermes_client.httpx.request", boom)
    with pytest.raises(HermesError, match="request failed"):
        _client().ask("ping")


def test_ask_handles_malformed_response(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _one(httpx.Response(200, text="this is not json")))
    with pytest.raises(HermesError, match="malformed"):
        _client().ask("ping")


def test_ask_rejects_non_object_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """A gateway that answers a list instead of an object must fail fast so
    the operator notices, not be indexed into blindly."""
    _install(monkeypatch, _one(httpx.Response(202, json=["run_1"])))
    with pytest.raises(HermesError, match="malformed"):
        _client().ask("ping")


def test_ask_does_not_echo_response_body_in_user_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A misbehaving gateway must not be able to inject content into the
    user-visible error string. Body lands in DEBUG only."""
    secret_marker = "GATEWAY_RESPONSE_BODY_SHOULD_NOT_LEAK"
    _install(monkeypatch, _one(httpx.Response(500, text=secret_marker)))
    try:
        _client().ask("ping")
    except HermesError as exc:
        assert secret_marker not in str(exc)
    else:
        raise AssertionError("expected HermesError")


def test_ask_does_not_log_prompt_at_info(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Privacy invariant: prompt body never appears in INFO logs."""
    _install(monkeypatch, _ask_handler([_status_response("completed", output="ok")]))
    with caplog.at_level("INFO", logger="hermes_mcp.hermes_client"):
        _client().ask("VERY-PRIVATE-PROMPT-CONTENT-XYZ")
    for rec in caplog.records:
        assert "VERY-PRIVATE-PROMPT-CONTENT-XYZ" not in rec.message
