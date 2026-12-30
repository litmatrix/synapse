"""Authentication, scope, rate-limit, audit, and local HTTP security tests."""

from __future__ import annotations

import http.client
import json
import threading
from typing import Any

import pytest
from sqlalchemy import select

from synapse.agent import (
    AgentError,
    AgentRuntime,
    create_http_server,
    list_audit_events,
)
from synapse.db.base import PaperSource
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import AgentAuditEvent
from synapse.db.repositories import PaperRepository


def _http_call(
    port: int,
    method: str,
    path: str,
    *,
    token: str | None = None,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    request_headers: dict[str, str] = {}
    if token is not None:
        request_headers["Authorization"] = f"Bearer {token}"
    if body is not None:
        request_headers["Content-Type"] = "application/json"
    request_headers.update(headers or {})
    try:
        connection.request(method, path, body=body, headers=request_headers)
        response = connection.getresponse()
        payload = json.loads(response.read().decode("utf-8"))
        return (
            response.status,
            payload,
            {key.lower(): value for key, value in response.getheaders()},
        )
    finally:
        connection.close()


def test_auth_scopes_and_audit_redaction(agent_context: Any) -> None:
    runtime = agent_context.runtime
    token = agent_context.token
    missing = runtime.invoke("search_papers", {"query": ""}, token=None)
    assert missing.ok is False and missing.error is not None
    assert missing.error.code == "auth_required"
    wrong = runtime.invoke("search_papers", {"query": ""}, token="wrong-token")
    assert wrong.ok is False and wrong.error is not None
    assert wrong.error.code == "invalid_token"
    ok = runtime.invoke("search_papers", {"query": ""}, token=token)
    assert ok.ok is True

    # Read-only principal can read but cannot write or run.
    settings = agent_context.settings.model_copy(
        update={
            "agent_api": agent_context.settings.agent_api.model_copy(update={"scopes": ["read"]})
        }
    )
    readonly = AgentRuntime(settings=settings, engine=agent_context.engine)
    try:
        denied_write = readonly.invoke("create_collection", {"name": "Blocked"}, token=token)
        assert denied_write.ok is False and denied_write.error is not None
        assert denied_write.error.code == "insufficient_scope"
        denied_run = readonly.invoke(
            "run_pipeline",
            {"entity_a": "a", "entity_c": "b", "max_llm_calls": 1, "max_cost_usd": 0.1},
            token=token,
        )
        assert denied_run.ok is False and denied_run.error is not None
        assert denied_run.error.code == "insufficient_scope"
        read_ok = readonly.invoke("list_collections", {}, token=token)
        assert read_ok.ok is True
    finally:
        readonly.close()

    with session_scope(agent_context.engine) as session:
        rows = list(session.scalars(select(AgentAuditEvent).order_by(AgentAuditEvent.created_at)))
    assert rows
    serialized = json.dumps(
        [
            {
                "request_id": row.request_id,
                "tool_name": row.tool_name,
                "required_scope": row.required_scope,
                "status": row.status,
                "error_code": row.error_code,
                "token_fingerprint": row.token_fingerprint,
                "args_sha256": row.args_sha256,
            }
            for row in rows
        ]
    )
    assert token not in serialized
    assert "wrong-token" not in serialized
    assert all(row.args_sha256 is not None for row in rows)
    assert {row.status for row in rows} >= {"ok", "denied"}
    assert any(row.tool_name == "create_collection" and row.status == "denied" for row in rows)
    assert list_audit_events(agent_context.engine, limit=5)


def test_rate_limiting_and_response_truncation(agent_settings_factory: Any) -> None:
    settings = agent_settings_factory(
        token="rate-token",
        rate_limit_per_minute=60,
        rate_limit_burst=2,
        max_response_bytes=128,
    )
    run_migrations(settings.db.url)
    engine = create_db_engine(settings.db.url)
    clock = [0.0]

    def now() -> float:
        return clock[0]

    with session_scope(engine) as session:
        PaperRepository(session).upsert(
            source=PaperSource.PUBMED,
            source_id="900",
            pmid="900",
            title="A long stored paper title used to exercise response truncation",
        )
    runtime = AgentRuntime(settings=settings, engine=engine, clock=now)
    try:
        # Tiny max_response_bytes yields an explicit bounded fallback.
        first = runtime.invoke("search_papers", {"query": ""}, token="rate-token")
        assert first.ok is True and first.truncated is True
        assert "response_truncated" in first.warnings
        second = runtime.invoke("search_papers", {"query": ""}, token="rate-token")
        assert second.ok is True
        limited = runtime.invoke("search_papers", {"query": ""}, token="rate-token")
        assert limited.ok is False and limited.error is not None
        assert limited.error.code == "rate_limit_exceeded"
        retry_after = limited.error.details["retry_after_seconds"]
        assert retry_after >= 1
        clock[0] += 1.0
        recovered = runtime.invoke("search_papers", {"query": ""}, token="rate-token")
        assert recovered.ok is True
        events = list_audit_events(engine, limit=20)
        assert any(event.status == "rate_limited" for event in events)
    finally:
        runtime.close()
        engine.dispose()


def test_local_http_api_auth_limits_errors_and_cors(agent_context: Any) -> None:
    runtime = agent_context.runtime
    token = agent_context.token
    server = create_http_server(runtime, host="127.0.0.1", port=0)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    port = int(server.server_address[1])
    try:
        status, health, headers = _http_call(port, "GET", "/healthz")
        assert status == 200 and health["status"] == "ok"
        assert "access-control-allow-origin" not in headers

        status, unauthorized, _ = _http_call(port, "GET", "/openapi.json")
        assert status == 401 and unauthorized["error"]["code"] == "auth_required"
        status, schema, _ = _http_call(port, "GET", "/openapi.json", token=token)
        assert status == 200 and schema["openapi"] == "3.1.0"

        status, tools, _ = _http_call(port, "GET", "/v1/tools", token=token)
        assert status == 200 and tools["schema_version"] == "agent-tool-catalog-v1"
        assert "search_papers" in {tool["name"] for tool in tools["tools"]}

        status, bad_token, _ = _http_call(port, "GET", "/v1/tools", token="nope")
        assert status == 401 and bad_token["error"]["code"] == "invalid_token"

        status, result, _ = _http_call(
            port,
            "POST",
            "/v1/tools/search_papers",
            token=token,
            body=b'{"query": ""}',
        )
        assert status == 200 and result["schema_version"] == "agent-result-v1"
        assert result["ok"] is True

        status, invalid_json, _ = _http_call(
            port,
            "POST",
            "/v1/tools/search_papers",
            token=token,
            body=b"{bad",
        )
        assert status == 400 and invalid_json["error"]["code"] == "invalid_json"

        status, missing_auth, _ = _http_call(
            port,
            "POST",
            "/v1/tools/search_papers",
            body=b'{"query": ""}',
        )
        assert status == 401 and missing_auth["error"]["code"] == "auth_required"

        status, wrong_type, _ = _http_call(
            port,
            "POST",
            "/v1/tools/search_papers",
            token=token,
            body=b"{}",
            headers={"Content-Type": "text/plain"},
        )
        assert status == 415 and wrong_type["error"]["code"] == "invalid_tool_input"

        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            connection.putrequest("POST", "/v1/tools/search_papers")
            connection.putheader("Authorization", f"Bearer {token}")
            connection.putheader("Content-Type", "application/json")
            connection.putheader("Content-Length", str(10_000_000))
            connection.endheaders()
            raw_response = connection.getresponse()
            oversized = json.loads(raw_response.read().decode("utf-8"))
            assert raw_response.status == 413
            assert oversized["error"]["code"] == "request_too_large"
        finally:
            connection.close()

        status, options, headers = _http_call(port, "OPTIONS", "/v1/tools/search_papers")
        assert status == 405
        assert "access-control-allow-origin" not in headers
        assert headers.get("allow") == "GET, POST"

        with pytest.raises(AgentError) as remote:
            create_http_server(runtime, host="0.0.0.0", port=0)
        assert remote.value.code == "invalid_argument"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_injection_and_path_payloads_are_treated_as_plain_data(
    agent_context: Any, tmp_path: Any
) -> None:
    runtime = agent_context.runtime
    token = agent_context.token
    marker = tmp_path / "should-not-exist"
    payload = f"$(touch {marker}) ' OR 1=1 -- ../../etc/passwd"
    result = runtime.invoke("search_papers", {"query": payload}, token=token)
    assert result.ok is True
    assert not marker.exists()
    collection = runtime.invoke(
        "create_collection",
        {"name": "Injection ' OR 1=1 --", "description": "plain data"},
        token=token,
    )
    assert collection.ok is True and collection.data is not None
    assert collection.data["name"] == "Injection ' OR 1=1 --"
    # No tool accepts arbitrary filesystem paths; unknown fields are rejected.
    traversal = runtime.invoke(
        "get_run",
        {"run_id": "x", "path": "../../etc/passwd"},
        token=token,
    )
    assert traversal.ok is False and traversal.error is not None
    assert traversal.error.code == "invalid_tool_input"
    # The dummy local-discovery call fails safely because no documents exist.
    local = runtime.invoke(
        "run_local_discovery",
        {"query": "query", "max_llm_calls": 1, "max_cost_usd": 0.1},
        token=token,
    )
    assert local.ok is False and local.error is not None
    assert local.error.code == "local_corpus_error"
