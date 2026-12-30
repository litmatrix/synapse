"""MCP stdio protocol and tool-call tests (offline, no socket/network)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from synapse.agent import McpStdioServer
from synapse.db.base import PaperSource
from synapse.db.engine import session_scope
from synapse.db.repositories import PaperRepository


def test_mcp_stdio_initialize_list_call_and_error_flow(agent_context: Any) -> None:
    with session_scope(agent_context.engine) as session:
        PaperRepository(session).upsert(
            source=PaperSource.PUBMED,
            source_id="777",
            pmid="777",
            title="MCP Coolant Paper",
            abstract="Coolant evidence.",
        )
    token = agent_context.token
    server = McpStdioServer(agent_context.runtime, token=token)
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "search_papers", "arguments": {"query": "coolant"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "create_collection", "arguments": {"name": "MCP Project"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "not_a_tool", "arguments": {}},
        },
        {"jsonrpc": "2.0", "id": 6, "method": "missing/method"},
        {"jsonrpc": "2.0", "id": 7, "method": "ping"},
    ]
    input_lines = [json.dumps(item) for item in requests]
    output = io.StringIO()
    server.serve(instream=input_lines, outstream=output)
    lines = [line for line in output.getvalue().splitlines() if line.strip()]
    assert len(lines) == 7
    responses = [json.loads(line) for line in lines]
    assert token not in output.getvalue()
    assert responses[0]["id"] == 1
    assert responses[0]["result"]["protocolVersion"] == "2025-03-26"
    tools = responses[1]["result"]["tools"]
    assert any(tool["name"] == "search_papers" for tool in tools)
    search = responses[2]["result"]
    assert search["isError"] is False
    structured = search["structuredContent"]
    assert structured["ok"] is True and structured["tool"] == "search_papers"
    assert "MCP Coolant Paper" in json.dumps(structured)
    created = responses[3]["result"]
    assert created["isError"] is False
    assert created["structuredContent"]["data"]["name"] == "MCP Project"
    unknown_tool = responses[4]["result"]
    assert unknown_tool["isError"] is True
    assert unknown_tool["structuredContent"]["error"]["code"] == "tool_not_found"
    assert responses[5]["error"]["code"] == -32601
    assert responses[6]["result"] == {}

    # Parse errors are protocol errors and never include arbitrary input.
    parse_line = json.loads(server.handle_line("{broken") or "{}")
    assert parse_line["error"]["code"] == -32700


def test_mcp_stdio_requires_configured_token(agent_settings_factory: Any, tmp_path: Path) -> None:
    import pytest

    from synapse.agent import AgentError, AgentRuntime
    from synapse.db.engine import create_db_engine
    from synapse.db.migrations import run_migrations

    settings = agent_settings_factory()
    settings = settings.model_copy(
        update={"agent_api": settings.agent_api.model_copy(update={"auth_token": None})}
    )
    run_migrations(settings.db.url)
    engine = create_db_engine(settings.db.url)
    runtime = AgentRuntime(settings=settings, engine=engine)
    try:
        with pytest.raises(AgentError) as exc:
            McpStdioServer(runtime)
        assert exc.value.code == "auth_required"
    finally:
        runtime.close()
        engine.dispose()
