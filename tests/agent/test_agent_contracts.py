"""Agent catalog, OpenAPI, and MCP schema contract tests."""

from __future__ import annotations

import json
from typing import Any

from synapse.agent import AgentToolCatalogV1, McpStdioServer, build_openapi_schema


def test_catalog_is_strict_versioned_and_bounded(agent_context: Any) -> None:
    catalog = agent_context.runtime.catalog()
    assert isinstance(catalog, AgentToolCatalogV1)
    assert catalog.schema_version == "agent-tool-catalog-v1"
    names = {tool.name for tool in catalog.tools}
    for required in (
        "search_papers",
        "get_paper",
        "list_local_documents",
        "get_local_document",
        "list_claims",
        "get_claim_evidence",
        "list_runs",
        "get_run",
        "get_dossier",
        "get_evidence_trail",
        "find_patterns",
        "get_bridge_paths",
        "get_communities",
        "diff_runs",
        "verify_run_audit",
        "get_validation_plan",
        "verify_validation_plan",
        "list_collections",
        "get_collection",
        "create_collection",
        "create_note",
        "run_pipeline",
        "run_local_discovery",
    ):
        assert required in names
    assert len(catalog.tools) >= 30
    for descriptor in catalog.tools:
        assert descriptor.required_scope in {"read", "write", "run"}
        assert descriptor.destructive is False
        assert descriptor.input_schema["type"] == "object"
        assert descriptor.output_schema
        assert descriptor.input_schema.get("additionalProperties") is False
        if descriptor.required_scope == "read":
            assert descriptor.read_only is True
        else:
            assert descriptor.read_only is False

    for spec in agent_context.runtime.registry.specs():
        fields = spec.input_model.model_fields
        if "limit" in fields:
            metadata = fields["limit"].metadata
            limits = [getattr(item, "le", None) for item in metadata if getattr(item, "le", None)]
            assert limits and max(limits) <= 100
        if spec.name == "run_pipeline":
            assert "max_llm_calls" in fields and fields["max_llm_calls"].is_required()
            assert "max_cost_usd" in fields and fields["max_cost_usd"].is_required()


def test_openapi_and_mcp_catalog_match_registry(agent_context: Any) -> None:
    runtime = agent_context.runtime
    catalog_names = [tool.name for tool in runtime.catalog().tools]
    schema = build_openapi_schema(runtime)
    assert schema["openapi"] == "3.1.0"
    assert schema["components"]["securitySchemes"]["bearerAuth"] == {
        "type": "http",
        "scheme": "bearer",
    }
    assert "/healthz" in schema["paths"]
    assert "/openapi.json" in schema["paths"]
    assert "/v1/tools" in schema["paths"]
    for name in catalog_names:
        path = schema["paths"][f"/v1/tools/{name}"]
        operation = path["post"]
        assert operation["security"] == [{"bearerAuth": []}]
        assert operation["operationId"] == f"tool_{name}"
        assert "$ref" in operation["requestBody"]["content"]["application/json"]["schema"]
    assert "/v1/tools/delete_collection" not in schema["paths"]

    server = McpStdioServer(runtime, token=agent_context.token)
    init = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"},
        }
    )
    assert init is not None
    assert init["result"]["capabilities"]["tools"]["listChanged"] is False
    assert init["result"]["serverInfo"]["name"] == "synapse"
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    listed = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert listed is not None
    mcp_tools = listed["result"]["tools"]
    assert [tool["name"] for tool in mcp_tools] == catalog_names
    assert all("inputSchema" in tool and "annotations" in tool for tool in mcp_tools)
    assert all(tool["annotations"]["destructiveHint"] is False for tool in mcp_tools)
    unknown = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "nope"})
    assert unknown is not None and unknown["error"]["code"] == -32601
    parse_error = json.loads(server.handle_line("{not-json") or "{}")
    assert parse_error["error"]["code"] == -32700


def test_tool_input_schemas_reject_extra_fields(agent_context: Any) -> None:
    result = agent_context.runtime.invoke(
        "search_papers",
        {"query": "x", "unexpected": True},
        token=agent_context.token,
    )
    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "invalid_tool_input"
    assert "unexpected" in json.dumps(result.error.model_dump(mode="json"))


def test_agent_result_and_error_envelopes_are_versioned(agent_context: Any) -> None:
    ok = agent_context.runtime.invoke("search_papers", {"query": ""}, token=agent_context.token)
    assert ok.schema_version == "agent-result-v1"
    assert ok.ok is True and ok.error is None and ok.data is not None
    denied = agent_context.runtime.invoke("search_papers", {"query": ""}, token="wrong")
    payload: dict[str, Any] = denied.model_dump(mode="json")
    assert denied.ok is False
    assert payload["error"]["code"] == "invalid_token"
    assert "test-agent-token" not in json.dumps(payload)
