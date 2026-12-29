"""Minimal MCP-compatible JSON-RPC stdio server over the shared tool registry."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Iterator
from typing import Any, TextIO
from uuid import uuid4

from synapse import __version__
from synapse.agent.errors import AgentError, sanitize_details
from synapse.agent.runtime import AgentRuntime
from synapse.agent.schemas import AgentErrorViewV1


class McpStdioServer:
    """Newline-delimited JSON-RPC server for MCP initialize/tools methods."""

    def __init__(
        self,
        runtime: AgentRuntime,
        *,
        token: str | None = None,
    ) -> None:
        self._runtime = runtime
        if token is not None:
            self._token = token
        else:
            self._token = runtime.authorizer.configured_token()

    def _rpc_error(
        self,
        request_id: Any,
        code: int,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        error: dict[str, Any] = {"code": code, "message": message}
        if data:
            error["data"] = sanitize_details(data)
        return {"jsonrpc": "2.0", "id": request_id, "error": error}

    def _rpc_result(self, request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return self._rpc_error(None, -32600, "invalid JSON-RPC request")
        request_id = message.get("id")
        is_notification = "id" not in message
        method = message.get("method")
        params = message.get("params")
        if not isinstance(method, str) or not method:
            if is_notification:
                return None
            return self._rpc_error(request_id, -32600, "invalid JSON-RPC method")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            if is_notification:
                return None
            return self._rpc_error(request_id, -32602, "params must be an object")
        if method == "notifications/initialized" or method == "notifications/cancelled":
            return None
        if method == "initialize":
            requested = params.get("protocolVersion")
            protocol_version = (
                requested if isinstance(requested, str) and requested else "2025-03-26"
            )
            initialize_result: dict[str, Any] = {
                "protocolVersion": protocol_version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "synapse", "version": __version__},
            }
            return None if is_notification else self._rpc_result(request_id, initialize_result)
        if method == "ping":
            return None if is_notification else self._rpc_result(request_id, {})
        if method == "tools/list":
            tools_result: dict[str, Any] = {"tools": self._runtime.registry.describe_mcp_tools()}
            return None if is_notification else self._rpc_result(request_id, tools_result)
        if method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments", {})
            if not isinstance(name, str) or not name:
                return (
                    None
                    if is_notification
                    else self._rpc_error(request_id, -32602, "tools/call requires a tool name")
                )
            if not isinstance(arguments, dict):
                return (
                    None
                    if is_notification
                    else self._rpc_error(
                        request_id, -32602, "tools/call arguments must be an object"
                    )
                )
            envelope = self._runtime.invoke(
                name,
                arguments,
                token=self._token,
                transport="mcp_stdio",
                request_id=f"mcp-{uuid4()}",
            )
            envelope_dict = envelope.model_dump(mode="json")
            tool_result = {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            envelope_dict,
                            sort_keys=True,
                            separators=(",", ":"),
                            ensure_ascii=False,
                        ),
                    }
                ],
                "structuredContent": envelope_dict,
                "isError": not envelope.ok,
            }
            return None if is_notification else self._rpc_result(request_id, tool_result)
        if is_notification:
            return None
        return self._rpc_error(request_id, -32601, f"method not found: {method}")

    def handle_line(self, line: str) -> str | None:
        stripped = line.strip()
        if not stripped:
            return None
        try:
            message = json.loads(stripped)
        except json.JSONDecodeError:
            parse_response = self._rpc_error(None, -32700, "parse error")
            return json.dumps(parse_response, separators=(",", ":"))
        response: dict[str, Any] | None
        try:
            response = self.handle_message(message)
        except AgentError as exc:
            request_id = message.get("id") if isinstance(message, dict) else None
            response = self._rpc_error(
                request_id,
                -32000,
                exc.message,
                {"code": exc.code, **exc.details},
            )
        except Exception:
            request_id = message.get("id") if isinstance(message, dict) else None
            response = self._rpc_error(request_id, -32603, "internal error")
        if response is None:
            return None
        return json.dumps(response, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def serve(self, instream: Iterable[str] | None = None, outstream: TextIO | None = None) -> None:
        source: Iterator[str] = iter(instream if instream is not None else sys.stdin)
        sink = outstream if outstream is not None else sys.stdout
        for line in source:
            response = self.handle_line(line)
            if response is not None:
                sink.write(response + "\n")
                sink.flush()


# Re-exported for tests that validate errors without importing internals.
_ = AgentErrorViewV1
