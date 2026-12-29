"""Optional dependency-free local HTTP API and OpenAPI 3.1 schema."""

from __future__ import annotations

import ipaddress
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from pydantic import BaseModel

from synapse import __version__
from synapse.agent.errors import AgentError, sanitize_details, status_for_error
from synapse.agent.registry import error_envelope
from synapse.agent.runtime import AgentRuntime
from synapse.agent.schemas import (
    AgentErrorEnvelopeV1,
    AgentErrorViewV1,
    AgentResultEnvelopeV1,
)
from synapse.config import Settings

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _add_component_schema(
    components: dict[str, Any],
    model: type[BaseModel],
    name: str,
) -> str:
    raw = model.model_json_schema(ref_template="#/components/schemas/{model}")
    definitions = raw.pop("$defs", {})
    for definition_name, definition in definitions.items():
        components.setdefault(definition_name, definition)
    components[name] = raw
    return f"#/components/schemas/{name}"


def build_openapi_schema(runtime: AgentRuntime) -> dict[str, Any]:
    """Build an OpenAPI 3.1 document from the same strict tool models as MCP."""
    components: dict[str, Any] = {}
    _add_component_schema(components, AgentResultEnvelopeV1, "AgentResultEnvelopeV1")
    _add_component_schema(components, AgentErrorEnvelopeV1, "AgentErrorEnvelopeV1")
    paths: dict[str, Any] = {
        "/healthz": {
            "get": {
                "operationId": "healthz",
                "summary": "Minimal liveness check (no auth)",
                "responses": {"200": {"description": "Service is alive"}},
            }
        },
        "/openapi.json": {
            "get": {
                "operationId": "openapi_schema",
                "summary": "This OpenAPI schema",
                "security": [{"bearerAuth": []}],
                "responses": {"200": {"description": "OpenAPI 3.1 document"}},
            }
        },
        "/v1/tools": {
            "get": {
                "operationId": "list_agent_tools",
                "summary": "List available agent tools and their schemas",
                "security": [{"bearerAuth": []}],
                "responses": {"200": {"description": "Tool catalog"}},
            }
        },
    }
    for spec in runtime.registry.specs():
        input_ref = _add_component_schema(components, spec.input_model, f"ToolInput_{spec.name}")
        output_ref = _add_component_schema(components, spec.output_model, f"ToolOutput_{spec.name}")
        paths[f"/v1/tools/{spec.name}"] = {
            "post": {
                "operationId": f"tool_{spec.name}",
                "summary": spec.description,
                "tags": [spec.scope],
                "security": [{"bearerAuth": []}],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {"$ref": input_ref},
                        }
                    },
                },
                "responses": {
                    "200": {
                        "description": "Bounded tool result",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": output_ref},
                            }
                        },
                    },
                    "default": {
                        "description": "Stable agent error envelope",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/AgentErrorEnvelopeV1"}
                            }
                        },
                    },
                },
            }
        }
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "Synapse Local Agent API",
            "version": __version__,
            "description": "Loopback-only, token-authenticated, bounded local agent tools.",
        },
        "servers": [
            {
                "url": (
                    f"http://{runtime.settings.agent_api.http_host}:"
                    f"{runtime.settings.agent_api.http_port}"
                )
            }
        ],
        "security": [{"bearerAuth": []}],
        "paths": paths,
        "components": {
            "securitySchemes": {
                "bearerAuth": {"type": "http", "scheme": "bearer"},
            },
            "schemas": components,
        },
    }


def is_loopback_host(host: str) -> bool:
    if host.strip().casefold() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip()).is_loopback
    except ValueError:
        return False


class LocalAgentHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], runtime: AgentRuntime) -> None:
        self.runtime = runtime
        super().__init__(address, AgentRequestHandler)


class AgentRequestHandler(BaseHTTPRequestHandler):
    server: LocalAgentHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    @property
    def runtime(self) -> AgentRuntime:
        return self.server.runtime

    def _send_json(
        self,
        status: int,
        payload: Any,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_error_payload(
        self,
        status: int,
        request_id: str,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        envelope = AgentErrorEnvelopeV1(
            request_id=request_id,
            error=AgentErrorViewV1(code=code, message=message, details=sanitize_details(details)),
        )
        self._send_json(status, envelope.model_dump(mode="json"), extra_headers=extra_headers)

    def _request_id(self) -> str:
        raw = self.headers.get("X-Request-Id")
        if raw and _REQUEST_ID_RE.match(raw):
            return raw
        return f"http-{uuid4()}"

    def _bearer_token(self) -> str | None:
        header = self.headers.get("Authorization")
        if not header:
            return None
        parts = header.split(None, 1)
        if len(parts) != 2 or parts[0].casefold() != "bearer":
            return None
        return parts[1].strip() or None

    def _require_auth(self, request_id: str) -> str | None:
        token = self._bearer_token()
        try:
            self.runtime.authenticate(token)
        except AgentError as exc:
            self._send_error_payload(
                exc.status_code,
                request_id,
                exc.code,
                exc.message,
                details=exc.details,
            )
            return None
        return token

    def do_GET(self) -> None:  # noqa: N802
        request_id = self._request_id()
        path = urlsplit(self.path).path
        if path == "/healthz":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "service": "synapse",
                    "version": __version__,
                },
            )
            return
        if path == "/openapi.json":
            if self._require_auth(request_id) is None:
                return
            self._send_json(200, build_openapi_schema(self.runtime))
            return
        if path == "/v1/tools":
            token = self._require_auth(request_id)
            if token is None:
                return
            try:
                principal = self.runtime.authenticate(token)
                self.runtime.authorizer.authorize(principal, "read")
            except AgentError as exc:
                self._send_error_payload(
                    exc.status_code,
                    request_id,
                    exc.code,
                    exc.message,
                    details=exc.details,
                )
                return
            self._send_json(200, self.runtime.catalog().model_dump(mode="json"))
            return
        self._send_error_payload(
            404,
            request_id,
            "not_found",
            "route not found",
        )

    def do_POST(self) -> None:  # noqa: N802
        request_id = self._request_id()
        path = urlsplit(self.path).path
        prefix = "/v1/tools/"
        if not path.startswith(prefix) or "/" in path[len(prefix) :]:
            self._send_error_payload(404, request_id, "tool_not_found", "tool route not found")
            return
        tool_name = unquote(path[len(prefix) :])
        if not tool_name:
            self._send_error_payload(400, request_id, "invalid_tool_input", "missing tool name")
            return
        token = self._require_auth(request_id)
        if token is None:
            return
        content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().casefold()
        if content_type != "application/json":
            self._send_error_payload(
                415,
                request_id,
                "invalid_tool_input",
                "Content-Type must be application/json",
            )
            return
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self._send_error_payload(
                411,
                request_id,
                "invalid_tool_input",
                "Content-Length header is required",
            )
            return
        try:
            length = int(raw_length)
        except ValueError:
            self._send_error_payload(
                400, request_id, "invalid_tool_input", "invalid Content-Length"
            )
            return
        if length < 0:
            self._send_error_payload(
                400, request_id, "invalid_tool_input", "invalid Content-Length"
            )
            return
        max_bytes = self.runtime.settings.agent_api.max_request_bytes
        if length > max_bytes:
            self._send_error_payload(
                413,
                request_id,
                "request_too_large",
                f"request body exceeds {max_bytes} bytes",
            )
            return
        raw = self.rfile.read(length)
        try:
            arguments = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_error_payload(
                400, request_id, "invalid_json", "request body is not valid JSON"
            )
            return
        if not isinstance(arguments, dict):
            self._send_error_payload(
                400,
                request_id,
                "invalid_tool_input",
                "request body must be a JSON object",
            )
            return
        result = self.runtime.invoke(
            tool_name,
            arguments,
            token=token,
            transport="http",
            request_id=request_id,
        )
        if result.ok:
            self._send_json(200, result.model_dump(mode="json"))
            return
        error = result.error
        if error is None:
            self._send_error_payload(500, request_id, "unexpected_error", "tool call failed")
            return
        status = status_for_error(error.code)
        headers: dict[str, str] = {}
        if error.code == "rate_limit_exceeded":
            retry_after = error.details.get("retry_after_seconds", 1)
            headers["Retry-After"] = str(retry_after)
        self._send_json(
            status,
            error_envelope(result).model_dump(mode="json"),
            extra_headers=headers,
        )

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_error_payload(
            405,
            self._request_id(),
            "invalid_argument",
            "CORS preflight is not enabled",
            extra_headers={"Allow": "GET, POST"},
        )


def create_http_server(
    runtime: AgentRuntime,
    *,
    host: str | None = None,
    port: int | None = None,
    allow_remote: bool = False,
) -> LocalAgentHTTPServer:
    runtime.authorizer.configured_token()
    settings: Settings = runtime.settings
    resolved_host = host if host is not None else settings.agent_api.http_host
    resolved_port = port if port is not None else settings.agent_api.http_port
    if not is_loopback_host(resolved_host) and not (
        allow_remote or settings.agent_api.http_allow_remote
    ):
        raise AgentError(
            "invalid_argument",
            "refusing to bind agent HTTP API to a non-loopback address without explicit allow_remote",
        )
    return LocalAgentHTTPServer((resolved_host, resolved_port), runtime)


def serve_http(
    runtime: AgentRuntime,
    *,
    host: str | None = None,
    port: int | None = None,
    allow_remote: bool = False,
) -> None:
    server = create_http_server(runtime, host=host, port=port, allow_remote=allow_remote)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def serve_http_in_thread(
    runtime: AgentRuntime,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[LocalAgentHTTPServer, threading.Thread]:
    server = create_http_server(runtime, host=host, port=port)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    return server, thread


_ = (sys,)
