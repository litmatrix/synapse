"""Local agent API: bounded tool catalog, auth/scopes, MCP stdio, and HTTP API."""

from synapse.agent.audit import AgentAuditEventView, AuditLogger, list_audit_events
from synapse.agent.auth import Authorizer, Principal
from synapse.agent.errors import AgentError, status_for_error
from synapse.agent.http_api import (
    LocalAgentHTTPServer,
    build_openapi_schema,
    create_http_server,
    is_loopback_host,
    serve_http,
    serve_http_in_thread,
)
from synapse.agent.mcp_server import McpStdioServer
from synapse.agent.rate_limit import RateLimitDecision, TokenBucketRateLimiter
from synapse.agent.runtime import AgentRuntime, create_agent_runtime
from synapse.agent.schemas import (
    AgentErrorEnvelopeV1,
    AgentErrorViewV1,
    AgentResultEnvelopeV1,
    AgentToolCatalogV1,
    AgentToolDescriptorV1,
)

__all__ = [
    "AgentAuditEventView",
    "AgentError",
    "AgentErrorEnvelopeV1",
    "AgentErrorViewV1",
    "AgentResultEnvelopeV1",
    "AgentRuntime",
    "AgentToolCatalogV1",
    "AgentToolDescriptorV1",
    "AuditLogger",
    "Authorizer",
    "LocalAgentHTTPServer",
    "McpStdioServer",
    "Principal",
    "RateLimitDecision",
    "TokenBucketRateLimiter",
    "build_openapi_schema",
    "create_agent_runtime",
    "create_http_server",
    "is_loopback_host",
    "list_audit_events",
    "serve_http",
    "serve_http_in_thread",
    "status_for_error",
]
