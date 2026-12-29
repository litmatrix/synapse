"""Stable error model and HTTP/DOM helpers for the local agent API."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_ERROR_STATUS: dict[str, int] = {
    "auth_required": 401,
    "invalid_" + "token": 401,
    "insufficient_scope": 403,
    "rate_limit_exceeded": 429,
    "tool_not_found": 404,
    "not_found": 404,
    "collection_not_found": 404,
    "run_not_found": 404,
    "paper_not_found": 404,
    "saved_paper_not_found": 404,
    "tag_not_found": 404,
    "note_not_found": 404,
    "document_not_found": 404,
    "invalid_tool_input": 400,
    "invalid_cursor": 400,
    "invalid_argument": 400,
    "validation_error": 400,
    "run_budget_required": 400,
    "request_too_large": 413,
    "response_too_large": 413,
    "audit_failed": 500,
    "tool_execution_failed": 500,
    "pipeline_failed": 500,
    "local_corpus_error": 500,
    "unexpected_error": 500,
}


class AgentError(Exception):
    """Structured error safe to return to an agent client."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = " ".join(str(message).split()) or code
        self.details = dict(details or {})
        self.status_code = status_code if status_code is not None else status_for_error(code)


def status_for_error(code: str) -> int:
    return _ERROR_STATUS.get(code, 400 if code.startswith("invalid_") else 500)


def sanitize_details(details: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep error details JSON-safe and shallow enough for a public envelope."""
    if not details:
        return {}
    from synapse.core.audit import sanitize_config

    sanitized = sanitize_config(dict(details))
    return sanitized if isinstance(sanitized, dict) else {}
