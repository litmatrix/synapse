"""Redacted agent invocation audit events."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.engine import Engine

from synapse.agent.errors import AgentError
from synapse.db.engine import session_scope
from synapse.db.models import AgentAuditEvent


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AgentAuditEventView(_StrictModel):
    id: str
    request_id: str
    created_at: str
    transport: str
    tool_name: str
    required_scope: str
    status: str
    error_code: str | None = None
    duration_ms: int
    token_fingerprint: str | None = None
    args_sha256: str | None = None
    result_bytes: int | None = None
    truncated: bool = False


class AuditLogger:
    def __init__(self, engine: Engine, *, enabled: bool = True) -> None:
        self._engine = engine
        self._enabled = enabled

    def record(
        self,
        *,
        request_id: str,
        transport: str,
        tool_name: str,
        required_scope: str,
        status: str,
        error_code: str | None,
        duration_ms: int,
        token_fingerprint: str | None,
        args_sha256: str | None,
        result_bytes: int | None,
        truncated: bool,
        fail_closed: bool = False,
    ) -> None:
        if not self._enabled:
            return
        event = AgentAuditEvent(
            id=str(uuid4()),
            request_id=request_id[:64],
            created_at=datetime.now(UTC),
            transport=transport[:16],
            tool_name=tool_name[:64],
            required_scope=required_scope[:16],
            status=status[:16],
            error_code=error_code[:64] if error_code else None,
            duration_ms=max(0, int(duration_ms)),
            token_fingerprint=token_fingerprint[:64] if token_fingerprint else None,
            args_sha256=args_sha256[:64] if args_sha256 else None,
            result_bytes=result_bytes,
            truncated=truncated,
        )
        try:
            with session_scope(self._engine) as session:
                session.add(event)
        except Exception as exc:
            if fail_closed:
                raise AgentError(
                    "audit_failed",
                    "agent audit log could not be persisted",
                ) from exc


def list_audit_events(engine: Engine, *, limit: int = 50) -> list[AgentAuditEventView]:
    bounded = max(1, min(int(limit), 200))
    with session_scope(engine) as session:
        rows = list(
            session.scalars(
                select(AgentAuditEvent)
                .order_by(AgentAuditEvent.created_at.desc(), AgentAuditEvent.id.desc())
                .limit(bounded)
            )
        )
    return [
        AgentAuditEventView(
            id=row.id,
            request_id=row.request_id,
            created_at=row.created_at.isoformat(),
            transport=row.transport,
            tool_name=row.tool_name,
            required_scope=row.required_scope,
            status=row.status,
            error_code=row.error_code,
            duration_ms=row.duration_ms,
            token_fingerprint=row.token_fingerprint,
            args_sha256=row.args_sha256,
            result_bytes=row.result_bytes,
            truncated=row.truncated,
        )
        for row in rows
    ]
