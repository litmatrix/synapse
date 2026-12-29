"""add agent audit events

Revision ID: 0015
Revises: 0014
Create Date: 2026-12-29 12:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import synapse.db.base

revision: str = "0015"
down_revision: str | None = "0014"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "agent_audit_events",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.Column("transport", sa.String(length=16), nullable=False),
        sa.Column("tool_name", sa.String(length=64), nullable=False),
        sa.Column("required_scope", sa.String(length=16), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=False),
        sa.Column("token_fingerprint", sa.String(length=64), nullable=True),
        sa.Column("args_sha256", sa.String(length=64), nullable=True),
        sa.Column("result_bytes", sa.Integer(), nullable=True),
        sa.Column("truncated", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_agent_audit_events")),
    )
    op.create_index(
        "ix_agent_audit_events_created_at",
        "agent_audit_events",
        ["created_at"],
        unique=False,
    )
    op.create_index(
        "ix_agent_audit_events_request_id",
        "agent_audit_events",
        ["request_id"],
        unique=False,
    )
    op.create_index(
        "ix_agent_audit_events_tool_name",
        "agent_audit_events",
        ["tool_name"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_agent_audit_events_tool_name", table_name="agent_audit_events")
    op.drop_index("ix_agent_audit_events_request_id", table_name="agent_audit_events")
    op.drop_index("ix_agent_audit_events_created_at", table_name="agent_audit_events")
    op.drop_table("agent_audit_events")
