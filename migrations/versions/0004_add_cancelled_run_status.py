"""add cancelled run status

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-20 13:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_OLD_STATUS = sa.Enum(
    "pending",
    "running",
    "completed",
    "failed",
    name="run_status",
    native_enum=False,
    create_constraint=True,
)
_NEW_STATUS = sa.Enum(
    "pending",
    "running",
    "completed",
    "failed",
    "cancelled",
    name="run_status",
    native_enum=False,
    create_constraint=True,
)


def upgrade() -> None:
    with op.batch_alter_table("runs", schema=None, recreate="always") as batch_op:
        batch_op.alter_column(
            "status",
            existing_type=_OLD_STATUS,
            type_=_NEW_STATUS,
            existing_nullable=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("runs", schema=None, recreate="always") as batch_op:
        batch_op.alter_column(
            "status",
            existing_type=_NEW_STATUS,
            type_=_OLD_STATUS,
            existing_nullable=False,
        )
