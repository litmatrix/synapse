"""add local run collection scope provenance

Revision ID: 0016
Revises: 0015
Create Date: 2026-12-30 12:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0016"
down_revision: str | None = "0015"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("local_runs", schema=None) as batch_op:
        batch_op.add_column(sa.Column("scope_collection_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("scope_fingerprint", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("scope_provenance", sa.JSON(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("local_runs", schema=None) as batch_op:
        batch_op.drop_column("scope_provenance")
        batch_op.drop_column("scope_fingerprint")
        batch_op.drop_column("scope_collection_id")
