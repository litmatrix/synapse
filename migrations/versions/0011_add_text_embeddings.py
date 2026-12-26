"""add generic text embeddings cache

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-26 10:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "text_embeddings",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("target_kind", sa.String(length=32), nullable=False),
        sa.Column("target_id", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        sa.Column("vector", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_text_embeddings")),
        sa.UniqueConstraint(
            "target_kind",
            "target_id",
            "model",
            name=op.f("uq_text_embeddings_target_kind_target_id_model"),
        ),
    )
    op.create_index(
        "ix_text_embeddings_target_kind_model",
        "text_embeddings",
        ["target_kind", "model"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_text_embeddings_target_kind_model", table_name="text_embeddings")
    op.drop_table("text_embeddings")
