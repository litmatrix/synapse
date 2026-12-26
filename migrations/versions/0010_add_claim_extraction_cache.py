"""add claim extraction cache

Revision ID: 0010
Revises: 0009
Create Date: 2026-12-25 19:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "claim_extraction_cache",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("cache_key", sa.String(length=64), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("domain_profile", sa.String(length=64), nullable=False),
        sa.Column("domain_profile_version", sa.String(length=32), nullable=False),
        sa.Column("prompt_template_version", sa.String(length=32), nullable=False),
        sa.Column("schema_version", sa.String(length=32), nullable=False),
        sa.Column("claim_count", sa.Integer(), nullable=False),
        sa.Column("evidence_count", sa.Integer(), nullable=False),
        sa.Column("rejected_count", sa.Integer(), nullable=False),
        sa.Column("warnings", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name=op.f("fk_claim_extraction_cache_paper_id_papers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_claim_extraction_cache")),
        sa.UniqueConstraint(
            "paper_id",
            "cache_key",
            name=op.f("uq_claim_extraction_cache_paper_id_cache_key"),
        ),
    )
    op.create_index(
        "ix_claim_extraction_cache_paper_id",
        "claim_extraction_cache",
        ["paper_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_claim_extraction_cache_paper_id", table_name="claim_extraction_cache")
    op.drop_table("claim_extraction_cache")
