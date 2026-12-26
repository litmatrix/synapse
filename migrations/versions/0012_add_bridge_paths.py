"""add run-scoped bridge paths

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-26 11:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "bridge_paths",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("path_hash", sa.String(length=64), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("path_kind", sa.String(length=16), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("hops", sa.Integer(), nullable=False),
        sa.Column("nodes", sa.JSON(), nullable=False),
        sa.Column("labels", sa.JSON(), nullable=False),
        sa.Column("community_ids", sa.JSON(), nullable=False),
        sa.Column("crosses_communities", sa.Boolean(), nullable=False),
        sa.Column("score_components", sa.JSON(), nullable=False),
        sa.Column("source_anchors", sa.JSON(), nullable=False),
        sa.Column("target_anchors", sa.JSON(), nullable=False),
        sa.Column("steps", sa.JSON(), nullable=False),
        sa.Column("supporting_pmids", sa.JSON(), nullable=False),
        sa.Column("supporting_documents", sa.JSON(), nullable=False),
        sa.Column("supporting_claims", sa.JSON(), nullable=False),
        sa.Column("supporting_evidence", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["runs.id"],
            name=op.f("fk_bridge_paths_run_id_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_bridge_paths")),
        sa.UniqueConstraint(
            "run_id",
            "path_hash",
            name=op.f("uq_bridge_paths_run_id_path_hash"),
        ),
    )
    op.create_index("ix_bridge_paths_run_id", "bridge_paths", ["run_id"], unique=False)
    op.create_index(
        "ix_bridge_paths_run_id_rank",
        "bridge_paths",
        ["run_id", "rank"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_bridge_paths_run_id_rank", table_name="bridge_paths")
    op.drop_index("ix_bridge_paths_run_id", table_name="bridge_paths")
    op.drop_table("bridge_paths")
