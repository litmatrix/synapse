"""add similar-work candidates and embedding cache

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-24 16:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "similar_work_candidates",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("side", sa.String(length=2), nullable=True),
        sa.Column("anchor_pmid", sa.String(length=32), nullable=False),
        sa.Column("anchor_pmids", sa.JSON(), nullable=False),
        sa.Column("candidate_pmid", sa.String(length=32), nullable=False),
        sa.Column("method", sa.String(length=32), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("shared_neighbor_count", sa.Integer(), nullable=False),
        sa.Column("shared_neighbors", sa.JSON(), nullable=False),
        sa.Column("component_scores", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("exclusion_reason", sa.Text(), nullable=True),
        sa.Column("details", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["runs.id"],
            name=op.f("fk_similar_work_candidates_run_id_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_similar_work_candidates")),
        sa.UniqueConstraint(
            "run_id",
            "side",
            "method",
            "candidate_pmid",
            name=op.f("uq_similar_work_candidates_run_id_side_method_candidate_pmid"),
        ),
    )
    op.create_index(
        "ix_similar_work_candidates_run_id",
        "similar_work_candidates",
        ["run_id"],
        unique=False,
    )
    op.create_index(
        "ix_similar_work_candidates_candidate_pmid",
        "similar_work_candidates",
        ["candidate_pmid"],
        unique=False,
    )

    op.create_table(
        "paper_embeddings",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        sa.Column("vector", sa.JSON(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name=op.f("fk_paper_embeddings_paper_id_papers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_paper_embeddings")),
        sa.UniqueConstraint(
            "paper_id",
            "model",
            name=op.f("uq_paper_embeddings_paper_id_model"),
        ),
    )
    op.create_index(
        "ix_paper_embeddings_paper_id",
        "paper_embeddings",
        ["paper_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_paper_embeddings_paper_id", table_name="paper_embeddings")
    op.drop_table("paper_embeddings")
    op.drop_index(
        "ix_similar_work_candidates_candidate_pmid",
        table_name="similar_work_candidates",
    )
    op.drop_index("ix_similar_work_candidates_run_id", table_name="similar_work_candidates")
    op.drop_table("similar_work_candidates")
