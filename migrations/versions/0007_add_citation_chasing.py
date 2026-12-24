"""add citation chase edges and discovery paths

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-24 12:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "citation_edges",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("citing_pmid", sa.String(length=32), nullable=False),
        sa.Column("cited_pmid", sa.String(length=32), nullable=False),
        sa.Column("discovered_via", sa.String(length=16), nullable=False),
        sa.Column("queried_pmid", sa.String(length=32), nullable=False),
        sa.Column("first_hop", sa.Integer(), nullable=False),
        sa.Column("first_root_pmid", sa.String(length=32), nullable=False),
        sa.Column("record_metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["runs.id"],
            name=op.f("fk_citation_edges_run_id_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_citation_edges")),
        sa.UniqueConstraint(
            "run_id",
            "citing_pmid",
            "cited_pmid",
            name=op.f("uq_citation_edges_run_id_citing_pmid_cited_pmid"),
        ),
    )
    op.create_index("ix_citation_edges_run_id", "citation_edges", ["run_id"], unique=False)
    op.create_index(
        "ix_citation_edges_citing_pmid", "citation_edges", ["citing_pmid"], unique=False
    )
    op.create_index("ix_citation_edges_cited_pmid", "citation_edges", ["cited_pmid"], unique=False)

    op.create_table(
        "discovery_paths",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("path_kind", sa.String(length=20), nullable=False),
        sa.Column("side", sa.String(length=2), nullable=True),
        sa.Column("root_pmid", sa.String(length=32), nullable=False),
        sa.Column("target_pmid", sa.String(length=32), nullable=False),
        sa.Column("depth", sa.Integer(), nullable=False),
        sa.Column("nodes", sa.JSON(), nullable=False),
        sa.Column("steps", sa.JSON(), nullable=False),
        sa.Column("path_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["runs.id"],
            name=op.f("fk_discovery_paths_run_id_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_discovery_paths")),
        sa.UniqueConstraint(
            "run_id",
            "path_kind",
            "side",
            "root_pmid",
            "target_pmid",
            "path_hash",
            name=op.f("uq_discovery_paths_run_id_path_kind_side_root_pmid_target_pmid_path_hash"),
        ),
    )
    op.create_index("ix_discovery_paths_run_id", "discovery_paths", ["run_id"], unique=False)
    op.create_index(
        "ix_discovery_paths_target_pmid", "discovery_paths", ["target_pmid"], unique=False
    )
    op.create_index("ix_discovery_paths_root_pmid", "discovery_paths", ["root_pmid"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_discovery_paths_root_pmid", table_name="discovery_paths")
    op.drop_index("ix_discovery_paths_target_pmid", table_name="discovery_paths")
    op.drop_index("ix_discovery_paths_run_id", table_name="discovery_paths")
    op.drop_table("discovery_paths")
    op.drop_index("ix_citation_edges_cited_pmid", table_name="citation_edges")
    op.drop_index("ix_citation_edges_citing_pmid", table_name="citation_edges")
    op.drop_index("ix_citation_edges_run_id", table_name="citation_edges")
    op.drop_table("citation_edges")
