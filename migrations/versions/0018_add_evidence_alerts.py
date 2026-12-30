"""add alert baseline comparison and alert record tables

Revision ID: 0018
Revises: 0017
Create Date: 2027-01-01 12:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import synapse.db.base

revision: str = "0018"
down_revision: str | None = "0017"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "alert_baselines",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("collection_id", sa.String(length=36), nullable=True),
        sa.Column("scope_kind", sa.String(length=16), nullable=False),
        sa.Column("scope_key", sa.String(length=200), nullable=False),
        sa.Column("label", sa.Text(), nullable=True),
        sa.Column("query", sa.Text(), nullable=True),
        sa.Column("source_kind", sa.String(length=32), nullable=False),
        sa.Column("source_run_id", sa.String(length=36), nullable=True),
        sa.Column("source_local_run_id", sa.String(length=36), nullable=True),
        sa.Column("schema_version", sa.String(length=32), nullable=False),
        sa.Column("snapshot_hash", sa.String(length=64), nullable=False),
        sa.Column("snapshot", sa.JSON(), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "scope_kind IN ('collection','query')",
            name=op.f("ck_alert_baselines_valid_scope_kind"),
        ),
        sa.CheckConstraint(
            "source_kind IN ('collection','local_run','pipeline_run')",
            name=op.f("ck_alert_baselines_valid_source_kind"),
        ),
        sa.ForeignKeyConstraint(
            ["collection_id"],
            ["collections.id"],
            name=op.f("fk_alert_baselines_collection_id_collections"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_alert_baselines")),
        sa.UniqueConstraint(
            "scope_key",
            "snapshot_hash",
            name=op.f("uq_alert_baselines_scope_key_snapshot_hash"),
        ),
    )
    op.create_index(
        "ix_alert_baselines_collection_id_scope_kind",
        "alert_baselines",
        ["collection_id", "scope_kind"],
        unique=False,
    )

    op.create_table(
        "alert_comparisons",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("baseline_id", sa.String(length=36), nullable=False),
        sa.Column("collection_id", sa.String(length=36), nullable=True),
        sa.Column("new_snapshot_hash", sa.String(length=64), nullable=False),
        sa.Column("new_snapshot", sa.JSON(), nullable=False),
        sa.Column("counts", sa.JSON(), nullable=False),
        sa.Column("warnings", sa.JSON(), nullable=False),
        sa.Column("config_provenance", sa.JSON(), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["baseline_id"],
            ["alert_baselines.id"],
            name=op.f("fk_alert_comparisons_baseline_id_alert_baselines"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["collection_id"],
            ["collections.id"],
            name=op.f("fk_alert_comparisons_collection_id_collections"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_alert_comparisons")),
        sa.UniqueConstraint(
            "baseline_id",
            "new_snapshot_hash",
            name=op.f("uq_alert_comparisons_baseline_id_new_snapshot_hash"),
        ),
    )
    op.create_index(
        "ix_alert_comparisons_collection_id",
        "alert_comparisons",
        ["collection_id"],
        unique=False,
    )
    op.create_index(
        "ix_alert_comparisons_baseline_id",
        "alert_comparisons",
        ["baseline_id"],
        unique=False,
    )

    op.create_table(
        "alert_records",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("alert_key", sa.String(length=64), nullable=False),
        sa.Column("collection_id", sa.String(length=36), nullable=True),
        sa.Column("baseline_id", sa.String(length=36), nullable=False),
        sa.Column("comparison_id", sa.String(length=36), nullable=False),
        sa.Column("alert_kind", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("claim_key", sa.String(length=64), nullable=True),
        sa.Column("pattern_id", sa.String(length=128), nullable=True),
        sa.Column("subject", sa.Text(), nullable=True),
        sa.Column("predicate", sa.Text(), nullable=True),
        sa.Column("object", sa.Text(), nullable=True),
        sa.Column("polarity", sa.String(length=16), nullable=True),
        sa.Column("document_id", sa.Integer(), nullable=True),
        sa.Column("paper_id", sa.Integer(), nullable=True),
        sa.Column("run_id", sa.String(length=36), nullable=True),
        sa.Column("local_run_id", sa.String(length=36), nullable=True),
        sa.Column("evidence", sa.JSON(), nullable=False),
        sa.Column("provenance", sa.JSON(), nullable=False),
        sa.Column("reviewer", sa.String(length=64), nullable=True),
        sa.Column("review_note", sa.Text(), nullable=True),
        sa.Column("reviewed_at", synapse.db.base.UTCDateTime(timezone=True), nullable=True),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.Column("updated_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "alert_kind IN ('new_supporting_evidence','new_opposing_evidence',"
            "'new_contradiction','gap_filled','new_transfer_candidate',"
            "'source_document_changed','source_document_retracted')",
            name=op.f("ck_alert_records_valid_kind"),
        ),
        sa.CheckConstraint(
            "status IN ('open','acknowledged','dismissed')",
            name=op.f("ck_alert_records_valid_status"),
        ),
        sa.ForeignKeyConstraint(
            ["baseline_id"],
            ["alert_baselines.id"],
            name=op.f("fk_alert_records_baseline_id_alert_baselines"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["collection_id"],
            ["collections.id"],
            name=op.f("fk_alert_records_collection_id_collections"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["comparison_id"],
            ["alert_comparisons.id"],
            name=op.f("fk_alert_records_comparison_id_alert_comparisons"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_alert_records")),
        sa.UniqueConstraint("alert_key", name=op.f("uq_alert_records_alert_key")),
    )
    op.create_index(
        "ix_alert_records_collection_id_status_kind",
        "alert_records",
        ["collection_id", "status", "alert_kind"],
        unique=False,
    )
    op.create_index(
        "ix_alert_records_baseline_id_created_at",
        "alert_records",
        ["baseline_id", "created_at"],
        unique=False,
    )
    op.create_index(
        "ix_alert_records_comparison_id",
        "alert_records",
        ["comparison_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_table("alert_records")
    op.drop_table("alert_comparisons")
    op.drop_table("alert_baselines")
