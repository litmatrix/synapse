"""add longitudinal claim ledger tables and note target

Revision ID: 0017
Revises: 0016
Create Date: 2026-12-31 12:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import synapse.db.base

revision: str = "0017"
down_revision: str | None = "0016"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "ledger_claims",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("collection_id", sa.String(length=36), nullable=False),
        sa.Column("claim_key", sa.String(length=64), nullable=False),
        sa.Column("subject", sa.Text(), nullable=False),
        sa.Column("predicate", sa.Text(), nullable=False),
        sa.Column("object", sa.Text(), nullable=False),
        sa.Column("subject_normalized", sa.Text(), nullable=False),
        sa.Column("predicate_normalized", sa.Text(), nullable=False),
        sa.Column("object_normalized", sa.Text(), nullable=False),
        sa.Column("polarity", sa.String(length=16), nullable=False),
        sa.Column("qualifiers", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("status_changed_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.Column("evidence_state_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.Column("updated_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('proposed','supported','contested','validated','rejected','stale')",
            name=op.f("ck_ledger_claims_valid_status"),
        ),
        sa.ForeignKeyConstraint(
            ["collection_id"],
            ["collections.id"],
            name=op.f("fk_ledger_claims_collection_id_collections"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ledger_claims")),
        sa.UniqueConstraint(
            "collection_id",
            "claim_key",
            name=op.f("uq_ledger_claims_collection_id_claim_key"),
        ),
    )
    op.create_index(
        "ix_ledger_claims_collection_id_status",
        "ledger_claims",
        ["collection_id", "status"],
        unique=False,
    )

    op.create_table(
        "ledger_claim_evidence",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("ledger_claim_id", sa.String(length=36), nullable=False),
        sa.Column("document_claim_id", sa.Integer(), nullable=False),
        sa.Column("claim_evidence_id", sa.Integer(), nullable=True),
        sa.Column("stance", sa.String(length=16), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=True),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "stance IN ('supporting','opposing','context')",
            name=op.f("ck_ledger_claim_evidence_valid_stance"),
        ),
        sa.ForeignKeyConstraint(
            ["claim_evidence_id"],
            ["claim_evidence.id"],
            name=op.f("fk_ledger_claim_evidence_claim_evidence_id_claim_evidence"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_claim_id"],
            ["document_claims.id"],
            name=op.f("fk_ledger_claim_evidence_document_claim_id_document_claims"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["ledger_claim_id"],
            ["ledger_claims.id"],
            name=op.f("fk_ledger_claim_evidence_ledger_claim_id_ledger_claims"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ledger_claim_evidence")),
    )
    op.create_index(
        "ix_ledger_claim_evidence_ledger_claim_id",
        "ledger_claim_evidence",
        ["ledger_claim_id"],
        unique=False,
    )
    op.create_index(
        "ix_ledger_claim_evidence_document_claim_id",
        "ledger_claim_evidence",
        ["document_claim_id"],
        unique=False,
    )

    op.create_table(
        "ledger_claim_links",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("ledger_claim_id", sa.String(length=36), nullable=False),
        sa.Column("target_kind", sa.String(length=20), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("saved_paper_id", sa.String(length=36), nullable=True),
        sa.Column("paper_id", sa.Integer(), nullable=True),
        sa.Column("run_id", sa.String(length=36), nullable=True),
        sa.Column("local_run_id", sa.String(length=36), nullable=True),
        sa.Column("hypothesis_id", sa.String(length=36), nullable=True),
        sa.Column("pattern_id", sa.String(length=64), nullable=True),
        sa.Column("metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "role IN ('supporting','opposing','context','reference')",
            name=op.f("ck_ledger_claim_links_valid_role"),
        ),
        sa.CheckConstraint(
            "target_kind IN ('saved_paper','paper','run','local_run','hypothesis','pattern')",
            name=op.f("ck_ledger_claim_links_valid_target_kind"),
        ),
        sa.CheckConstraint(
            "(CASE WHEN saved_paper_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN paper_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN run_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN local_run_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN hypothesis_id IS NOT NULL THEN 1 ELSE 0 END) = 1",
            name=op.f("ck_ledger_claim_links_exactly_one_target"),
        ),
        sa.ForeignKeyConstraint(
            ["hypothesis_id"],
            ["hypotheses.id"],
            name=op.f("fk_ledger_claim_links_hypothesis_id_hypotheses"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["ledger_claim_id"],
            ["ledger_claims.id"],
            name=op.f("fk_ledger_claim_links_ledger_claim_id_ledger_claims"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["local_run_id"],
            ["local_runs.id"],
            name=op.f("fk_ledger_claim_links_local_run_id_local_runs"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name=op.f("fk_ledger_claim_links_paper_id_papers"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["runs.id"],
            name=op.f("fk_ledger_claim_links_run_id_runs"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["saved_paper_id"],
            ["saved_papers.id"],
            name=op.f("fk_ledger_claim_links_saved_paper_id_saved_papers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ledger_claim_links")),
    )
    for column in ("saved_paper_id", "paper_id", "run_id", "local_run_id", "hypothesis_id"):
        op.create_index(
            f"ix_ledger_claim_links_{column}",
            "ledger_claim_links",
            [column],
            unique=False,
        )
    op.create_index(
        "ix_ledger_claim_links_ledger_claim_id",
        "ledger_claim_links",
        ["ledger_claim_id"],
        unique=False,
    )

    op.create_table(
        "ledger_claim_status_events",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("ledger_claim_id", sa.String(length=36), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("from_status", sa.String(length=20), nullable=True),
        sa.Column("to_status", sa.String(length=20), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("reviewer", sa.String(length=64), nullable=False),
        sa.Column("evidence_counts", sa.JSON(), nullable=False),
        sa.Column("evidence_state_hash", sa.String(length=64), nullable=False),
        sa.Column("previous_event_hash", sa.String(length=64), nullable=True),
        sa.Column("event_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["ledger_claim_id"],
            ["ledger_claims.id"],
            name=op.f("fk_ledger_claim_status_events_ledger_claim_id_ledger_claims"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ledger_claim_status_events")),
        sa.UniqueConstraint(
            "ledger_claim_id",
            "sequence",
            name=op.f("uq_ledger_claim_status_events_ledger_claim_id_sequence"),
        ),
    )
    op.create_index(
        "ix_ledger_claim_status_events_ledger_claim_id_sequence",
        "ledger_claim_status_events",
        ["ledger_claim_id", "sequence"],
        unique=False,
    )

    with op.batch_alter_table("notes", recreate="always") as batch_op:
        batch_op.add_column(sa.Column("ledger_claim_id", sa.String(length=36), nullable=True))
        batch_op.drop_constraint(op.f("ck_notes_exactly_one_target"), type_="check")
        batch_op.create_check_constraint(
            op.f("ck_notes_exactly_one_target_v2"),
            "(CASE WHEN collection_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN saved_paper_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN run_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN local_run_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN ledger_claim_id IS NOT NULL THEN 1 ELSE 0 END) = 1",
        )
        batch_op.create_foreign_key(
            op.f("fk_notes_ledger_claim_id_ledger_claims"),
            "ledger_claims",
            ["ledger_claim_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch_op.create_index("ix_notes_ledger_claim_id", ["ledger_claim_id"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("notes", recreate="always") as batch_op:
        batch_op.drop_index("ix_notes_ledger_claim_id")
        batch_op.drop_constraint(op.f("fk_notes_ledger_claim_id_ledger_claims"), type_="foreignkey")
        batch_op.drop_constraint(op.f("ck_notes_exactly_one_target_v2"), type_="check")
        batch_op.create_check_constraint(
            op.f("ck_notes_exactly_one_target"),
            "(CASE WHEN collection_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN saved_paper_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN run_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN local_run_id IS NOT NULL THEN 1 ELSE 0 END) = 1",
        )
        batch_op.drop_column("ledger_claim_id")

    op.drop_index(
        "ix_ledger_claim_status_events_ledger_claim_id_sequence",
        table_name="ledger_claim_status_events",
    )
    op.drop_table("ledger_claim_status_events")
    op.drop_index("ix_ledger_claim_links_ledger_claim_id", table_name="ledger_claim_links")
    for column in ("hypothesis_id", "local_run_id", "run_id", "paper_id", "saved_paper_id"):
        op.drop_index(f"ix_ledger_claim_links_{column}", table_name="ledger_claim_links")
    op.drop_table("ledger_claim_links")
    op.drop_index("ix_ledger_claim_evidence_document_claim_id", table_name="ledger_claim_evidence")
    op.drop_index("ix_ledger_claim_evidence_ledger_claim_id", table_name="ledger_claim_evidence")
    op.drop_table("ledger_claim_evidence")
    op.drop_index("ix_ledger_claims_collection_id_status", table_name="ledger_claims")
    op.drop_table("ledger_claims")
