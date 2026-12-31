"""add evidence calibration conflict severity and falsification tables

Revision ID: 0021
Revises: 0020
Create Date: 2027-01-04 12:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import synapse.db.base

revision: str = "0021"
down_revision: str | None = "0020"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "evidence_quality_assessments",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("profile_name", sa.String(length=64), nullable=False),
        sa.Column("profile_version", sa.String(length=32), nullable=False),
        sa.Column("scoring_profile_hash", sa.String(length=64), nullable=False),
        sa.Column("inputs_hash", sa.String(length=64), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("reliability_level", sa.String(length=16), nullable=False),
        sa.Column("components", sa.JSON(), nullable=False),
        sa.Column("inputs", sa.JSON(), nullable=False),
        sa.Column("missing_inputs", sa.JSON(), nullable=False),
        sa.Column("warnings", sa.JSON(), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "reliability_level IN ('high','moderate','low','unknown')",
            name=op.f("ck_evidence_quality_assessments_valid_reliability_level"),
        ),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name=op.f("fk_evidence_quality_assessments_paper_id_papers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_evidence_quality_assessments")),
        sa.UniqueConstraint(
            "paper_id",
            "scoring_profile_hash",
            "inputs_hash",
            name=op.f("uq_evidence_quality_assessments_paper_id_scoring_profile_hash_inputs_hash"),
        ),
    )
    op.create_index(
        "ix_evidence_quality_assessments_paper_id",
        "evidence_quality_assessments",
        ["paper_id"],
        unique=False,
    )

    op.create_table(
        "conflict_severity_assessments",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("target_kind", sa.String(length=20), nullable=False),
        sa.Column("target_id", sa.String(length=128), nullable=False),
        sa.Column("subject_key", sa.Text(), nullable=True),
        sa.Column("scope_key", sa.String(length=160), nullable=True),
        sa.Column("profile_name", sa.String(length=64), nullable=False),
        sa.Column("profile_version", sa.String(length=32), nullable=False),
        sa.Column("scoring_profile_hash", sa.String(length=64), nullable=False),
        sa.Column("inputs_hash", sa.String(length=64), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("severity_score", sa.Float(), nullable=False),
        sa.Column("support_score", sa.Float(), nullable=False),
        sa.Column("oppose_score", sa.Float(), nullable=False),
        sa.Column("components", sa.JSON(), nullable=False),
        sa.Column("disagreement_summary", sa.JSON(), nullable=False),
        sa.Column("inputs", sa.JSON(), nullable=False),
        sa.Column("missing_inputs", sa.JSON(), nullable=False),
        sa.Column("warnings", sa.JSON(), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "target_kind IN ('pattern','pair','hypothesis')",
            name=op.f("ck_conflict_severity_assessments_valid_target_kind"),
        ),
        sa.CheckConstraint(
            "severity IN ('none','low','moderate','high','critical')",
            name=op.f("ck_conflict_severity_assessments_valid_severity"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_conflict_severity_assessments")),
        sa.UniqueConstraint(
            "target_kind",
            "target_id",
            "scoring_profile_hash",
            "inputs_hash",
            name=op.f(
                "uq_conflict_severity_assessments_target_kind_target_id_scoring_profile_hash_inputs_hash"
            ),
        ),
    )
    op.create_index(
        "ix_conflict_severity_assessments_target",
        "conflict_severity_assessments",
        ["target_kind", "target_id"],
        unique=False,
    )

    op.create_table(
        "falsification_summaries",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("subject_kind", sa.String(length=20), nullable=False),
        sa.Column("subject_id", sa.String(length=128), nullable=False),
        sa.Column("scope_key", sa.String(length=160), nullable=True),
        sa.Column("scoring_profile_hash", sa.String(length=64), nullable=False),
        sa.Column("inputs_hash", sa.String(length=64), nullable=False),
        sa.Column("conclusion", sa.Text(), nullable=False),
        sa.Column("signals", sa.JSON(), nullable=False),
        sa.Column("anchors", sa.JSON(), nullable=False),
        sa.Column("inputs", sa.JSON(), nullable=False),
        sa.Column("warnings", sa.JSON(), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "subject_kind IN ('hypothesis','pattern','conflict','paper')",
            name=op.f("ck_falsification_summaries_valid_subject_kind"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_falsification_summaries")),
        sa.UniqueConstraint(
            "subject_kind",
            "subject_id",
            "scoring_profile_hash",
            "inputs_hash",
            name=op.f(
                "uq_falsification_summaries_subject_kind_subject_id_scoring_profile_hash_inputs_hash"
            ),
        ),
    )
    op.create_index(
        "ix_falsification_summaries_subject",
        "falsification_summaries",
        ["subject_kind", "subject_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_table("falsification_summaries")
    op.drop_table("conflict_severity_assessments")
    op.drop_table("evidence_quality_assessments")
