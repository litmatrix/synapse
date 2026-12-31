"""add study metadata extraction records fields and evidence

Revision ID: 0020
Revises: 0019
Create Date: 2027-01-03 12:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import synapse.db.base

revision: str = "0020"
down_revision: str | None = "0019"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "study_metadata_records",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("source_kind", sa.String(length=32), nullable=False),
        sa.Column("domain_profile", sa.String(length=64), nullable=False),
        sa.Column("domain_profile_version", sa.String(length=32), nullable=False),
        sa.Column("schema_version", sa.String(length=32), nullable=False),
        sa.Column("prompt_template_version", sa.String(length=32), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("cache_key", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("field_count", sa.Integer(), nullable=False),
        sa.Column("grounded_field_count", sa.Integer(), nullable=False),
        sa.Column("rejected_count", sa.Integer(), nullable=False),
        sa.Column("conflict_count", sa.Integer(), nullable=False),
        sa.Column("unknown_count", sa.Integer(), nullable=False),
        sa.Column("warnings", sa.JSON(), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.Column("updated_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "source_kind IN ('llm','pattern_fallback','metadata_fallback')",
            name=op.f("ck_study_metadata_records_valid_source_kind"),
        ),
        sa.CheckConstraint(
            "status IN ('extracted','cached','partial','unknown','failed')",
            name=op.f("ck_study_metadata_records_valid_status"),
        ),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name=op.f("fk_study_metadata_records_paper_id_papers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_study_metadata_records")),
        sa.UniqueConstraint(
            "paper_id",
            "domain_profile",
            "schema_version",
            "cache_key",
            name=op.f(
                "uq_study_metadata_records_paper_id_domain_profile_schema_version_cache_key"
            ),
        ),
    )
    op.create_index(
        "ix_study_metadata_records_paper_id",
        "study_metadata_records",
        ["paper_id"],
        unique=False,
    )

    op.create_table(
        "study_metadata_fields",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("record_id", sa.String(length=36), nullable=False),
        sa.Column("field_name", sa.String(length=32), nullable=False),
        sa.Column("state", sa.String(length=16), nullable=False),
        sa.Column("value_text", sa.Text(), nullable=True),
        sa.Column("value_json", sa.JSON(), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("source_kind", sa.String(length=32), nullable=False),
        sa.Column("conflict_candidates", sa.JSON(), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "field_name IN ('study_type','model_population','intervention_exposure',"
            "'sample_size','endpoints','limitations','publication_type')",
            name=op.f("ck_study_metadata_fields_valid_field_name"),
        ),
        sa.CheckConstraint(
            "state IN ('reported','unknown','not_reported','conflict')",
            name=op.f("ck_study_metadata_fields_valid_state"),
        ),
        sa.ForeignKeyConstraint(
            ["record_id"],
            ["study_metadata_records.id"],
            name=op.f("fk_study_metadata_fields_record_id_study_metadata_records"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_study_metadata_fields")),
        sa.UniqueConstraint(
            "record_id",
            "field_name",
            name=op.f("uq_study_metadata_fields_record_id_field_name"),
        ),
    )
    op.create_index(
        "ix_study_metadata_fields_record_id",
        "study_metadata_fields",
        ["record_id"],
        unique=False,
    )

    op.create_table(
        "study_metadata_evidence",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("field_id", sa.String(length=36), nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=True),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("section_index", sa.Integer(), nullable=True),
        sa.Column("page", sa.Integer(), nullable=True),
        sa.Column("quote", sa.Text(), nullable=False),
        sa.Column("quote_hash", sa.String(length=64), nullable=False),
        sa.Column("start_char", sa.Integer(), nullable=True),
        sa.Column("end_char", sa.Integer(), nullable=True),
        sa.Column("document_start_offset", sa.Integer(), nullable=True),
        sa.Column("document_end_offset", sa.Integer(), nullable=True),
        sa.Column("verification_method", sa.String(length=32), nullable=False),
        sa.Column("verified", sa.Boolean(), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "role IN ('primary','supporting','conflict')",
            name=op.f("ck_study_metadata_evidence_valid_role"),
        ),
        sa.ForeignKeyConstraint(
            ["field_id"],
            ["study_metadata_fields.id"],
            name=op.f("fk_study_metadata_evidence_field_id_study_metadata_fields"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_study_metadata_evidence")),
    )
    op.create_index(
        "ix_study_metadata_evidence_field_id",
        "study_metadata_evidence",
        ["field_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_table("study_metadata_evidence")
    op.drop_table("study_metadata_fields")
    op.drop_table("study_metadata_records")
