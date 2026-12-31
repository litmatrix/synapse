"""add library connector import jobs entries and bibliographic metadata

Revision ID: 0019
Revises: 0018
Create Date: 2027-01-02 12:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import synapse.db.base

revision: str = "0019"
down_revision: str | None = "0018"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "paper_bibliographic_metadata",
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("source_format", sa.String(length=16), nullable=False),
        sa.Column("source_key", sa.Text(), nullable=True),
        sa.Column("fields", sa.JSON(), nullable=False),
        sa.Column("raw_entry_sha256", sa.String(length=64), nullable=True),
        sa.Column("updated_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "source_format IN ('bibtex','ris','zotero','pdf_folder')",
            name=op.f("ck_paper_bibliographic_metadata_valid_source_format"),
        ),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name=op.f("fk_paper_bibliographic_metadata_paper_id_papers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("paper_id", name=op.f("pk_paper_bibliographic_metadata")),
    )
    op.create_index(
        "ix_paper_bibliographic_metadata_source_format",
        "paper_bibliographic_metadata",
        ["source_format"],
        unique=False,
    )

    op.create_table(
        "library_import_jobs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("source_format", sa.String(length=16), nullable=False),
        sa.Column("source_name", sa.Text(), nullable=False),
        sa.Column("source_sha256", sa.String(length=64), nullable=False),
        sa.Column("collection_id", sa.String(length=36), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("total_count", sa.Integer(), nullable=False),
        sa.Column("created_count", sa.Integer(), nullable=False),
        sa.Column("updated_count", sa.Integer(), nullable=False),
        sa.Column("deduplicated_count", sa.Integer(), nullable=False),
        sa.Column("conflict_count", sa.Integer(), nullable=False),
        sa.Column("skipped_count", sa.Integer(), nullable=False),
        sa.Column("failed_count", sa.Integer(), nullable=False),
        sa.Column("warning_count", sa.Integer(), nullable=False),
        sa.Column("warnings", sa.JSON(), nullable=False),
        sa.Column("provenance", sa.JSON(), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "source_format IN ('bibtex','ris','zotero','pdf_folder')",
            name=op.f("ck_library_import_jobs_valid_source_format"),
        ),
        sa.CheckConstraint(
            "status IN ('completed','completed_with_warnings','failed')",
            name=op.f("ck_library_import_jobs_valid_status"),
        ),
        sa.ForeignKeyConstraint(
            ["collection_id"],
            ["collections.id"],
            name=op.f("fk_library_import_jobs_collection_id_collections"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_library_import_jobs")),
    )
    op.create_index(
        "ix_library_import_jobs_source_format",
        "library_import_jobs",
        ["source_format"],
        unique=False,
    )
    op.create_index(
        "ix_library_import_jobs_collection_id",
        "library_import_jobs",
        ["collection_id"],
        unique=False,
    )
    op.create_index(
        "ix_library_import_jobs_created_at",
        "library_import_jobs",
        ["created_at"],
        unique=False,
    )

    op.create_table(
        "library_import_entries",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("job_id", sa.String(length=36), nullable=False),
        sa.Column("source_index", sa.Integer(), nullable=False),
        sa.Column("source_key", sa.Text(), nullable=True),
        sa.Column("raw_sha256", sa.String(length=64), nullable=False),
        sa.Column("raw_entry", sa.JSON(), nullable=False),
        sa.Column("parsed_fields", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=True),
        sa.Column("saved_paper_id", sa.String(length=36), nullable=True),
        sa.Column("matched_by", sa.String(length=16), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("warnings", sa.JSON(), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('created','updated','deduplicated','conflict','skipped','failed')",
            name=op.f("ck_library_import_entries_valid_status"),
        ),
        sa.ForeignKeyConstraint(
            ["job_id"],
            ["library_import_jobs.id"],
            name=op.f("fk_library_import_entries_job_id_library_import_jobs"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name=op.f("fk_library_import_entries_paper_id_papers"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["saved_paper_id"],
            ["saved_papers.id"],
            name=op.f("fk_library_import_entries_saved_paper_id_saved_papers"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_library_import_entries")),
    )
    op.create_index(
        "ix_library_import_entries_job_id",
        "library_import_entries",
        ["job_id"],
        unique=False,
    )
    op.create_index(
        "ix_library_import_entries_paper_id",
        "library_import_entries",
        ["paper_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_table("library_import_entries")
    op.drop_table("library_import_jobs")
    op.drop_table("paper_bibliographic_metadata")
