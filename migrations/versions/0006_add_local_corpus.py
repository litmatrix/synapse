"""add local corpus ingestion and discovery tables

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-24 09:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "ingestion_jobs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("filename", sa.Text(), nullable=False),
        sa.Column("media_type", sa.String(length=32), nullable=False),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column("byte_size", sa.Integer(), nullable=False),
        sa.Column("file_path", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=True),
        sa.Column("ocr_used", sa.Boolean(), nullable=False),
        sa.Column("pages_processed", sa.Integer(), nullable=False),
        sa.Column("total_pages", sa.Integer(), nullable=True),
        sa.Column("warnings", sa.JSON(), nullable=False),
        sa.Column("parsed_metadata", sa.JSON(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["papers.id"],
            name=op.f("fk_ingestion_jobs_document_id_papers"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ingestion_jobs")),
    )
    op.create_index(
        "ix_ingestion_jobs_content_sha256",
        "ingestion_jobs",
        ["content_sha256"],
        unique=False,
    )
    op.create_index("ix_ingestion_jobs_status", "ingestion_jobs", ["status"], unique=False)
    op.create_index(
        "ix_ingestion_jobs_document_id",
        "ingestion_jobs",
        ["document_id"],
        unique=False,
    )

    op.create_table(
        "document_references",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("reference_index", sa.Integer(), nullable=False),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("authors", sa.Text(), nullable=True),
        sa.Column("year", sa.Integer(), nullable=True),
        sa.Column("doi", sa.Text(), nullable=True),
        sa.Column("pmid", sa.String(length=32), nullable=True),
        sa.Column("resolved_document_id", sa.Integer(), nullable=True),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["papers.id"],
            name=op.f("fk_document_references_document_id_papers"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["resolved_document_id"],
            ["papers.id"],
            name=op.f("fk_document_references_resolved_document_id_papers"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_document_references")),
        sa.UniqueConstraint(
            "document_id",
            "reference_index",
            name=op.f("uq_document_references_document_id_reference_index"),
        ),
    )
    op.create_index(
        "ix_document_references_document_id",
        "document_references",
        ["document_id"],
        unique=False,
    )

    op.create_table(
        "document_concepts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("normalized_name", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("concept_type", sa.String(length=64), nullable=False),
        sa.Column("mention_count", sa.Integer(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("evidence_quotes", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["papers.id"],
            name=op.f("fk_document_concepts_document_id_papers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_document_concepts")),
        sa.UniqueConstraint(
            "document_id",
            "normalized_name",
            "concept_type",
            name=op.f("uq_document_concepts_document_id_normalized_name_concept_type"),
        ),
    )
    op.create_index(
        "ix_document_concepts_document_id",
        "document_concepts",
        ["document_id"],
        unique=False,
    )
    op.create_index(
        "ix_document_concepts_normalized_name",
        "document_concepts",
        ["normalized_name"],
        unique=False,
    )

    op.create_table(
        "document_claims",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("subject", sa.Text(), nullable=False),
        sa.Column("predicate", sa.String(length=64), nullable=False),
        sa.Column("object", sa.Text(), nullable=False),
        sa.Column("subject_normalized", sa.Text(), nullable=False),
        sa.Column("object_normalized", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("evidence_quote", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["papers.id"],
            name=op.f("fk_document_claims_document_id_papers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_document_claims")),
    )
    op.create_index(
        "ix_document_claims_document_id", "document_claims", ["document_id"], unique=False
    )
    op.create_index(
        "ix_document_claims_subject_normalized",
        "document_claims",
        ["subject_normalized"],
        unique=False,
    )
    op.create_index(
        "ix_document_claims_object_normalized",
        "document_claims",
        ["object_normalized"],
        unique=False,
    )

    op.create_table(
        "local_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("query", sa.Text(), nullable=False),
        sa.Column("domain_profile", sa.String(length=64), nullable=False),
        sa.Column("document_ids", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("report", sa.JSON(), nullable=True),
        sa.Column("report_json_path", sa.Text(), nullable=True),
        sa.Column("report_markdown_path", sa.Text(), nullable=True),
        sa.Column("warnings", sa.JSON(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_local_runs")),
    )
    op.create_index("ix_local_runs_status", "local_runs", ["status"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_local_runs_status", table_name="local_runs")
    op.drop_table("local_runs")
    op.drop_index("ix_document_claims_object_normalized", table_name="document_claims")
    op.drop_index("ix_document_claims_subject_normalized", table_name="document_claims")
    op.drop_index("ix_document_claims_document_id", table_name="document_claims")
    op.drop_table("document_claims")
    op.drop_index("ix_document_concepts_normalized_name", table_name="document_concepts")
    op.drop_index("ix_document_concepts_document_id", table_name="document_concepts")
    op.drop_table("document_concepts")
    op.drop_index("ix_document_references_document_id", table_name="document_references")
    op.drop_table("document_references")
    op.drop_index("ix_ingestion_jobs_document_id", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_status", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_content_sha256", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")
