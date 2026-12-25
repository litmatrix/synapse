"""add claim evidence spans and claim metadata

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-25 18:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("document_claims") as batch_op:
        batch_op.add_column(
            sa.Column(
                "claim_key", sa.String(length=64), nullable=False, server_default=sa.text("''")
            )
        )
        batch_op.add_column(
            sa.Column(
                "polarity",
                sa.String(length=16),
                nullable=False,
                server_default=sa.text("'positive'"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "qualifiers",
                sa.JSON(),
                nullable=False,
                server_default=sa.text("'[]'"),
            )
        )
        batch_op.add_column(sa.Column("subject_canonical", sa.Text(), nullable=True))
        batch_op.add_column(sa.Column("object_canonical", sa.Text(), nullable=True))
        batch_op.create_index("ix_document_claims_claim_key", ["claim_key"], unique=False)

    op.create_table(
        "claim_evidence",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("claim_id", sa.Integer(), nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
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
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["claim_id"],
            ["document_claims.id"],
            name=op.f("fk_claim_evidence_claim_id_document_claims"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["papers.id"],
            name=op.f("fk_claim_evidence_document_id_papers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_claim_evidence")),
    )
    op.create_index("ix_claim_evidence_claim_id", "claim_evidence", ["claim_id"], unique=False)
    op.create_index(
        "ix_claim_evidence_document_id", "claim_evidence", ["document_id"], unique=False
    )


def downgrade() -> None:
    op.drop_index("ix_claim_evidence_document_id", table_name="claim_evidence")
    op.drop_index("ix_claim_evidence_claim_id", table_name="claim_evidence")
    op.drop_table("claim_evidence")

    with op.batch_alter_table("document_claims") as batch_op:
        batch_op.drop_index("ix_document_claims_claim_key")
        batch_op.drop_column("object_canonical")
        batch_op.drop_column("subject_canonical")
        batch_op.drop_column("qualifiers")
        batch_op.drop_column("polarity")
        batch_op.drop_column("claim_key")
