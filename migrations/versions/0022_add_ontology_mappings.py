"""add ontology catalog aliases and mapping provenance tables

Revision ID: 0022
Revises: 0021
Create Date: 2027-01-05 12:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import synapse.db.base

revision: str = "0022"
down_revision: str | None = "0021"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "ontology_terms",
        sa.Column("canonical_id", sa.Text(), nullable=False),
        sa.Column("ontology", sa.String(length=32), nullable=False),
        sa.Column("preferred_label", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("replaced_by_canonical_id", sa.Text(), nullable=True),
        sa.Column("definition", sa.Text(), nullable=True),
        sa.Column("term_metadata", sa.JSON(), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("source_version", sa.String(length=64), nullable=False),
        sa.Column("profile_name", sa.String(length=64), nullable=False),
        sa.Column("profile_version", sa.String(length=32), nullable=False),
        sa.Column("mapping_profile_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.Column("updated_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('active','deprecated','archived','removed')",
            name=op.f("ck_ontology_terms_valid_status"),
        ),
        sa.PrimaryKeyConstraint("canonical_id", name=op.f("pk_ontology_terms")),
    )
    op.create_index(
        "ix_ontology_terms_ontology_status",
        "ontology_terms",
        ["ontology", "status"],
        unique=False,
    )

    op.create_table(
        "ontology_aliases",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("canonical_id", sa.Text(), nullable=False),
        sa.Column("alias", sa.Text(), nullable=False),
        sa.Column("normalized_alias", sa.Text(), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("language", sa.String(length=16), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("profile_name", sa.String(length=64), nullable=False),
        sa.Column("mapping_profile_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('active','deprecated','archived')",
            name=op.f("ck_ontology_aliases_valid_status"),
        ),
        sa.ForeignKeyConstraint(
            ["canonical_id"],
            ["ontology_terms.canonical_id"],
            name=op.f("fk_ontology_aliases_canonical_id_ontology_terms"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ontology_aliases")),
        sa.UniqueConstraint(
            "canonical_id",
            "normalized_alias",
            "source",
            "profile_name",
            name=op.f("uq_ontology_aliases_canonical_id_normalized_alias_source_profile_name"),
        ),
    )
    op.create_index(
        "ix_ontology_aliases_profile_normalized",
        "ontology_aliases",
        ["profile_name", "mapping_profile_hash", "normalized_alias", "status"],
        unique=False,
    )

    op.create_table(
        "ontology_mappings",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=True),
        sa.Column("scope_kind", sa.String(length=20), nullable=False),
        sa.Column("scope_id", sa.Text(), nullable=True),
        sa.Column("target_kind", sa.String(length=20), nullable=False),
        sa.Column("target_ref", sa.Text(), nullable=False),
        sa.Column("surface_form", sa.Text(), nullable=False),
        sa.Column("normalized_surface", sa.Text(), nullable=False),
        sa.Column("canonical_id", sa.Text(), nullable=True),
        sa.Column("ontology", sa.String(length=32), nullable=True),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("candidates", sa.JSON(), nullable=False),
        sa.Column("provenance", sa.JSON(), nullable=False),
        sa.Column("mapping_profile_hash", sa.String(length=64), nullable=False),
        sa.Column("inputs_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('mapped_exact','mapped_synonym','mapped_normalized',"
            "'manual_override','ambiguous','unmapped','deprecated','archived',"
            "'removed','conflict')",
            name=op.f("ck_ontology_mappings_valid_status"),
        ),
        sa.CheckConstraint(
            "scope_kind IN ('profile','paper','run','local_run','collection')",
            name=op.f("ck_ontology_mappings_valid_scope_kind"),
        ),
        sa.CheckConstraint(
            "target_kind IN ('entity','concept','claim_subject','claim_object','pattern_concept')",
            name=op.f("ck_ontology_mappings_valid_target_kind"),
        ),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name=op.f("fk_ontology_mappings_paper_id_papers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ontology_mappings")),
        sa.UniqueConstraint(
            "scope_kind",
            "scope_id",
            "target_kind",
            "target_ref",
            "normalized_surface",
            "mapping_profile_hash",
            "inputs_hash",
            name=op.f("uq_ontology_mappings_target"),
        ),
    )
    op.create_index(
        "ix_ontology_mappings_scope",
        "ontology_mappings",
        ["scope_kind", "scope_id"],
        unique=False,
    )
    op.create_index(
        "ix_ontology_mappings_paper_id",
        "ontology_mappings",
        ["paper_id"],
        unique=False,
    )
    op.create_index(
        "ix_ontology_mappings_normalized_surface",
        "ontology_mappings",
        ["normalized_surface"],
        unique=False,
    )
    op.create_index(
        "ix_ontology_mappings_canonical_id",
        "ontology_mappings",
        ["canonical_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_table("ontology_mappings")
    op.drop_table("ontology_aliases")
    op.drop_table("ontology_terms")
