"""add library collections saved papers tags notes and run links

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-27 12:00:00.000000

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import synapse.db.base

revision: str = "0013"
down_revision: str | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "collections",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column(
            "kind",
            sa.Enum(
                "project",
                "collection",
                "reading_list",
                name="collection_kind",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=False,
        ),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), server_default=sa.text("''"), nullable=False),
        sa.Column("archived_at", synapse.db.base.UTCDateTime(timezone=True), nullable=True),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.Column("updated_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_collections")),
    )
    op.create_index(
        "ix_collections_kind_archived_at",
        "collections",
        ["kind", "archived_at"],
        unique=False,
    )

    op.create_table(
        "saved_papers",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("saved_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name=op.f("fk_saved_papers_paper_id_papers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_saved_papers")),
        sa.UniqueConstraint("paper_id", name=op.f("uq_saved_papers_paper_id")),
    )
    op.create_index("ix_saved_papers_saved_at", "saved_papers", ["saved_at"], unique=False)

    op.create_table(
        "collection_papers",
        sa.Column("collection_id", sa.String(length=36), nullable=False),
        sa.Column("saved_paper_id", sa.String(length=36), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("added_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["collection_id"],
            ["collections.id"],
            name=op.f("fk_collection_papers_collection_id_collections"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["saved_paper_id"],
            ["saved_papers.id"],
            name=op.f("fk_collection_papers_saved_paper_id_saved_papers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "collection_id", "saved_paper_id", name=op.f("pk_collection_papers")
        ),
    )
    op.create_index(
        "ix_collection_papers_saved_paper_id",
        "collection_papers",
        ["saved_paper_id"],
        unique=False,
    )
    op.create_index(
        "ix_collection_papers_collection_id_position",
        "collection_papers",
        ["collection_id", "position"],
        unique=False,
    )

    op.create_table(
        "tags",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("normalized_name", sa.Text(), nullable=False),
        sa.Column("color", sa.String(length=16), nullable=True),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_tags")),
        sa.UniqueConstraint("normalized_name", name=op.f("uq_tags_normalized_name")),
    )

    op.create_table(
        "saved_paper_tags",
        sa.Column("saved_paper_id", sa.String(length=36), nullable=False),
        sa.Column("tag_id", sa.String(length=36), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["saved_paper_id"],
            ["saved_papers.id"],
            name=op.f("fk_saved_paper_tags_saved_paper_id_saved_papers"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tag_id"],
            ["tags.id"],
            name=op.f("fk_saved_paper_tags_tag_id_tags"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("saved_paper_id", "tag_id", name=op.f("pk_saved_paper_tags")),
    )
    op.create_index("ix_saved_paper_tags_tag_id", "saved_paper_tags", ["tag_id"], unique=False)

    op.create_table(
        "collection_tags",
        sa.Column("collection_id", sa.String(length=36), nullable=False),
        sa.Column("tag_id", sa.String(length=36), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["collection_id"],
            ["collections.id"],
            name=op.f("fk_collection_tags_collection_id_collections"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tag_id"],
            ["tags.id"],
            name=op.f("fk_collection_tags_tag_id_tags"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("collection_id", "tag_id", name=op.f("pk_collection_tags")),
    )
    op.create_index("ix_collection_tags_tag_id", "collection_tags", ["tag_id"], unique=False)

    op.create_table(
        "notes",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("body", sa.Text(), nullable=False),
        sa.Column("collection_id", sa.String(length=36), nullable=True),
        sa.Column("saved_paper_id", sa.String(length=36), nullable=True),
        sa.Column("run_id", sa.String(length=36), nullable=True),
        sa.Column("local_run_id", sa.String(length=36), nullable=True),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.Column("updated_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "(CASE WHEN collection_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN saved_paper_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN run_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN local_run_id IS NOT NULL THEN 1 ELSE 0 END) = 1",
            name=op.f("ck_notes_exactly_one_target"),
        ),
        sa.ForeignKeyConstraint(
            ["collection_id"],
            ["collections.id"],
            name=op.f("fk_notes_collection_id_collections"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["saved_paper_id"],
            ["saved_papers.id"],
            name=op.f("fk_notes_saved_paper_id_saved_papers"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["runs.id"],
            name=op.f("fk_notes_run_id_runs"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["local_run_id"],
            ["local_runs.id"],
            name=op.f("fk_notes_local_run_id_local_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_notes")),
    )
    op.create_index("ix_notes_collection_id", "notes", ["collection_id"], unique=False)
    op.create_index("ix_notes_saved_paper_id", "notes", ["saved_paper_id"], unique=False)
    op.create_index("ix_notes_run_id", "notes", ["run_id"], unique=False)
    op.create_index("ix_notes_local_run_id", "notes", ["local_run_id"], unique=False)

    op.create_table(
        "collection_runs",
        sa.Column("collection_id", sa.String(length=36), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("linked_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["collection_id"],
            ["collections.id"],
            name=op.f("fk_collection_runs_collection_id_collections"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["runs.id"],
            name=op.f("fk_collection_runs_run_id_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("collection_id", "run_id", name=op.f("pk_collection_runs")),
    )
    op.create_index("ix_collection_runs_run_id", "collection_runs", ["run_id"], unique=False)

    op.create_table(
        "collection_local_runs",
        sa.Column("collection_id", sa.String(length=36), nullable=False),
        sa.Column("local_run_id", sa.String(length=36), nullable=False),
        sa.Column("linked_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["collection_id"],
            ["collections.id"],
            name=op.f("fk_collection_local_runs_collection_id_collections"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["local_run_id"],
            ["local_runs.id"],
            name=op.f("fk_collection_local_runs_local_run_id_local_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "collection_id", "local_run_id", name=op.f("pk_collection_local_runs")
        ),
    )
    op.create_index(
        "ix_collection_local_runs_local_run_id",
        "collection_local_runs",
        ["local_run_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_collection_local_runs_local_run_id", table_name="collection_local_runs")
    op.drop_table("collection_local_runs")
    op.drop_index("ix_collection_runs_run_id", table_name="collection_runs")
    op.drop_table("collection_runs")
    op.drop_index("ix_notes_local_run_id", table_name="notes")
    op.drop_index("ix_notes_run_id", table_name="notes")
    op.drop_index("ix_notes_saved_paper_id", table_name="notes")
    op.drop_index("ix_notes_collection_id", table_name="notes")
    op.drop_table("notes")
    op.drop_index("ix_collection_tags_tag_id", table_name="collection_tags")
    op.drop_table("collection_tags")
    op.drop_index("ix_saved_paper_tags_tag_id", table_name="saved_paper_tags")
    op.drop_table("saved_paper_tags")
    op.drop_table("tags")
    op.drop_index("ix_collection_papers_collection_id_position", table_name="collection_papers")
    op.drop_index("ix_collection_papers_saved_paper_id", table_name="collection_papers")
    op.drop_table("collection_papers")
    op.drop_index("ix_saved_papers_saved_at", table_name="saved_papers")
    op.drop_table("saved_papers")
    op.drop_index("ix_collections_kind_archived_at", table_name="collections")
    op.drop_table("collections")
