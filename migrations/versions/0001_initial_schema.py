"""initial schema

Revision ID: 0001
Revises:
Create Date: 2026-12-18 23:06:03.246109

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

import synapse.db.base

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "entities",
        sa.Column("entity_id", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column(
            "entity_type",
            sa.Enum(
                "GENE",
                "PROTEIN",
                "CHEMICAL",
                "DISEASE",
                "PATHWAY",
                "PHENOTYPE",
                "OTHER",
                name="entity_type",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=False,
        ),
        sa.Column("source_db", sa.String(length=32), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("entity_id", name=op.f("pk_entities")),
    )
    with op.batch_alter_table("entities", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_entities_name"), ["name"], unique=False)

    op.create_table(
        "http_cache",
        sa.Column("request_key", sa.String(length=64), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("method", sa.String(length=8), nullable=False),
        sa.Column("url", sa.Text(), nullable=False),
        sa.Column("params", sa.JSON(), nullable=True),
        sa.Column("status_code", sa.Integer(), nullable=True),
        sa.Column("content_type", sa.Text(), nullable=True),
        sa.Column("body", sa.LargeBinary(), nullable=False),
        sa.Column("fetched_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.Column("expires_at", synapse.db.base.UTCDateTime(timezone=True), nullable=True),
        sa.Column("etag", sa.Text(), nullable=True),
        sa.Column("last_modified", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("request_key", name=op.f("pk_http_cache")),
    )
    with op.batch_alter_table("http_cache", schema=None) as batch_op:
        batch_op.create_index(
            "ix_http_cache_source_fetched_at", ["source", "fetched_at"], unique=False
        )

    op.create_table(
        "papers",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column(
            "source",
            sa.Enum(
                "pubmed",
                "europepmc",
                "semanticscholar",
                "openalex",
                "manual",
                name="paper_source",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=False,
        ),
        sa.Column("source_id", sa.Text(), nullable=False),
        sa.Column("pmid", sa.String(length=32), nullable=True),
        sa.Column("doi", sa.Text(), nullable=True),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("abstract", sa.Text(), nullable=True),
        sa.Column("authors", sa.JSON(), nullable=True),
        sa.Column("mesh_terms", sa.JSON(), nullable=True),
        sa.Column("journal", sa.Text(), nullable=True),
        sa.Column("pub_year", sa.Integer(), nullable=True),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("fetched_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.Column("updated_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_papers")),
        sa.UniqueConstraint("source", "source_id", name=op.f("uq_papers_source_source_id")),
    )
    with op.batch_alter_table("papers", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_papers_doi"), ["doi"], unique=False)
        batch_op.create_index(batch_op.f("ix_papers_pmid"), ["pmid"], unique=False)
        batch_op.create_index(batch_op.f("ix_papers_pub_year"), ["pub_year"], unique=False)

    op.create_table(
        "entity_aliases",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("entity_id", sa.Text(), nullable=False),
        sa.Column("alias", sa.Text(), nullable=False),
        sa.Column("normalized_alias", sa.Text(), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.ForeignKeyConstraint(
            ["entity_id"],
            ["entities.entity_id"],
            name=op.f("fk_entity_aliases_entity_id_entities"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_entity_aliases")),
        sa.UniqueConstraint(
            "entity_id",
            "normalized_alias",
            name=op.f("uq_entity_aliases_entity_id_normalized_alias"),
        ),
    )
    with op.batch_alter_table("entity_aliases", schema=None) as batch_op:
        batch_op.create_index(
            batch_op.f("ix_entity_aliases_normalized_alias"), ["normalized_alias"], unique=False
        )

    op.create_table(
        "entity_cooccurrence",
        sa.Column("scope_key", sa.Text(), nullable=False),
        sa.Column("entity_a_id", sa.Text(), nullable=False),
        sa.Column("entity_b_id", sa.Text(), nullable=False),
        sa.Column("paper_count", sa.Integer(), nullable=False),
        sa.Column("updated_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "entity_a_id < entity_b_id", name=op.f("ck_entity_cooccurrence_entity_order")
        ),
        sa.ForeignKeyConstraint(
            ["entity_a_id"],
            ["entities.entity_id"],
            name=op.f("fk_entity_cooccurrence_entity_a_id_entities"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["entity_b_id"],
            ["entities.entity_id"],
            name=op.f("fk_entity_cooccurrence_entity_b_id_entities"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "scope_key", "entity_a_id", "entity_b_id", name=op.f("pk_entity_cooccurrence")
        ),
    )
    with op.batch_alter_table("entity_cooccurrence", schema=None) as batch_op:
        batch_op.create_index(
            "ix_entity_cooccurrence_scope_entity_b", ["scope_key", "entity_b_id"], unique=False
        )

    op.create_table(
        "mentions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("entity_id", sa.Text(), nullable=False),
        sa.Column("mention_count", sa.Integer(), nullable=False),
        sa.Column("sample_text", sa.Text(), nullable=True),
        sa.Column(
            "source",
            sa.Enum(
                "pubtator3",
                "ner",
                "manual",
                name="mention_source",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=False,
        ),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(
            ["entity_id"],
            ["entities.entity_id"],
            name=op.f("fk_mentions_entity_id_entities"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name=op.f("fk_mentions_paper_id_papers"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_mentions")),
        sa.UniqueConstraint("paper_id", "entity_id", name=op.f("uq_mentions_paper_id_entity_id")),
    )
    with op.batch_alter_table("mentions", schema=None) as batch_op:
        batch_op.create_index(
            "ix_mentions_entity_id_paper_id", ["entity_id", "paper_id"], unique=False
        )

    op.create_table(
        "runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("entity_a_text", sa.Text(), nullable=False),
        sa.Column("entity_c_text", sa.Text(), nullable=False),
        sa.Column("entity_a_id", sa.Text(), nullable=True),
        sa.Column("entity_c_id", sa.Text(), nullable=True),
        sa.Column("constraints", sa.JSON(), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "pending",
                "running",
                "completed",
                "failed",
                name="run_status",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=False,
        ),
        sa.Column("pipeline_version", sa.String(length=32), nullable=False),
        sa.Column("config_snapshot", sa.JSON(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.Column("started_at", synapse.db.base.UTCDateTime(timezone=True), nullable=True),
        sa.Column("finished_at", synapse.db.base.UTCDateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["entity_a_id"],
            ["entities.entity_id"],
            name=op.f("fk_runs_entity_a_id_entities"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["entity_c_id"],
            ["entities.entity_id"],
            name=op.f("fk_runs_entity_c_id_entities"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_runs")),
    )
    with op.batch_alter_table("runs", schema=None) as batch_op:
        batch_op.create_index(
            "ix_runs_entity_pair", ["entity_a_text", "entity_c_text"], unique=False
        )
        batch_op.create_index(batch_op.f("ix_runs_status"), ["status"], unique=False)

    op.create_table(
        "hypotheses",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("hypothesis_text", sa.Text(), nullable=False),
        sa.Column("causal_chain", sa.JSON(), nullable=False),
        sa.Column("experimental_protocol", sa.JSON(), nullable=True),
        sa.Column("confidence_score", sa.Float(), nullable=True),
        sa.Column("novelty_score", sa.Float(), nullable=True),
        sa.Column(
            "novelty_status",
            sa.Enum(
                "novel",
                "semi_novel",
                "known",
                name="novelty_status",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=True,
        ),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("prompt_template_version", sa.String(length=32), nullable=False),
        sa.Column("pipeline_version", sa.String(length=32), nullable=False),
        sa.Column("dossier", sa.JSON(), nullable=True),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"], ["runs.id"], name=op.f("fk_hypotheses_run_id_runs"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_hypotheses")),
    )
    with op.batch_alter_table("hypotheses", schema=None) as batch_op:
        batch_op.create_index("ix_hypotheses_run_id", ["run_id"], unique=False)

    op.create_table(
        "llm_calls",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=True),
        sa.Column("stage", sa.String(length=32), nullable=False),
        sa.Column("provider", sa.Text(), nullable=True),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("prompt_template_version", sa.String(length=32), nullable=True),
        sa.Column("prompt_hash", sa.String(length=64), nullable=False),
        sa.Column("messages", sa.JSON(), nullable=False),
        sa.Column("response_text", sa.Text(), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("cost_usd", sa.Float(), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", synapse.db.base.UTCDateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"], ["runs.id"], name=op.f("fk_llm_calls_run_id_runs"), ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_llm_calls")),
    )
    with op.batch_alter_table("llm_calls", schema=None) as batch_op:
        batch_op.create_index("ix_llm_calls_run_id", ["run_id"], unique=False)

    op.create_table(
        "run_bridges",
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("entity_id", sa.Text(), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("paper_count_a", sa.Integer(), nullable=False),
        sa.Column("paper_count_c", sa.Integer(), nullable=False),
        sa.Column("novelty_flag", sa.Boolean(), nullable=False),
        sa.Column("details", sa.JSON(), nullable=True),
        sa.ForeignKeyConstraint(
            ["entity_id"],
            ["entities.entity_id"],
            name=op.f("fk_run_bridges_entity_id_entities"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"], ["runs.id"], name=op.f("fk_run_bridges_run_id_runs"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("run_id", "entity_id", name=op.f("pk_run_bridges")),
        sa.UniqueConstraint("run_id", "rank", name=op.f("uq_run_bridges_run_id_rank")),
    )
    op.create_table(
        "run_papers",
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column(
            "side",
            sa.Enum(
                "A",
                "C",
                "EXCLUDED",
                name="run_paper_side",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name=op.f("fk_run_papers_paper_id_papers"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["run_id"], ["runs.id"], name=op.f("fk_run_papers_run_id_runs"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("run_id", "paper_id", name=op.f("pk_run_papers")),
    )
    with op.batch_alter_table("run_papers", schema=None) as batch_op:
        batch_op.create_index("ix_run_papers_paper_id", ["paper_id"], unique=False)

    op.execute(
        """
        CREATE VIRTUAL TABLE papers_fts USING fts5(
            title,
            abstract,
            content='papers',
            content_rowid='id',
            tokenize='porter unicode61'
        )
        """
    )
    op.execute(
        """
        CREATE TRIGGER papers_fts_ai AFTER INSERT ON papers BEGIN
            INSERT INTO papers_fts(rowid, title, abstract)
            VALUES (new.id, new.title, new.abstract);
        END
        """
    )
    op.execute(
        """
        CREATE TRIGGER papers_fts_ad AFTER DELETE ON papers BEGIN
            INSERT INTO papers_fts(papers_fts, rowid, title, abstract)
            VALUES ('delete', old.id, old.title, old.abstract);
        END
        """
    )
    op.execute(
        """
        CREATE TRIGGER papers_fts_au AFTER UPDATE ON papers BEGIN
            INSERT INTO papers_fts(papers_fts, rowid, title, abstract)
            VALUES ('delete', old.id, old.title, old.abstract);
            INSERT INTO papers_fts(rowid, title, abstract)
            VALUES (new.id, new.title, new.abstract);
        END
        """
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS papers_fts_au")
    op.execute("DROP TRIGGER IF EXISTS papers_fts_ad")
    op.execute("DROP TRIGGER IF EXISTS papers_fts_ai")
    op.execute("DROP TABLE IF EXISTS papers_fts")

    with op.batch_alter_table("run_papers", schema=None) as batch_op:
        batch_op.drop_index("ix_run_papers_paper_id")

    op.drop_table("run_papers")
    op.drop_table("run_bridges")
    with op.batch_alter_table("llm_calls", schema=None) as batch_op:
        batch_op.drop_index("ix_llm_calls_run_id")

    op.drop_table("llm_calls")
    with op.batch_alter_table("hypotheses", schema=None) as batch_op:
        batch_op.drop_index("ix_hypotheses_run_id")

    op.drop_table("hypotheses")
    with op.batch_alter_table("runs", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_runs_status"))
        batch_op.drop_index("ix_runs_entity_pair")

    op.drop_table("runs")
    with op.batch_alter_table("mentions", schema=None) as batch_op:
        batch_op.drop_index("ix_mentions_entity_id_paper_id")

    op.drop_table("mentions")
    with op.batch_alter_table("entity_cooccurrence", schema=None) as batch_op:
        batch_op.drop_index("ix_entity_cooccurrence_scope_entity_b")

    op.drop_table("entity_cooccurrence")
    with op.batch_alter_table("entity_aliases", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_entity_aliases_normalized_alias"))

    op.drop_table("entity_aliases")
    with op.batch_alter_table("papers", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_papers_pub_year"))
        batch_op.drop_index(batch_op.f("ix_papers_pmid"))
        batch_op.drop_index(batch_op.f("ix_papers_doi"))

    op.drop_table("papers")
    with op.batch_alter_table("http_cache", schema=None) as batch_op:
        batch_op.drop_index("ix_http_cache_source_fetched_at")

    op.drop_table("http_cache")
    with op.batch_alter_table("entities", schema=None) as batch_op:
        batch_op.drop_index(batch_op.f("ix_entities_name"))

    op.drop_table("entities")
