"""Tests for Alembic migrations and SQLite runtime configuration."""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from synapse.db import models  # noqa: F401 - register metadata
from synapse.db.base import Base, EntityType
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import alembic_config, run_migrations
from synapse.db.models import Entity, EntityCooccurrence

EXPECTED_TABLES = {
    "agent_audit_events",
    "alembic_version",
    "library_import_entries",
    "library_import_jobs",
    "paper_bibliographic_metadata",
    "alert_baselines",
    "alert_comparisons",
    "alert_records",
    "bridge_paths",
    "citation_edges",
    "conflict_severity_assessments",
    "evidence_quality_assessments",
    "falsification_summaries",
    "collection_local_runs",
    "collection_papers",
    "collection_runs",
    "collection_tags",
    "collections",
    "claim_evidence",
    "claim_extraction_cache",
    "ledger_claim_evidence",
    "ledger_claim_links",
    "ledger_claim_status_events",
    "ledger_claims",
    "document_chunks",
    "document_claims",
    "document_concepts",
    "document_references",
    "document_sections",
    "discovery_paths",
    "entities",
    "entity_aliases",
    "entity_cooccurrence",
    "http_cache",
    "hypotheses",
    "ingestion_jobs",
    "llm_calls",
    "local_runs",
    "mentions",
    "notes",
    "ontology_aliases",
    "ontology_mappings",
    "ontology_terms",
    "paper_embeddings",
    "papers",
    "papers_fts",
    "run_bridges",
    "run_papers",
    "runs",
    "saved_paper_tags",
    "saved_papers",
    "similar_work_candidates",
    "study_metadata_evidence",
    "study_metadata_fields",
    "study_metadata_records",
    "tags",
    "text_embeddings",
}

EXPECTED_TRIGGERS = {"papers_fts_ai", "papers_fts_ad", "papers_fts_au"}


def test_run_migrations_creates_parent_directory(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "dir" / "synapse.db"

    run_migrations(f"sqlite:///{db_file}")

    assert db_file.exists()


def test_upgrade_creates_expected_schema(engine: Engine) -> None:
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert tables >= EXPECTED_TABLES
    assert "manifest" in {column["name"] for column in inspector.get_columns("runs")}
    assert "config_hash" in {column["name"] for column in inspector.get_columns("runs")}
    run_columns = {entry["name"]: entry for entry in inspector.get_columns("runs")}
    local_run_columns = {entry["name"]: entry for entry in inspector.get_columns("local_runs")}
    for column in (
        "audit_bundle_path",
        "audit_bundle_hash",
        "audit_bundle_schema_version",
    ):
        assert column in run_columns
        assert run_columns[column]["nullable"] is True
        assert column in local_run_columns
        assert local_run_columns[column]["nullable"] is True
    assert "text" in {column["name"] for column in inspector.get_columns("document_chunks")}

    with engine.connect() as conn:
        triggers = set(
            conn.execute(text("SELECT name FROM sqlite_master WHERE type = 'trigger'")).scalars()
        )
        version = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()

    assert triggers >= EXPECTED_TRIGGERS
    assert version == "0022"


def test_downgrade_and_reupgrade(db_url: str) -> None:
    run_migrations(db_url)
    command.downgrade(alembic_config(db_url), "base")

    engine = create_db_engine(db_url)
    try:
        tables = set(inspect(engine).get_table_names())
        assert "papers" not in tables
        assert "papers_fts" not in tables
    finally:
        engine.dispose()

    run_migrations(db_url)
    engine = create_db_engine(db_url)
    try:
        assert "papers" in inspect(engine).get_table_names()
    finally:
        engine.dispose()


def test_metadata_matches_migrations(engine: Engine) -> None:
    with engine.connect() as conn:
        context = MigrationContext.configure(conn)
        diffs = compare_metadata(context, Base.metadata)

    relevant = [
        diff
        for diff in diffs
        if not any(
            "papers_fts" in str(part) for part in (diff if isinstance(diff, tuple) else (diff,))
        )
    ]
    assert relevant == []


def test_sqlite_pragmas(engine: Engine) -> None:
    with engine.connect() as conn:
        foreign_keys = conn.execute(text("PRAGMA foreign_keys")).scalar_one()
        busy_timeout = conn.execute(text("PRAGMA busy_timeout")).scalar_one()

    assert foreign_keys == 1
    assert busy_timeout == 5000

    with engine.connect() as conn:
        journal_mode = conn.execute(text("PRAGMA journal_mode")).scalar_one()
    assert journal_mode == "wal"


def test_foreign_keys_are_enforced(engine: Engine) -> None:
    with pytest.raises(IntegrityError), session_scope(engine) as session:
        session.execute(
            text(
                "INSERT INTO mentions (paper_id, entity_id, mention_count, source, confidence) "
                "VALUES (999, 'MESH:D000001', 1, 'manual', 1.0)"
            )
        )
        session.flush()


def test_check_constraint_enforced(engine: Engine) -> None:
    with pytest.raises(IntegrityError), session_scope(engine) as session:
        session.add_all(
            [
                Entity(
                    entity_id="MESH:D1",
                    name="One",
                    entity_type=EntityType.GENE,
                    source_db="manual",
                ),
                Entity(
                    entity_id="MESH:D2",
                    name="Two",
                    entity_type=EntityType.GENE,
                    source_db="manual",
                ),
            ]
        )
        session.flush()
        session.add(
            EntityCooccurrence(
                scope_key="all",
                entity_a_id="MESH:D2",
                entity_b_id="MESH:D1",
                paper_count=1,
            )
        )
        session.flush()
