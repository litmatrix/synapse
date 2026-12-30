"""CLI coverage for opt-in collection/project scoped runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from synapse.cli import app
from synapse.config import get_settings
from synapse.db.base import CollectionKind, PaperSource
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.repositories import PaperRepository, RunRepository
from synapse.pipeline import runner as runner_module
from synapse.services import CollectionCreate, LibraryService

runner = CliRunner()


def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    db_url = f"sqlite:///{tmp_path / 'scope-cli.db'}"
    monkeypatch.setenv("SYNAPSE_DB__URL", db_url)
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    get_settings.cache_clear()
    return db_url


def _seed(db_url: str) -> tuple[str, int, int]:
    run_migrations(db_url)
    engine = create_db_engine(db_url)
    try:
        library = LibraryService(engine=engine)
        collection = library.create_collection(
            CollectionCreate(name="Scoped CLI Project", kind=CollectionKind.PROJECT)
        )
        with session_scope(engine) as session:
            papers = PaperRepository(session)
            p101 = papers.upsert(
                source=PaperSource.PUBMED,
                source_id="101",
                pmid="101",
                title="Paper 101",
            )
            p201 = papers.upsert(
                source=PaperSource.PUBMED,
                source_id="201",
                pmid="201",
                title="Paper 201",
            )
            p101_id, p201_id = p101.id, p201.id
        library.add_paper_to_collection(collection.id, p101_id)
        library.add_paper_to_collection(collection.id, p201_id)
        return collection.id, p101_id, p201_id
    finally:
        engine.dispose()


def test_cli_run_collection_scope_json_and_human(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_fakes: Any
) -> None:
    db_url = _env(tmp_path, monkeypatch)
    collection_id, _, _ = _seed(db_url)
    fakes = pipeline_fakes()
    monkeypatch.setattr(runner_module, "build_pipeline_clients", fakes.factory)
    args = [
        "run",
        "--a",
        "fish oil",
        "--c",
        "raynaud",
        "--before-year",
        "1986",
        "--citation-check-limit",
        "0",
        "--max-llm-calls",
        "10",
        "--max-cost-usd",
        "1",
        "--output-dir",
        str(tmp_path / "reports"),
        "--collection-id",
        collection_id,
        "--json",
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.stdout
    payload = json.loads(result.stdout)
    assert payload["schema_version"] == "cli-json-v1"
    assert payload["ok"] is True
    data = payload["data"]
    assert data["schema_version"] == "run-summary-v1"
    assert data["collection_scope"]["collection_id"] == collection_id
    assert data["collection_scope"]["collection_kind"] == "project"
    run_id = data["run_id"]

    engine = create_db_engine(db_url)
    try:
        with session_scope(engine) as session:
            run = RunRepository(session).get(run_id)
            assert run is not None
            assert run.manifest["collection_scope"]["collection_id"] == collection_id
            library = LibraryService(engine=engine)
            detail = library.get_collection(collection_id)
            assert run_id in {item.run_id for item in detail.runs}
    finally:
        engine.dispose()

    human = runner.invoke(app, args[:-1])
    assert human.exit_code == 0, human.stdout
    assert f"Scope: project {collection_id}" in human.stdout
    assert "Scoped CLI Project" in human.stdout

    both = runner.invoke(
        app,
        args[:-3] + ["--collection-id", collection_id, "--project-id", collection_id, "--json"],
    )
    assert both.exit_code == 1
    assert "mutually exclusive" in both.stdout


def test_cli_corpus_run_scope_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_url = _env(tmp_path, monkeypatch)
    collection_id, _, _ = _seed(db_url)
    missing = runner.invoke(
        app,
        [
            "corpus",
            "run",
            "Coolant flow?",
            "--collection-id",
            "missing-scope",
            "--json",
        ],
    )
    assert missing.exit_code == 1
    missing_payload = json.loads(missing.stdout)
    assert missing_payload["ok"] is False
    assert missing_payload["error"]["code"] == "local_corpus_error"

    empty = runner.invoke(
        app,
        [
            "corpus",
            "run",
            "Coolant flow?",
            "--project-id",
            collection_id,
            "--json",
        ],
    )
    assert empty.exit_code == 1
    empty_payload = json.loads(empty.stdout)
    assert empty_payload["ok"] is False
    assert empty_payload["error"]["code"] == "local_corpus_error"
    assert "no completed uploaded documents" in empty_payload["error"]["message"]
