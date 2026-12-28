"""Tests for `synapse collections` CLI commands."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from sqlalchemy.engine import Engine
from typer.testing import CliRunner

from synapse.cli import app
from synapse.config import get_settings
from synapse.db.base import PaperSource
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.repositories import LocalRunRepository, PaperRepository, RunRepository

runner = CliRunner()


def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
    db_url = f"sqlite:///{tmp_path / 'library-cli.db'}"
    monkeypatch.setenv("SYNAPSE_DB__URL", db_url)
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    get_settings.cache_clear()
    return db_url


def _seed(db_url: str) -> dict[str, object]:
    run_migrations(db_url)
    engine: Engine = create_db_engine(db_url)
    try:
        with session_scope(engine) as session:
            paper1 = PaperRepository(session).upsert(
                source=PaperSource.PUBMED,
                source_id="101",
                pmid="101",
                title="Coolant Flow Study",
                abstract="Coolant flow improves thermal stability.",
            )
            paper2 = PaperRepository(session).upsert(
                source=PaperSource.MANUAL,
                source_id="upload-1",
                title="Local Cooling Note",
                abstract="Coolant flow prevents thermal runaway.",
            )
            run = RunRepository(session).create_run("fish oil", "raynaud")
            local_run = LocalRunRepository(session).create_run(
                query="How does coolant flow work?",
                domain_profile="engineering",
                document_ids=[paper2.id],
            )
            return {
                "paper1_id": paper1.id,
                "paper2_id": paper2.id,
                "run_id": run.id,
                "local_run_id": local_run.id,
            }
    finally:
        engine.dispose()


def _extract_id(output: str, prefix: str) -> str:
    match = re.search(rf"{re.escape(prefix)}([0-9a-f-]{{36}})", output)
    assert match is not None, output
    return match.group(1)


def test_collections_cli_help() -> None:
    result = runner.invoke(app, ["collections", "--help"])
    assert result.exit_code == 0
    for command in (
        "create",
        "list",
        "show",
        "archive",
        "delete",
        "add-paper",
        "note",
        "link-run",
    ):
        assert command in result.stdout


def test_collections_cli_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_url = _env(monkeypatch, tmp_path)
    seeded = _seed(db_url)

    created = runner.invoke(
        app,
        [
            "collections",
            "create",
            "Battery Safety",
            "--kind",
            "project",
            "--description",
            "Thermal projects",
        ],
    )
    assert created.exit_code == 0, created.stdout
    collection_id = _extract_id(created.stdout, "project ")

    listed = runner.invoke(app, ["collections", "list"])
    assert listed.exit_code == 0, listed.stdout
    assert collection_id in listed.stdout
    assert "project | active" in listed.stdout

    saved = runner.invoke(app, ["collections", "save-paper", str(seeded["paper1_id"])])
    assert saved.exit_code == 0, saved.stdout
    saved_paper_id = _extract_id(saved.stdout, "as ")

    added = runner.invoke(
        app,
        ["collections", "add-paper", collection_id, str(seeded["paper1_id"])],
    )
    assert added.exit_code == 0, added.stdout
    assert "Added paper 1" in added.stdout

    tag_paper = runner.invoke(
        app,
        [
            "collections",
            "tag-paper",
            saved_paper_id,
            "Thermal Safety",
            "--color",
            "#ffaa00",
        ],
    )
    assert tag_paper.exit_code == 0, tag_paper.stdout
    assert "Thermal Safety" in tag_paper.stdout

    tag_collection = runner.invoke(
        app,
        ["collections", "tag-collection", collection_id, "Important"],
    )
    assert tag_collection.exit_code == 0, tag_collection.stdout
    assert "Important" in tag_collection.stdout

    created_note = runner.invoke(
        app,
        [
            "collections",
            "note",
            "--collection-id",
            collection_id,
            "--title",
            "Plan",
            "--body",
            "Run validation tests.",
        ],
    )
    assert created_note.exit_code == 0, created_note.stdout
    note_id = _extract_id(created_note.stdout, "Created note ")
    listed_notes = runner.invoke(
        app,
        ["collections", "notes", "--collection-id", collection_id],
    )
    assert listed_notes.exit_code == 0, listed_notes.stdout
    assert note_id in listed_notes.stdout
    assert "Run validation tests." in listed_notes.stdout

    linked = runner.invoke(
        app,
        ["collections", "link-run", collection_id, str(seeded["run_id"])],
    )
    assert linked.exit_code == 0, linked.stdout
    assert "Linked pipeline run" in linked.stdout
    linked_local = runner.invoke(
        app,
        [
            "collections",
            "link-run",
            collection_id,
            str(seeded["local_run_id"]),
            "--local",
        ],
    )
    assert linked_local.exit_code == 0, linked_local.stdout
    assert "Linked local run" in linked_local.stdout

    shown = runner.invoke(app, ["collections", "show", collection_id])
    assert shown.exit_code == 0, shown.stdout
    for expected in (
        "Battery Safety",
        "Coolant Flow Study",
        "Thermal Safety",
        "Important",
        "Run validation tests.",
        "fish oil → raynaud",
        "How does coolant flow work?",
    ):
        assert expected in shown.stdout

    archived = runner.invoke(app, ["collections", "archive", collection_id])
    assert archived.exit_code == 0, archived.stdout
    assert collection_id not in runner.invoke(app, ["collections", "list"]).stdout
    assert collection_id in runner.invoke(app, ["collections", "list", "--include-archived"]).stdout
    restored = runner.invoke(app, ["collections", "unarchive", collection_id])
    assert restored.exit_code == 0, restored.stdout

    updated_note = runner.invoke(
        app,
        ["collections", "update-note", note_id, "--body", "Updated note body."],
    )
    assert updated_note.exit_code == 0, updated_note.stdout
    deleted_note = runner.invoke(app, ["collections", "delete-note", note_id])
    assert deleted_note.exit_code == 0, deleted_note.stdout

    blocked_delete = runner.invoke(app, ["collections", "delete", collection_id, "--hard"])
    assert blocked_delete.exit_code == 1
    assert "confirmation" in blocked_delete.stdout.lower()
    preview = runner.invoke(app, ["collections", "delete", collection_id, "--hard", "--dry-run"])
    assert preview.exit_code == 0, preview.stdout
    token = re.search(r"Confirmation token: (dd1\.\S+)", preview.stdout)
    assert token is not None, preview.stdout
    deleted = runner.invoke(
        app,
        [
            "collections",
            "delete",
            collection_id,
            "--hard",
            "--confirm-token",
            token.group(1),
        ],
    )
    assert deleted.exit_code == 0, deleted.stdout
    missing = runner.invoke(app, ["collections", "show", collection_id])
    assert missing.exit_code == 1
    assert "Error:" in missing.stdout

    invalid_kind = runner.invoke(app, ["collections", "create", "Bad", "--kind", "other"])
    assert invalid_kind.exit_code == 1
    assert "invalid collection kind" in invalid_kind.stdout

    removed = runner.invoke(
        app,
        ["collections", "remove-paper", collection_id, str(seeded["paper2_id"])],
    )
    assert removed.exit_code == 1
    assert "Error:" in removed.stdout
