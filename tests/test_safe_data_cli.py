"""CLI tests for export, import, audited delete, and backup/restore."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
from typer.testing import CliRunner

from synapse.cli import app
from synapse.config import get_settings
from synapse.contracts import CONTRACT_MODELS, ERROR_CODES
from synapse.db.base import PaperSource
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.repositories import PaperRepository
from synapse.services import (
    CollectionCreate,
    LibraryService,
    NoteCreate,
)

SCHEMA_DIR = Path(__file__).resolve().parent / "fixtures" / "contracts" / "v1"
runner = CliRunner()


def _schema(name: str) -> dict[str, Any]:
    return json.loads((SCHEMA_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))


def _parse_output(output: str) -> dict[str, Any]:
    parsed = json.loads(output)
    assert parsed["schema_version"] == "cli-json-v1"
    jsonschema.validate(instance=parsed, schema=_schema("cli-json-v1"))
    CONTRACT_MODELS["cli-json-v1"].model_validate(parsed)
    if parsed["ok"]:
        data = parsed["data"]
        version = data.get("schema_version")
        if version in CONTRACT_MODELS:
            jsonschema.validate(instance=data, schema=_schema(version))
            CONTRACT_MODELS[version].model_validate(data)
    else:
        assert parsed["error"]["code"] in ERROR_CODES
        data = parsed["data"]
        if data is not None:
            version = data.get("schema_version")
            if version in CONTRACT_MODELS:
                jsonschema.validate(instance=data, schema=_schema(version))
                CONTRACT_MODELS[version].model_validate(data)
    return parsed


def _configure(tmp_path: Path, monkeypatch: Any, db_name: str) -> str:
    db_url = f"sqlite:///{tmp_path / db_name}"
    monkeypatch.setenv("SYNAPSE_DB__URL", db_url)
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    get_settings.cache_clear()
    run_migrations(db_url)
    return db_url


def _seed(db_url: str, tmp_path: Path) -> dict[str, str]:
    engine = create_db_engine(db_url)
    try:
        with session_scope(engine) as session:
            paper = PaperRepository(session).upsert(
                source=PaperSource.PUBMED,
                source_id="101",
                pmid="101",
                title="Safe Data Paper",
            )
            paper_id = paper.id
        service = LibraryService(engine=engine)
        collection = service.create_collection(CollectionCreate(name="CLI Project"))
        service.add_paper_to_collection(collection.id, paper_id)
        note = service.create_note(NoteCreate(body="CLI note", collection_id=collection.id))
        service.close()
        return {"collection_id": collection.id, "note_id": note.id}
    finally:
        engine.dispose()


def test_export_import_and_delete_cli_json(tmp_path: Path, monkeypatch: Any) -> None:
    db_url = _configure(tmp_path, monkeypatch, "source.db")
    ids = _seed(db_url, tmp_path)
    archive = tmp_path / "workspace.zip"

    exported = runner.invoke(
        app,
        ["export", "workspace", "--output", str(archive), "--json"],
    )
    assert exported.exit_code == 0, exported.stdout
    payload = _parse_output(exported.stdout)
    assert payload["command"] == "export workspace"
    assert payload["data"]["schema_version"] == "export-result-v1"
    assert payload["data"]["export_kind"] == "workspace"
    assert payload["data"]["manifest"]["counts"]["collections"] == 1
    assert "Exported workspace archive" not in exported.stdout

    library_archive = tmp_path / "library.zip"
    library_export = runner.invoke(
        app, ["export", "library", "--output", str(library_archive), "--json"]
    )
    assert library_export.exit_code == 0, library_export.stdout
    assert _parse_output(library_export.stdout)["command"] == "export library"

    run_export = runner.invoke(
        app,
        ["export", "run", "missing-run", "--output", str(tmp_path / "run.zip"), "--json"],
    )
    assert run_export.exit_code == 1
    assert _parse_output(run_export.stdout)["error"]["code"] == "run_not_found"

    # Import into a fresh configured database.
    target_url = _configure(tmp_path, monkeypatch, "target.db")
    assert target_url != db_url
    preview = runner.invoke(app, ["import", str(archive), "--dry-run", "--json"])
    assert preview.exit_code == 0, preview.stdout
    preview_payload = _parse_output(preview.stdout)
    assert preview_payload["command"] == "import"
    assert preview_payload["data"]["schema_version"] == "import-result-v1"
    assert preview_payload["data"]["dry_run"] is True
    assert preview_payload["data"]["total_rows"] > 0

    imported = runner.invoke(app, ["import", str(archive), "--json"])
    assert imported.exit_code == 0, imported.stdout
    imported_payload = _parse_output(imported.stdout)
    assert imported_payload["data"]["dry_run"] is False
    assert imported_payload["data"]["imported_counts"]["collections"] == 1

    conflict = runner.invoke(app, ["import", str(archive), "--json"])
    assert conflict.exit_code == 1
    assert _parse_output(conflict.stdout)["error"]["code"] == "import_conflict"

    # Generic audited delete dry-run -> token -> execute.
    dry_run = runner.invoke(
        app,
        ["delete", "collection", ids["collection_id"], "--dry-run", "--json"],
    )
    assert dry_run.exit_code == 0, dry_run.stdout
    run_payload = _parse_output(dry_run.stdout)
    assert run_payload["data"]["schema_version"] == "deletion-dry-run-v1"
    token = run_payload["data"]["confirmation_token"]

    missing_token = runner.invoke(app, ["delete", "collection", ids["collection_id"], "--json"])
    assert missing_token.exit_code == 1
    assert _parse_output(missing_token.stdout)["error"]["code"] == "confirmation_required"

    executed = runner.invoke(
        app,
        [
            "delete",
            "collection",
            ids["collection_id"],
            "--confirm-token",
            token,
            "--json",
        ],
    )
    assert executed.exit_code == 0, executed.stdout
    executed_payload = _parse_output(executed.stdout)
    assert executed_payload["data"]["schema_version"] == "deletion-audit-v1"
    assert executed_payload["data"]["deleted"] is True

    # Collection-specific hard-delete flow also uses the same dry-run token.
    created = runner.invoke(app, ["collections", "create", "Second", "--json"])
    assert created.exit_code == 0, created.stdout
    second_id = _parse_output(created.stdout)["data"]["collection"]["id"]
    second_preview = runner.invoke(
        app,
        ["collections", "delete", second_id, "--hard", "--dry-run", "--json"],
    )
    assert second_preview.exit_code == 0, second_preview.stdout
    second_manifest = _parse_output(second_preview.stdout)
    assert second_manifest["data"]["schema_version"] == "deletion-dry-run-v1"
    second_deleted = runner.invoke(
        app,
        [
            "collections",
            "delete",
            second_id,
            "--hard",
            "--confirm-token",
            second_manifest["data"]["confirmation_token"],
            "--json",
        ],
    )
    assert second_deleted.exit_code == 0, second_deleted.stdout
    assert _parse_output(second_deleted.stdout)["data"]["schema_version"] == "deletion-audit-v1"


def test_backup_cli_json_and_human_outputs(tmp_path: Path, monkeypatch: Any) -> None:
    db_url = _configure(tmp_path, monkeypatch, "backup-source.db")
    _seed(db_url, tmp_path)
    backup_path = tmp_path / "backup.db"

    created = runner.invoke(app, ["backup", "create", "--output", str(backup_path), "--json"])
    assert created.exit_code == 0, created.stdout
    created_payload = _parse_output(created.stdout)
    assert created_payload["command"] == "backup create"
    assert created_payload["data"]["schema_version"] == "backup-result-v1"
    assert created_payload["data"]["manifest"]["db_schema_revision"] == "0016"

    verified = runner.invoke(app, ["backup", "verify", str(backup_path), "--json"])
    assert verified.exit_code == 0, verified.stdout
    verified_payload = _parse_output(verified.stdout)
    assert verified_payload["command"] == "backup verify"
    assert verified_payload["data"]["schema_version"] == "backup-verification-v1"
    assert verified_payload["data"]["verified"] is True

    target_path = tmp_path / "restored.db"
    restored = runner.invoke(
        app,
        [
            "backup",
            "restore",
            str(backup_path),
            "--target",
            str(target_path),
            "--json",
        ],
    )
    assert restored.exit_code == 0, restored.stdout
    restored_payload = _parse_output(restored.stdout)
    assert restored_payload["command"] == "backup restore"
    assert restored_payload["data"]["schema_version"] == "restore-result-v1"
    assert restored_payload["data"]["restored"] is True
    assert Path(restored_payload["data"]["target_path"]) == target_path

    exists = runner.invoke(
        app,
        [
            "backup",
            "restore",
            str(backup_path),
            "--target",
            str(target_path),
            "--json",
        ],
    )
    assert exists.exit_code == 1
    assert _parse_output(exists.stdout)["error"]["code"] == "restore_target_exists"

    tampered = tmp_path / "tampered.db"
    tampered.write_bytes(backup_path.read_bytes() + b"x")
    manifest_path = Path(str(backup_path) + ".manifest.json")
    tampered_manifest = Path(str(tampered) + ".manifest.json")
    tampered_manifest.write_text(manifest_path.read_text(encoding="utf-8"), encoding="utf-8")
    failed = runner.invoke(
        app,
        [
            "backup",
            "verify",
            str(tampered),
            "--manifest",
            str(tampered_manifest),
            "--json",
        ],
    )
    assert failed.exit_code == 1
    failed_payload = _parse_output(failed.stdout)
    assert failed_payload["error"]["code"] == "backup_checksum_mismatch"
    assert failed_payload["data"]["verified"] is False

    human_backup = tmp_path / "human-backup.db"
    human_created = runner.invoke(app, ["backup", "create", "--output", str(human_backup)])
    assert human_created.exit_code == 0, human_created.stdout
    assert "Created backup:" in human_created.stdout
    human_verified = runner.invoke(app, ["backup", "verify", str(human_backup)])
    assert human_verified.exit_code == 0, human_verified.stdout
    assert "Backup verified:" in human_verified.stdout
