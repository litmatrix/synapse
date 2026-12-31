"""CLI and JSON contract tests for library import/export connectors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
from typer.testing import CliRunner

from synapse.cli import app
from synapse.config import get_settings
from synapse.contracts import CONTRACT_MODELS, ERROR_CODES
from synapse.db.migrations import run_migrations

SCHEMA_DIR = Path(__file__).resolve().parent / "fixtures" / "contracts" / "v1"
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "library"
runner = CliRunner()


def _schema(name: str) -> dict[str, Any]:
    return json.loads((SCHEMA_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))


def _parse(output: str) -> dict[str, Any]:
    payload = json.loads(output)
    jsonschema.validate(instance=payload, schema=_schema("cli-json-v1"))
    CONTRACT_MODELS["cli-json-v1"].model_validate(payload)
    data = payload["data"]
    if data is not None and data.get("schema_version") in CONTRACT_MODELS:
        version = data["schema_version"]
        jsonschema.validate(instance=data, schema=_schema(version))
        CONTRACT_MODELS[version].model_validate(data)
    if not payload["ok"]:
        assert payload["error"]["code"] in ERROR_CODES
    return payload


def _env(tmp_path: Path, monkeypatch: Any) -> str:
    db_url = f"sqlite:///{tmp_path / 'library-cli.db'}"
    monkeypatch.setenv("SYNAPSE_DB__URL", db_url)
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("SYNAPSE_INGESTION__UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    run_migrations(db_url)
    return db_url


def test_library_connector_cli_import_export_history_and_errors(
    tmp_path: Path, monkeypatch: Any
) -> None:
    _env(tmp_path, monkeypatch)
    imported = runner.invoke(
        app,
        [
            "library",
            "import",
            str(FIXTURE_DIR / "sample.bib"),
            "--format",
            "bibtex",
            "--collection-name",
            "CLI Library",
            "--json",
        ],
    )
    assert imported.exit_code == 0, imported.stdout
    payload = _parse(imported.stdout)
    assert payload["command"] == "library import"
    assert payload["data"]["schema_version"] == "library-import-v1"
    job = payload["data"]["job"]
    assert job["source_format"] == "bibtex"
    assert job["created_count"] == 2
    assert job["skipped_count"] == 1
    assert len(payload["data"]["entries"]) == 3
    job_id = job["id"]

    repeated = runner.invoke(
        app,
        [
            "library",
            "import",
            str(FIXTURE_DIR / "sample.bib"),
            "--format",
            "auto",
            "--collection-name",
            "CLI Library",
            "--json",
        ],
    )
    assert repeated.exit_code == 0, repeated.stdout
    repeated_payload = _parse(repeated.stdout)
    assert repeated_payload["data"]["job"]["created_count"] == 0
    assert repeated_payload["data"]["job"]["deduplicated_count"] == 2

    dry = runner.invoke(
        app,
        [
            "library",
            "import",
            str(FIXTURE_DIR / "sample.ris"),
            "--dry-run",
            "--collection-name",
            "Would Create",
            "--json",
        ],
    )
    assert dry.exit_code == 0, dry.stdout
    assert _parse(dry.stdout)["data"]["dry_run"] is True

    imports = runner.invoke(app, ["library", "imports", "--json"])
    assert imports.exit_code == 0, imports.stdout
    imports_payload = _parse(imports.stdout)
    assert imports_payload["data"]["schema_version"] == "library-import-list-v1"
    assert len(imports_payload["data"]["jobs"]) == 2

    shown = runner.invoke(app, ["library", "show-import", job_id, "--json"])
    assert shown.exit_code == 0, shown.stdout
    shown_payload = _parse(shown.stdout)
    assert shown_payload["data"]["schema_version"] == "library-import-job-v1"
    assert shown_payload["data"]["job"]["id"] == job_id
    assert len(shown_payload["data"]["entries"]) == 3

    collections = runner.invoke(app, ["collections", "list", "--json"])
    assert collections.exit_code == 0, collections.stdout
    collection_id = _parse(collections.stdout)["data"]["collections"][0]["id"]
    output = tmp_path / "export.bib"
    exported = runner.invoke(
        app,
        [
            "library",
            "export",
            collection_id,
            "--format",
            "bibtex",
            "--output",
            str(output),
            "--json",
        ],
    )
    assert exported.exit_code == 0, exported.stdout
    exported_payload = _parse(exported.stdout)
    assert exported_payload["command"] == "library export"
    assert exported_payload["data"]["schema_version"] == "library-export-v1"
    assert exported_payload["data"]["entry_count"] == 2
    assert exported_payload["data"]["sidecar_path"]
    assert output.is_file()
    assert Path(exported_payload["data"]["sidecar_path"]).is_file()

    zotero_output = tmp_path / "export.zotero.json"
    zotero_export = runner.invoke(
        app,
        [
            "library",
            "export",
            collection_id,
            "--format",
            "zotero",
            "--output",
            str(zotero_output),
            "--json",
        ],
    )
    assert zotero_export.exit_code == 0, zotero_export.stdout
    assert _parse(zotero_export.stdout)["data"]["sidecar_path"] is None

    bad_format = runner.invoke(
        app,
        [
            "library",
            "export",
            collection_id,
            "--format",
            "bogus",
            "--output",
            str(tmp_path / "bad.bib"),
            "--json",
        ],
    )
    assert bad_format.exit_code == 1
    assert _parse(bad_format.stdout)["error"]["code"] == "unsupported_library_format"

    missing_file = runner.invoke(
        app,
        ["library", "import", str(tmp_path / "missing.bib"), "--json"],
    )
    assert missing_file.exit_code == 1
    assert _parse(missing_file.stdout)["error"]["code"] == "invalid_library_file"

    bad_policy = runner.invoke(
        app,
        [
            "library",
            "import",
            str(FIXTURE_DIR / "duplicate.bib"),
            "--on-conflict",
            "bogus",
            "--json",
        ],
    )
    assert bad_policy.exit_code == 1
    assert _parse(bad_policy.stdout)["error"]["code"] == "invalid_argument"

    missing_folder = runner.invoke(
        app,
        [
            "library",
            "import",
            str(tmp_path / "missing-folder"),
            "--format",
            "pdf-folder",
            "--json",
        ],
    )
    assert missing_folder.exit_code == 1
    assert _parse(missing_folder.stdout)["error"]["code"] == "pdf_folder_invalid"

    missing_job = runner.invoke(app, ["library", "show-import", "missing", "--json"])
    assert missing_job.exit_code == 1
    assert _parse(missing_job.stdout)["error"]["code"] == "not_found"

    human = runner.invoke(app, ["library", "imports"])
    assert human.exit_code == 0, human.stdout
    assert "bibtex" in human.stdout
    assert job_id in human.stdout
