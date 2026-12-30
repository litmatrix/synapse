"""CLI and JSON contract tests for the longitudinal claim ledger."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
from typer.testing import CliRunner

from synapse.cli import app
from synapse.config import get_settings
from synapse.contracts import CONTRACT_MODELS, ERROR_CODES
from synapse.db.base import CollectionKind, PaperSource
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import ClaimEvidence, DocumentClaim
from synapse.db.repositories import PaperRepository
from synapse.services import CollectionCreate, LibraryService

SCHEMA_DIR = Path(__file__).resolve().parent / "fixtures" / "contracts" / "v1"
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
    db_url = f"sqlite:///{tmp_path / 'claims-cli.db'}"
    monkeypatch.setenv("SYNAPSE_DB__URL", db_url)
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    get_settings.cache_clear()
    return db_url


def _seed(db_url: str) -> dict[str, Any]:
    run_migrations(db_url)
    engine = create_db_engine(db_url)
    try:
        library = LibraryService(engine=engine)
        collection = library.create_collection(
            CollectionCreate(name="Claim CLI Project", kind=CollectionKind.PROJECT)
        )
        with session_scope(engine) as session:
            paper = PaperRepository(session).upsert(
                source=PaperSource.MANUAL,
                source_id="upload-1",
                title="Coolant study",
                abstract="Coolant flow prevents thermal runaway.",
            )
            paper_id = paper.id
            claim = DocumentClaim(
                document_id=paper_id,
                subject="Coolant Flow",
                predicate="prevents",
                object="Thermal Runaway",
                subject_normalized="coolant flow",
                object_normalized="thermal runaway",
                confidence=0.9,
                chunk_index=0,
                evidence_quote="Coolant flow prevents thermal runaway.",
                claim_key="",
                polarity="positive",
                qualifiers=[],
            )
            session.add(claim)
            session.flush()
            session.add(
                ClaimEvidence(
                    claim_id=claim.id,
                    document_id=paper_id,
                    chunk_index=0,
                    quote="Coolant flow prevents thermal runaway.",
                    quote_hash="b" * 64,
                )
            )
        library.add_paper_to_collection(collection.id, paper_id)
        return {"collection_id": collection.id, "paper_id": paper_id}
    finally:
        engine.dispose()


def test_claims_cli_create_list_show_status_note_history_sync_reconcile(
    tmp_path: Path, monkeypatch: Any
) -> None:
    db_url = _env(tmp_path, monkeypatch)
    ids = _seed(db_url)
    collection_id = ids["collection_id"]

    created = runner.invoke(
        app,
        [
            "claims",
            "create",
            collection_id,
            "--subject",
            "Coolant Flow",
            "--predicate",
            "prevents",
            "--object",
            "Thermal Runaway",
            "--qualifier",
            "ambient",
            "--json",
        ],
    )
    assert created.exit_code == 0, created.stdout
    created_payload = _parse(created.stdout)
    assert created_payload["command"] == "claims create"
    assert created_payload["data"]["schema_version"] == "claim-mutation-v1"
    claim_id = created_payload["data"]["detail"]["claim"]["id"]

    listed = runner.invoke(app, ["claims", "list", collection_id, "--json"])
    assert listed.exit_code == 0, listed.stdout
    listed_payload = _parse(listed.stdout)
    assert listed_payload["data"]["schema_version"] == "claim-list-v1"
    assert [item["id"] for item in listed_payload["data"]["claims"]] == [claim_id]

    shown = runner.invoke(app, ["claims", "show", claim_id, "--json"])
    assert shown.exit_code == 0, shown.stdout
    shown_payload = _parse(shown.stdout)
    assert shown_payload["data"]["schema_version"] == "claim-detail-v1"
    assert shown_payload["data"]["claim"]["status"] == "proposed"

    noted = runner.invoke(
        app,
        ["claims", "note", claim_id, "--title", "Review", "--body", "Check evidence.", "--json"],
    )
    assert noted.exit_code == 0, noted.stdout
    assert _parse(noted.stdout)["data"]["detail"]["claim"]["note_count"] == 1

    status = runner.invoke(
        app,
        [
            "claims",
            "status",
            claim_id,
            "--to",
            "supported",
            "--reason",
            "Manual review supports claim.",
            "--json",
        ],
    )
    assert status.exit_code == 0, status.stdout
    status_payload = _parse(status.stdout)
    assert status_payload["data"]["detail"]["claim"]["status"] == "supported"

    invalid = runner.invoke(
        app,
        [
            "claims",
            "status",
            claim_id,
            "--to",
            "proposed",
            "--reason",
            "invalid backwards transition",
            "--json",
        ],
    )
    assert invalid.exit_code == 1
    invalid_payload = _parse(invalid.stdout)
    assert invalid_payload["ok"] is False
    assert invalid_payload["error"]["code"] == "invalid_status_transition"

    history = runner.invoke(app, ["claims", "history", claim_id, "--json"])
    assert history.exit_code == 0, history.stdout
    history_payload = _parse(history.stdout)
    assert history_payload["data"]["schema_version"] == "claim-history-v1"
    assert history_payload["data"]["verification"]["verified"] is True
    assert len(history_payload["data"]["events"]) == 2

    synced = runner.invoke(app, ["claims", "sync", collection_id, "--json"])
    assert synced.exit_code == 0, synced.stdout
    synced_payload = _parse(synced.stdout)
    assert synced_payload["data"]["schema_version"] == "claim-sync-v1"
    assert synced_payload["data"]["summary"]["processed_document_claims"] == 1

    reconciled = runner.invoke(app, ["claims", "reconcile", collection_id, "--json"])
    assert reconciled.exit_code == 0, reconciled.stdout
    reconciled_payload = _parse(reconciled.stdout)
    assert reconciled_payload["data"]["schema_version"] == "claim-reconcile-v1"
    assert reconciled_payload["data"]["summary"]["checked_claims"] >= 2

    human = runner.invoke(app, ["claims", "list", collection_id])
    assert human.exit_code == 0, human.stdout
    assert claim_id in human.stdout
    assert "Coolant Flow prevents Thermal Runaway" in human.stdout

    missing = runner.invoke(app, ["claims", "show", "missing", "--json"])
    assert missing.exit_code == 1
    assert _parse(missing.stdout)["error"]["code"] == "claim_not_found"

    # Library note command accepts --claim-id.
    note_via_library = runner.invoke(
        app,
        ["collections", "note", "--claim-id", claim_id, "--body", "Library note"],
    )
    assert note_via_library.exit_code == 0, note_via_library.stdout
    assert "ledger_claim" in note_via_library.stdout
