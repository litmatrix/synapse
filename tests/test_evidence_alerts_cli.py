"""CLI and JSON contract tests for deterministic new-evidence alerts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
from typer.testing import CliRunner

from synapse.cli import app
from synapse.config import get_settings
from synapse.contracts import CONTRACT_MODELS, ERROR_CODES
from synapse.core.evidence import compute_claim_key, quote_hash
from synapse.db.base import CollectionKind, PaperSource
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import ClaimEvidence, DocumentClaim
from synapse.db.repositories import LocalRunRepository, PaperRepository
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
    db_url = f"sqlite:///{tmp_path / 'alerts-cli.db'}"
    monkeypatch.setenv("SYNAPSE_DB__URL", db_url)
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    get_settings.cache_clear()
    return db_url


def _add_claim(db_url: str, paper_id: int, quote: str, *, chunk: int = 0) -> None:
    engine = create_db_engine(db_url)
    try:
        with session_scope(engine) as session:
            claim = DocumentClaim(
                document_id=paper_id,
                subject="Coolant Flow",
                predicate="prevents",
                object="Thermal Runaway",
                subject_normalized="coolant flow",
                object_normalized="thermal runaway",
                confidence=0.9,
                chunk_index=chunk,
                evidence_quote=quote,
                claim_key=compute_claim_key(
                    subject="Coolant Flow",
                    predicate="prevents",
                    object="Thermal Runaway",
                    polarity="positive",
                    qualifiers=[],
                ),
                polarity="positive",
                qualifiers=[],
            )
            session.add(claim)
            session.flush()
            session.add(
                ClaimEvidence(
                    claim_id=claim.id,
                    document_id=paper_id,
                    chunk_index=chunk,
                    quote=quote,
                    quote_hash=quote_hash(quote),
                    verified=True,
                )
            )
    finally:
        engine.dispose()


def _seed(db_url: str) -> dict[str, Any]:
    run_migrations(db_url)
    engine = create_db_engine(db_url)
    try:
        library = LibraryService(engine=engine)
        collection = library.create_collection(
            CollectionCreate(name="Alert CLI Project", kind=CollectionKind.PROJECT)
        )
        with session_scope(engine) as session:
            paper = PaperRepository(session).upsert(
                source=PaperSource.MANUAL,
                source_id="upload-1",
                title="Coolant study",
                abstract="Coolant flow prevents thermal runaway.",
            )
            paper_id = paper.id
            local_run = LocalRunRepository(session).create_run(
                query="Coolant flow?",
                domain_profile="engineering",
                document_ids=[paper_id],
            )
            local_run_id = local_run.id
            local_run.status = "completed"
            local_run.report = {
                "schema_version": "local-discovery-v1",
                "query": "Coolant flow?",
                "domain_profile": "engineering",
                "domain_profile_version": "1",
                "pattern_version": "pattern-v1",
                "document_ids": [paper_id],
                "generated_at": "2026-01-01T00:00:00+00:00",
                "warnings": [],
                "patterns": [],
            }
        _add_claim(db_url, paper_id, "Coolant flow prevents thermal runaway.")
        library.add_paper_to_collection(collection.id, paper_id)
        library.link_local_run(collection.id, local_run_id)
        return {
            "collection_id": collection.id,
            "paper_id": paper_id,
            "local_run_id": local_run_id,
        }
    finally:
        engine.dispose()


def test_alerts_cli_baseline_compare_feed_lifecycle_and_audit_diff(
    tmp_path: Path, monkeypatch: Any
) -> None:
    db_url = _env(tmp_path, monkeypatch)
    ids = _seed(db_url)
    collection_id = ids["collection_id"]

    created = runner.invoke(
        app,
        [
            "alerts",
            "baseline",
            "create",
            collection_id,
            "--label",
            "Initial",
            "--json",
        ],
    )
    assert created.exit_code == 0, created.stdout
    created_payload = _parse(created.stdout)
    assert created_payload["command"] == "alerts baseline create"
    assert created_payload["data"]["schema_version"] == "alert-baseline-v1"
    baseline = created_payload["data"]["baseline"]
    baseline_id = baseline["id"]
    assert baseline["counts"]["claims"] == 1

    again = runner.invoke(app, ["alerts", "baseline", "create", collection_id, "--json"])
    assert again.exit_code == 0, again.stdout
    assert _parse(again.stdout)["data"]["baseline"]["id"] == baseline_id

    baselines = runner.invoke(
        app, ["alerts", "baseline", "list", "--collection-id", collection_id, "--json"]
    )
    assert baselines.exit_code == 0, baselines.stdout
    baselines_payload = _parse(baselines.stdout)
    assert baselines_payload["data"]["schema_version"] == "alert-baseline-v1"
    assert [item["id"] for item in baselines_payload["data"]["baselines"]] == [baseline_id]

    query_baseline = runner.invoke(
        app,
        [
            "alerts",
            "baseline",
            "create-query",
            "--query",
            "Coolant flow?",
            "--local-run-id",
            ids["local_run_id"],
            "--json",
        ],
    )
    assert query_baseline.exit_code == 0, query_baseline.stdout
    query_payload = _parse(query_baseline.stdout)["data"]["baseline"]
    assert query_payload["scope_kind"] == "query"

    _add_claim(
        db_url,
        ids["paper_id"],
        "Coolant flow gains strong supporting evidence.",
        chunk=1,
    )
    compared = runner.invoke(app, ["alerts", "compare", baseline_id, "--json"])
    assert compared.exit_code == 0, compared.stdout
    compared_payload = _parse(compared.stdout)
    assert compared_payload["command"] == "alerts compare"
    assert compared_payload["data"]["schema_version"] == "alert-comparison-v1"
    alerts = compared_payload["data"]["alerts"]
    assert [item["alert_kind"] for item in alerts] == ["new_supporting_evidence"]
    alert_id = alerts[0]["id"]
    alert_key = alerts[0]["alert_key"]
    assert alerts[0]["evidence"][0]["quote"] == ("Coolant flow gains strong supporting evidence.")

    repeated = runner.invoke(app, ["audit", "diff", "--baseline-id", baseline_id, "--json"])
    assert repeated.exit_code == 0, repeated.stdout
    repeated_payload = _parse(repeated.stdout)
    assert repeated_payload["command"] == "audit diff"
    assert repeated_payload["data"]["schema_version"] == "alert-comparison-v1"
    assert repeated_payload["data"]["created"] is False
    assert [item["id"] for item in repeated_payload["data"]["alerts"]] == [alert_id]

    listed = runner.invoke(app, ["alerts", "list", collection_id, "--json"])
    assert listed.exit_code == 0, listed.stdout
    listed_payload = _parse(listed.stdout)
    assert listed_payload["data"]["schema_version"] == "alert-list-v1"
    assert listed_payload["data"]["total"] == 1
    assert listed_payload["data"]["counts"]["new_supporting_evidence"] == 1
    assert listed_payload["data"]["alerts"][0]["alert_key"] == alert_key

    filtered = runner.invoke(
        app,
        [
            "alerts",
            "list",
            collection_id,
            "--kind",
            "new_opposing_evidence",
            "--json",
        ],
    )
    assert filtered.exit_code == 0, filtered.stdout
    assert _parse(filtered.stdout)["data"]["total"] == 0

    shown = runner.invoke(app, ["alerts", "show", alert_id, "--json"])
    assert shown.exit_code == 0, shown.stdout
    shown_payload = _parse(shown.stdout)
    assert shown_payload["data"]["schema_version"] == "alert-record-v1"
    assert shown_payload["data"]["alert"]["alert_key"] == alert_key
    assert shown_payload["data"]["alert"]["provenance"]["baseline_id"] == baseline_id

    acknowledged = runner.invoke(
        app,
        ["alerts", "ack", alert_id, "--note", "Reviewed", "--json"],
    )
    assert acknowledged.exit_code == 0, acknowledged.stdout
    ack_payload = _parse(acknowledged.stdout)
    assert ack_payload["data"]["schema_version"] == "alert-mutation-v1"
    assert ack_payload["data"]["alert"]["status"] == "acknowledged"
    assert ack_payload["data"]["alert"]["reviewer"] == "local"

    dismissed = runner.invoke(
        app,
        [
            "alerts",
            "dismiss",
            alert_id,
            "--reason",
            "Duplicate quote",
            "--reviewer",
            "reviewer-a",
            "--json",
        ],
    )
    assert dismissed.exit_code == 0, dismissed.stdout
    dismiss_payload = _parse(dismissed.stdout)
    assert dismiss_payload["data"]["alert"]["status"] == "dismissed"
    assert dismiss_payload["data"]["alert"]["review_note"] == "Duplicate quote"

    invalid_reason = runner.invoke(app, ["alerts", "dismiss", alert_id, "--reason", " ", "--json"])
    assert invalid_reason.exit_code == 1
    assert _parse(invalid_reason.stdout)["error"]["code"] == "invalid_argument"

    invalid_kind = runner.invoke(
        app, ["alerts", "list", collection_id, "--kind", "bogus", "--json"]
    )
    assert invalid_kind.exit_code == 1
    assert _parse(invalid_kind.stdout)["error"]["code"] == "invalid_argument"

    missing = runner.invoke(app, ["alerts", "compare", "missing-baseline", "--json"])
    assert missing.exit_code == 1
    assert _parse(missing.stdout)["error"]["code"] == "alert_baseline_not_found"

    no_scope = runner.invoke(app, ["alerts", "baseline", "create", "--json"])
    assert no_scope.exit_code == 1
    assert _parse(no_scope.stdout)["error"]["code"] == "alert_scope_invalid"

    human = runner.invoke(app, ["alerts", "list", collection_id])
    assert human.exit_code == 0, human.stdout
    assert "New supporting evidence" in human.stdout
    assert alert_id in human.stdout
