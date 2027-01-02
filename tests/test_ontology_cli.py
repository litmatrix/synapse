"""CLI and contract tests for ontology resolution, validation, catalog, and mappings."""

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
from synapse.db.models import DocumentConcept
from synapse.db.repositories import LocalRunRepository, PaperRepository

SCHEMA_DIR = Path(__file__).resolve().parent / "fixtures" / "contracts" / "v1"
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "ontology"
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
    db_url = f"sqlite:///{tmp_path / 'ontology-cli.db'}"
    monkeypatch.setenv("SYNAPSE_DB__URL", db_url)
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    get_settings.cache_clear()
    run_migrations(db_url)
    return db_url


def _seed(db_url: str) -> dict[str, Any]:
    engine = create_db_engine(db_url)
    try:
        with session_scope(engine) as session:
            paper = PaperRepository(session).upsert(
                source=PaperSource.PUBMED,
                source_id="101",
                pmid="101",
                title="Fish Oil Study",
                mesh_terms=["Fish Oil", "DHA"],
            )
            paper_id = paper.id
            session.add(
                DocumentConcept(
                    document_id=paper_id,
                    normalized_name="unknown molecule",
                    name="Unknown Molecule",
                    concept_type="CHEMICAL",
                    mention_count=1,
                    confidence=0.6,
                    evidence_quotes=[{"chunk_index": 0, "quote": "Unknown molecule"}],
                )
            )
            local_run = LocalRunRepository(session).create_run(
                query="Does coolant prevent runaway?",
                domain_profile="engineering",
                document_ids=[paper_id],
            )
            run_id = local_run.id
            local_run.status = "completed"
            local_run.report = {
                "query": local_run.query,
                "hypotheses": [],
                "patterns": [
                    {
                        "pattern_id": "contradiction:cli",
                        "kind": "contradiction",
                        "subject": "Coolant Flow",
                        "object": "Thermal Runaway",
                    }
                ],
            }
        return {"paper_id": paper_id, "local_run_id": run_id}
    finally:
        engine.dispose()


def test_ontology_cli_map_list_validate_map_paper_run_and_mappings(
    tmp_path: Path, monkeypatch: Any
) -> None:
    db_url = _env(tmp_path, monkeypatch)
    ids = _seed(db_url)
    paper_id = ids["paper_id"]
    run_id = ids["local_run_id"]

    mapped = runner.invoke(
        app,
        ["ontology", "map", "DHA", "--profile", "biomedical", "--json"],
    )
    assert mapped.exit_code == 0, mapped.stdout
    mapped_payload = _parse(mapped.stdout)
    assert mapped_payload["command"] == "ontology map"
    assert mapped_payload["data"]["schema_version"] == "ontology-resolution-v1"
    assert mapped_payload["data"]["canonical_id"] == "CHEBI:28125"
    assert mapped_payload["data"]["status"] == "mapped_synonym"
    assert mapped_payload["data"]["confidence"] == 0.95
    assert mapped_payload["data"]["candidates"][0]["canonical_id"] == "CHEBI:28125"
    assert mapped_payload["data"]["provenance"]["mapping_profile_hash"]

    unmapped = runner.invoke(app, ["ontology", "map", "unknown thing", "--json"])
    assert unmapped.exit_code == 0, unmapped.stdout
    assert _parse(unmapped.stdout)["data"]["status"] == "unmapped"

    catalog = runner.invoke(
        app,
        ["ontology", "list", "--profile", "biomedical", "--ontology", "chebi", "--json"],
    )
    assert catalog.exit_code == 0, catalog.stdout
    catalog_payload = _parse(catalog.stdout)
    assert catalog_payload["command"] == "ontology list"
    assert catalog_payload["data"]["schema_version"] == "ontology-catalog-v1"
    assert catalog_payload["data"]["count"] == 1
    assert catalog_payload["data"]["terms"][0]["canonical_id"] == "CHEBI:28125"

    validated = runner.invoke(
        app,
        [
            "ontology",
            "validate",
            str(FIXTURE_DIR / "biomedical_mapping.json"),
            "--profile",
            "biomedical",
            "--json",
        ],
    )
    assert validated.exit_code == 0, validated.stdout
    validated_payload = _parse(validated.stdout)
    assert validated_payload["data"]["schema_version"] == "ontology-validation-v1"
    assert validated_payload["data"]["valid"] is True
    assert validated_payload["data"]["term_count"] == 3
    assert validated_payload["data"]["override_count"] == 1

    invalid = runner.invoke(
        app,
        [
            "ontology",
            "validate",
            str(FIXTURE_DIR / "invalid_mapping.json"),
            "--json",
        ],
    )
    assert invalid.exit_code == 0, invalid.stdout
    invalid_payload = _parse(invalid.stdout)
    assert invalid_payload["data"]["valid"] is False
    assert invalid_payload["data"]["errors"]

    mapped_paper = runner.invoke(
        app,
        ["ontology", "map-paper", str(paper_id), "--profile", "biomedical", "--json"],
    )
    assert mapped_paper.exit_code == 0, mapped_paper.stdout
    paper_payload = _parse(mapped_paper.stdout)
    assert paper_payload["data"]["schema_version"] == "ontology-mapping-list-v1"
    assert paper_payload["data"]["total"] > 0
    canonical = {item["canonical_id"] for item in paper_payload["data"]["mappings"]}
    assert {"MESH:D005395", "CHEBI:28125"} <= canonical

    mapped_run = runner.invoke(
        app,
        ["ontology", "map-run", run_id, "--local", "--profile", "engineering", "--json"],
    )
    assert mapped_run.exit_code == 0, mapped_run.stdout
    run_payload = _parse(mapped_run.stdout)
    run_targets = {
        (item["target_kind"], item["target_ref"]): item for item in run_payload["data"]["mappings"]
    }
    assert (
        run_targets[("pattern_concept", "contradiction:cli:subject")]["canonical_id"]
        == "CUSTOM:COOLANT_FLOW"
    )

    listings = runner.invoke(
        app,
        ["ontology", "mappings", "--paper-id", str(paper_id), "--scope-kind", "paper", "--json"],
    )
    assert listings.exit_code == 0, listings.stdout
    listing_payload = _parse(listings.stdout)
    assert listing_payload["data"]["schema_version"] == "ontology-mapping-list-v1"
    assert listing_payload["data"]["total"] == paper_payload["data"]["total"]
    assert all(item["scope_kind"] == "paper" for item in listing_payload["data"]["mappings"])

    bad_status = runner.invoke(app, ["ontology", "mappings", "--status", "bogus", "--json"])
    assert bad_status.exit_code == 1
    assert _parse(bad_status.stdout)["error"]["code"] == "invalid_argument"

    bad_profile = runner.invoke(app, ["ontology", "map", "DHA", "--profile", "missing", "--json"])
    assert bad_profile.exit_code == 1
    assert _parse(bad_profile.stdout)["error"]["code"] == "ontology_profile_incompatible"

    missing_paper = runner.invoke(app, ["ontology", "map-paper", "9999", "--json"])
    assert missing_paper.exit_code == 1
    assert _parse(missing_paper.stdout)["error"]["code"] == "ontology_mapping_failed"

    missing_run = runner.invoke(app, ["ontology", "map-run", "missing-run", "--local", "--json"])
    assert missing_run.exit_code == 1
    assert _parse(missing_run.stdout)["error"]["code"] == "run_not_found"

    human = runner.invoke(app, ["ontology", "map", "fish oil"])
    assert human.exit_code == 0, human.stdout
    assert "MESH:D005395" in human.stdout
    assert "status=mapped_exact" in human.stdout
