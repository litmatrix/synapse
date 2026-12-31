"""CLI and contract tests for evidence calibration, conflicts, and falsification."""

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
from synapse.db.repositories import LocalRunRepository, PaperRepository
from synapse.services import StudyMetadataService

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
    db_url = f"sqlite:///{tmp_path / 'calibration-cli.db'}"
    monkeypatch.setenv("SYNAPSE_DB__URL", db_url)
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    get_settings.cache_clear()
    run_migrations(db_url)
    return db_url


def _seed(db_url: str) -> dict[str, Any]:
    engine = create_db_engine(db_url)
    try:
        with session_scope(engine) as session:
            paper1 = PaperRepository(session).upsert(
                source=PaperSource.PUBMED,
                source_id="101",
                pmid="101",
                title="Positive Cooling Study",
                abstract="A randomized controlled trial with n = 40 participants.",
                pub_year=2024,
                doi="10.1000/positive",
            )
            paper2 = PaperRepository(session).upsert(
                source=PaperSource.PUBMED,
                source_id="102",
                pmid="102",
                title="Negative Cooling Study",
                abstract="A case report with n = 2 participants.",
                pub_year=2005,
                doi="10.1000/negative",
            )
            p1, p2 = int(paper1.id), int(paper2.id)
            local_run = LocalRunRepository(session).create_run(
                query="Does coolant prevent runaway?",
                domain_profile="biomedical",
                document_ids=[p1, p2],
            )
            run_id = local_run.id
            local_run.status = "completed"
            local_run.report = {
                "query": "Does coolant prevent runaway?",
                "hypotheses": [
                    {
                        "statement": "Coolant flow prevents thermal runaway.",
                        "validation_plan": ["A failing bench test would refute the mechanism."],
                    }
                ],
                "patterns": [
                    {
                        "pattern_id": "contradiction:cli",
                        "kind": "contradiction",
                        "subject": "Coolant Flow",
                        "object": "Thermal Runaway",
                        "evidence": [
                            {
                                "document_id": p1,
                                "chunk_index": 0,
                                "quote": "Coolant flow prevents thermal runaway.",
                                "role": "positive",
                                "effective_polarity": "positive",
                                "claim_key": "claim-pos",
                            },
                            {
                                "document_id": p2,
                                "chunk_index": 0,
                                "quote": "Coolant flow did not prevent thermal runaway.",
                                "role": "negative",
                                "effective_polarity": "negative",
                                "claim_key": "claim-neg",
                            },
                        ],
                    }
                ],
            }
    finally:
        engine.dispose()
    study_service = StudyMetadataService(engine=create_db_engine(db_url))
    study_service.extract_paper_metadata(p1, domain_profile="biomedical")
    study_service.extract_paper_metadata(p2, domain_profile="biomedical")
    return {"paper_id": p1, "local_run_id": run_id}


def test_calibration_cli_quality_show_conflicts_and_falsification(
    tmp_path: Path, monkeypatch: Any
) -> None:
    db_url = _env(tmp_path, monkeypatch)
    ids = _seed(db_url)
    paper_id = ids["paper_id"]
    run_id = ids["local_run_id"]

    quality = runner.invoke(
        app,
        ["calibration", "quality", str(paper_id), "--domain-profile", "biomedical", "--json"],
    )
    assert quality.exit_code == 0, quality.stdout
    quality_payload = _parse(quality.stdout)
    assert quality_payload["command"] == "calibration quality"
    assert quality_payload["data"]["schema_version"] == "evidence-quality-v1"
    assert quality_payload["data"]["paper_id"] == paper_id
    assert quality_payload["data"]["score"] > 0
    assert quality_payload["data"]["reliability_level"] in {
        "high",
        "moderate",
        "low",
        "unknown",
    }
    assert [item["name"] for item in quality_payload["data"]["components"]] == [
        "study_metadata",
        "source_type",
        "recency",
        "retraction_status",
        "citation_context",
    ]
    assert "citation_context" in quality_payload["data"]["missing_inputs"]

    shown = runner.invoke(
        app,
        ["calibration", "show", str(paper_id), "--domain-profile", "biomedical", "--json"],
    )
    assert shown.exit_code == 0, shown.stdout
    shown_payload = _parse(shown.stdout)
    assert shown_payload["data"]["schema_version"] == "evidence-calibration-v1"
    assert shown_payload["data"]["quality"]["paper_id"] == paper_id
    assert shown_payload["data"]["falsification"]["subject_kind"] == "paper"
    assert shown_payload["data"]["falsification"]["signals"]

    conflicts = runner.invoke(
        app,
        [
            "calibration",
            "conflicts",
            run_id,
            "--local",
            "--domain-profile",
            "biomedical",
            "--json",
        ],
    )
    assert conflicts.exit_code == 0, conflicts.stdout
    conflicts_payload = _parse(conflicts.stdout)
    assert conflicts_payload["command"] == "calibration conflicts"
    assert conflicts_payload["data"]["schema_version"] == "conflict-severity-v1"
    assert conflicts_payload["data"]["count"] == 1
    assessment = conflicts_payload["data"]["assessments"][0]
    assert assessment["target_id"] == "contradiction:cli"
    assert assessment["disagreement_summary"]["supporting_count"] == 1
    assert assessment["disagreement_summary"]["opposing_count"] == 1
    assert assessment["severity"] in {"none", "low", "moderate", "high", "critical"}

    falsification = runner.invoke(
        app,
        [
            "calibration",
            "falsification",
            run_id,
            "--local",
            "--domain-profile",
            "biomedical",
            "--json",
        ],
    )
    assert falsification.exit_code == 0, falsification.stdout
    falsification_payload = _parse(falsification.stdout)
    assert falsification_payload["data"]["schema_version"] == "falsification-summary-v1"
    assert falsification_payload["data"]["subject_kind"] == "hypothesis"
    assert any(
        signal["code"] == "validation_falsification_criterion"
        for signal in falsification_payload["data"]["signals"]
    )

    missing_paper = runner.invoke(app, ["calibration", "quality", "9999", "--json"])
    assert missing_paper.exit_code == 1
    assert _parse(missing_paper.stdout)["error"]["code"] == "paper_not_found"

    missing_run = runner.invoke(
        app, ["calibration", "conflicts", "missing-run", "--local", "--json"]
    )
    assert missing_run.exit_code == 1
    assert _parse(missing_run.stdout)["error"]["code"] == "run_not_found"

    human = runner.invoke(app, ["calibration", "quality", str(paper_id)])
    assert human.exit_code == 0, human.stdout
    assert "Evidence quality" in human.stdout
    assert "reliability=" in human.stdout

    human_conflicts = runner.invoke(
        app, ["calibration", "conflicts", run_id, "--local", "--domain-profile", "biomedical"]
    )
    assert human_conflicts.exit_code == 0, human_conflicts.stdout
    assert "Conflict" in human_conflicts.stdout
    assert "severity=" in human_conflicts.stdout
