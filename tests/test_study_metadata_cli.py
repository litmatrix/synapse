"""CLI and contract tests for study metadata extraction and inspection."""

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
from synapse.db.models import DocumentChunk
from synapse.db.repositories import PaperRepository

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
    db_url = f"sqlite:///{tmp_path / 'study-metadata-cli.db'}"
    monkeypatch.setenv("SYNAPSE_DB__URL", db_url)
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("SYNAPSE_INGESTION__UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    run_migrations(db_url)
    return db_url


def _seed(db_url: str) -> int:
    engine = create_db_engine(db_url)
    try:
        with session_scope(engine) as session:
            paper = PaperRepository(session).upsert(
                source=PaperSource.PUBMED,
                source_id="101",
                pmid="101",
                title="Fish Oil RCT",
                abstract=(
                    "We conducted a randomized controlled trial with n = 24 participants. "
                    "Limitations include small sample size."
                ),
            )
            paper_id = paper.id
            simulation = PaperRepository(session).upsert(
                source=PaperSource.MANUAL,
                source_id="simulation-1",
                title="Simulation Report",
                abstract="A simulation with n = 12 runs.",
            )
            session.add(
                DocumentChunk(
                    document_id=simulation.id,
                    chunk_index=0,
                    text="A simulation with n = 12 runs. Limitations include synthetic data.",
                )
            )
        return paper_id
    finally:
        engine.dispose()


def test_study_metadata_cli_extract_show_list_and_errors(tmp_path: Path, monkeypatch: Any) -> None:
    db_url = _env(tmp_path, monkeypatch)
    paper_id = _seed(db_url)

    extracted = runner.invoke(
        app,
        [
            "study-metadata",
            "extract",
            str(paper_id),
            "--domain-profile",
            "biomedical",
            "--json",
        ],
    )
    assert extracted.exit_code == 0, extracted.stdout
    extracted_payload = _parse(extracted.stdout)
    assert extracted_payload["command"] == "study-metadata extract"
    assert extracted_payload["data"]["schema_version"] == "study-metadata-extraction-v1"
    metadata = extracted_payload["data"]["metadata"]
    assert metadata["source_kind"] == "pattern_fallback"
    assert metadata["cached"] is False
    by_name = {field["field_name"]: field for field in metadata["fields"]}
    assert by_name["sample_size"]["state"] == "reported"
    assert by_name["sample_size"]["value_text"] == "24"
    assert by_name["sample_size"]["evidence"][0]["quote"] == "n = 24"
    assert by_name["study_type"]["value_text"] == "randomized_controlled_trial"

    cached = runner.invoke(
        app,
        [
            "study-metadata",
            "extract",
            str(paper_id),
            "--domain-profile",
            "biomedical",
            "--json",
        ],
    )
    assert cached.exit_code == 0, cached.stdout
    assert _parse(cached.stdout)["data"]["metadata"]["cached"] is True

    shown = runner.invoke(app, ["study-metadata", "show", str(paper_id), "--json"])
    assert shown.exit_code == 0, shown.stdout
    shown_payload = _parse(shown.stdout)
    assert shown_payload["command"] == "study-metadata show"
    assert shown_payload["data"]["schema_version"] == "study-metadata-v1"
    assert shown_payload["data"]["paper_id"] == paper_id
    assert shown_payload["data"]["status"] == "partial"

    listed = runner.invoke(app, ["study-metadata", "list", "--json"])
    assert listed.exit_code == 0, listed.stdout
    listed_payload = _parse(listed.stdout)
    assert listed_payload["data"]["schema_version"] == "study-metadata-list-v1"
    assert listed_payload["data"]["total"] == 1
    filtered = runner.invoke(app, ["study-metadata", "list", "--state", "conflict", "--json"])
    assert filtered.exit_code == 0, filtered.stdout
    assert _parse(filtered.stdout)["data"]["total"] == 0

    corpus = runner.invoke(
        app,
        [
            "corpus",
            "extract-metadata",
            "2",
            "--domain-profile",
            "engineering",
            "--json",
        ],
    )
    assert corpus.exit_code == 0, corpus.stdout
    corpus_payload = _parse(corpus.stdout)
    assert corpus_payload["data"]["schema_version"] == "study-metadata-extraction-v1"
    corpus_metadata = corpus_payload["data"]["metadata"]
    assert corpus_metadata["domain_profile"] == "engineering"
    corpus_by_name = {field["field_name"]: field for field in corpus_metadata["fields"]}
    assert corpus_by_name["study_type"]["value_text"] == "simulation"
    assert corpus_by_name["sample_size"]["value_text"] == "12"

    missing = runner.invoke(app, ["study-metadata", "show", "9999", "--json"])
    assert missing.exit_code == 1
    assert _parse(missing.stdout)["error"]["code"] == "study_metadata_not_found"

    invalid_state = runner.invoke(app, ["study-metadata", "list", "--state", "bogus", "--json"])
    assert invalid_state.exit_code == 1
    assert _parse(invalid_state.stdout)["error"]["code"] == "invalid_argument"

    human = runner.invoke(app, ["study-metadata", "show", str(paper_id)])
    assert human.exit_code == 0, human.stdout
    assert "sample_size" in human.stdout
    assert "randomized_controlled_trial" in human.stdout
