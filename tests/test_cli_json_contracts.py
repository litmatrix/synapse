"""CLI --json contract tests with schema and semantic validation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jsonschema
import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

import synapse.cli as cli_module
from synapse.cli import app
from synapse.clients.llm import LLMClient
from synapse.config import get_settings
from synapse.contracts import CONTRACT_MODELS, ERROR_CODES
from synapse.core.local_corpus import (
    LocalDiscoveryDraft,
    LocalEvidenceReference,
    LocalHypothesis,
)
from synapse.db.base import PaperSource
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.repositories import PaperRepository, RunRepository
from synapse.domains.base import DocumentKnowledge, ExtractedClaim, ExtractedConcept
from synapse.pipeline import runner as runner_module

SCHEMA_DIR = Path(__file__).resolve().parent / "fixtures" / "contracts" / "v1"
runner = CliRunner()


def _schema(name: str) -> dict[str, Any]:
    return json.loads((SCHEMA_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))


def _parse_json_output(output: str) -> dict[str, Any]:
    parsed = json.loads(output)
    assert isinstance(parsed, dict)
    assert parsed["schema_version"] == "cli-json-v1"
    jsonschema.validate(instance=parsed, schema=_schema("cli-json-v1"))
    CONTRACT_MODELS["cli-json-v1"].model_validate(parsed)
    assert parsed["ok"] == (parsed["error"] is None)
    if not parsed["ok"]:
        assert parsed["error"]["code"] in ERROR_CODES
    if parsed["data"] is not None and "schema_version" in parsed["data"]:
        data_version = parsed["data"]["schema_version"]
        if data_version in CONTRACT_MODELS:
            jsonschema.validate(
                instance=parsed["data"],
                schema=_schema(data_version),
            )
            CONTRACT_MODELS[data_version].model_validate(parsed["data"])
    return parsed


def _pipeline_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYNAPSE_DB__URL", f"sqlite:///{tmp_path / 'cli-json.db'}")
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    get_settings.cache_clear()


def _pipeline_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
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
        "--output-dir",
        str(tmp_path / "reports"),
        "--json",
        *extra,
    ]


def test_run_diff_and_audit_cli_json_contracts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_fakes: Any,
) -> None:
    _pipeline_env(tmp_path, monkeypatch)
    fakes = pipeline_fakes()
    monkeypatch.setattr(runner_module, "build_pipeline_clients", fakes.factory)

    first = runner.invoke(app, _pipeline_args(tmp_path))
    assert first.exit_code == 0, first.stdout
    first_payload = _parse_json_output(first.stdout)
    assert first_payload["command"] == "run"
    assert first_payload["ok"] is True
    assert first_payload["data"]["schema_version"] == "run-summary-v1"
    assert first_payload["data"]["status"] == "completed"
    assert first_payload["data"]["cached"] is False
    assert first_payload["data"]["hypothesis"]
    assert "Run " not in first.stdout
    run_id = first_payload["data"]["run_id"]

    second = runner.invoke(app, _pipeline_args(tmp_path, "--force"))
    assert second.exit_code == 0, second.stdout
    second_payload = _parse_json_output(second.stdout)
    second_id = second_payload["data"]["run_id"]
    assert second_id != run_id

    diff = runner.invoke(app, ["diff", run_id, second_id, "--json"])
    assert diff.exit_code == 0, diff.stdout
    diff_payload = _parse_json_output(diff.stdout)
    assert diff_payload["command"] == "diff"
    assert diff_payload["ok"] is True
    assert diff_payload["data"]["schema_version"] == "diff-v1"
    assert diff_payload["data"]["reproducibility"]["status"] == "identical"
    assert "Diff pipeline_run" not in diff.stdout

    exported = runner.invoke(app, ["audit", "export", run_id, "--json"])
    assert exported.exit_code == 0, exported.stdout
    export_payload = _parse_json_output(exported.stdout)
    assert export_payload["command"] == "audit export"
    assert export_payload["data"]["schema_version"] == "audit-export-v1"
    assert export_payload["data"]["bundle_schema_version"] == "audit-bundle-v1"
    bundle_path = Path(export_payload["data"]["bundle_path"])
    assert bundle_path.is_file()

    verified = runner.invoke(app, ["audit", "verify", run_id, "--json"])
    assert verified.exit_code == 0, verified.stdout
    verify_payload = _parse_json_output(verified.stdout)
    assert verify_payload["command"] == "audit verify"
    assert verify_payload["data"]["schema_version"] == "audit-verification-v1"
    assert verify_payload["data"]["verified"] is True

    dossier_md = tmp_path / "reports" / run_id / "dossier.md"
    original = dossier_md.read_bytes()
    dossier_md.write_bytes(original.replace(b"Fish oil", b"Tamper!"))
    tampered = runner.invoke(app, ["audit", "verify", run_id, "--json"])
    assert tampered.exit_code == 1
    tampered_payload = _parse_json_output(tampered.stdout)
    assert tampered_payload["ok"] is False
    assert tampered_payload["error"]["code"] == "audit_verification_failed"
    assert tampered_payload["data"]["verified"] is False
    assert "artifact_hash_mismatch" in tampered_payload["data"]["error_codes"]
    assert "Audit verification failed" not in tampered.stdout
    dossier_md.write_bytes(original)

    missing_bundle = runner.invoke(
        app,
        ["audit", "verify-bundle", str(tmp_path / "missing.json"), "--json"],
    )
    assert missing_bundle.exit_code == 1
    missing_payload = _parse_json_output(missing_bundle.stdout)
    assert missing_payload["ok"] is False
    assert missing_payload["error"]["code"] == "invalid_audit_bundle"
    assert missing_payload["data"]["verified"] is False

    missing_export = runner.invoke(app, ["audit", "export", "missing-run", "--json"])
    assert missing_export.exit_code == 1
    missing_export_payload = _parse_json_output(missing_export.stdout)
    assert missing_export_payload["error"]["code"] == "run_not_found"

    missing_diff = runner.invoke(app, ["diff", "missing-left", "missing-right", "--json"])
    assert missing_diff.exit_code == 1
    missing_diff_payload = _parse_json_output(missing_diff.stdout)
    assert missing_diff_payload["error"]["code"] == "run_not_found"

    invalid_override = runner.invoke(
        app,
        _pipeline_args(
            tmp_path,
            "--domain-profile-override",
            "{not-json",
        ),
    )
    assert invalid_override.exit_code == 1
    invalid_payload = _parse_json_output(invalid_override.stdout)
    assert invalid_payload["ok"] is False
    assert invalid_payload["error"]["code"] == "profile_override_invalid"

    # A fresh completion object fails synthesis once, returning a JSON pipeline error.
    failing_fakes = pipeline_fakes(fail_keyword="fish oil")
    monkeypatch.setattr(runner_module, "build_pipeline_clients", failing_fakes.factory)
    failed_run = runner.invoke(app, _pipeline_args(tmp_path, "--force"))
    assert failed_run.exit_code == 1
    failed_payload = _parse_json_output(failed_run.stdout)
    assert failed_payload["ok"] is False
    assert failed_payload["error"]["code"] == "pipeline_failed"
    assert failed_payload["error"]["details"]["stage"] == "synthesis"
    assert "Pipeline failed at stage" not in failed_run.stdout


def test_eval_patterns_json_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _pipeline_env(tmp_path, monkeypatch)
    result = runner.invoke(
        app,
        ["eval", "--patterns", "--output-dir", str(tmp_path / "eval"), "--json"],
    )
    assert result.exit_code == 0, result.stdout
    payload = _parse_json_output(result.stdout)
    assert payload["command"] == "eval"
    assert payload["ok"] is True
    assert payload["data"]["schema_version"] == "pattern-eval-v1"
    assert payload["data"]["reproducibility_hash"]
    assert "Pattern evaluation:" not in result.stdout


class _LocalJsonCompletion:
    def __init__(self) -> None:
        self.schema_calls: list[str] = []

    def __call__(self, **kwargs: Any) -> Any:
        schema = kwargs["response_format"]
        assert isinstance(schema, type) and issubclass(schema, BaseModel)
        self.schema_calls.append(schema.__name__)
        if schema is DocumentKnowledge:
            payload: BaseModel = DocumentKnowledge(
                concepts=[
                    ExtractedConcept(
                        name="Pump",
                        concept_type="COMPONENT",
                        confidence=0.9,
                        chunk_index=0,
                        evidence_quote="Pump forces coolant flow",
                    ),
                    ExtractedConcept(
                        name="Coolant Flow",
                        concept_type="PROCESS",
                        confidence=0.9,
                        chunk_index=0,
                        evidence_quote="Coolant flow prevents thermal runaway",
                    ),
                    ExtractedConcept(
                        name="Thermal Runaway",
                        concept_type="FAILURE_MODE",
                        confidence=0.9,
                        chunk_index=0,
                        evidence_quote="prevents thermal runaway",
                    ),
                ],
                claims=[
                    ExtractedClaim(
                        subject="Pump",
                        predicate="causes",
                        object="Coolant Flow",
                        confidence=0.9,
                        chunk_index=0,
                        evidence_quote="Pump forces coolant flow",
                    ),
                    ExtractedClaim(
                        subject="Coolant Flow",
                        predicate="prevents",
                        object="Thermal Runaway",
                        confidence=0.9,
                        chunk_index=0,
                        evidence_quote="Coolant flow prevents thermal runaway",
                    ),
                ],
            )
        elif schema is LocalDiscoveryDraft:
            payload = LocalDiscoveryDraft(
                summary="Coolant flow is linked to runaway prevention.",
                hypotheses=[
                    LocalHypothesis(
                        statement="Coolant flow may prevent thermal runaway.",
                        mechanism_chain=["Coolant Flow", "Thermal Runaway"],
                        rationale="Grounded in the uploaded cooling note.",
                        confidence=0.8,
                        validation_plan=["Run a pack-level thermal test."],
                        evidence=[
                            LocalEvidenceReference(
                                document_id=1,
                                chunk_index=0,
                                quote="Coolant flow prevents thermal runaway.",
                            )
                        ],
                    )
                ],
            )
        else:
            raise AssertionError(f"unexpected schema: {schema}")
        message = SimpleNamespace(content=payload.model_dump_json(), parsed=None)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=usage,
            model="fake-model",
            _hidden_params={"custom_llm_provider": "fake"},
        )


def test_corpus_cli_json_contracts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYNAPSE_DB__URL", f"sqlite:///{tmp_path / 'corpus-cli.db'}")
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("SYNAPSE_INGESTION__UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    source = tmp_path / "cooling.md"
    source.write_text(
        "# Cooling\n\nPump forces coolant flow. Coolant flow prevents thermal runaway.\n",
        encoding="utf-8",
    )

    added = runner.invoke(app, ["corpus", "add", str(source), "--json"])
    assert added.exit_code == 0, added.stdout
    add_payload = _parse_json_output(added.stdout)
    assert add_payload["command"] == "corpus add"
    assert add_payload["data"]["schema_version"] == "ingestion-jobs-v1"
    assert add_payload["data"]["count"] == 1

    listed = runner.invoke(app, ["corpus", "list", "--jobs", "--json"])
    assert listed.exit_code == 0, listed.stdout
    list_payload = _parse_json_output(listed.stdout)
    assert list_payload["data"]["schema_version"] == "corpus-list-v1"
    assert list_payload["data"]["documents"][0]["filename"] == "cooling.md"
    assert list_payload["data"]["jobs"][0]["status"] == "completed"

    processed = runner.invoke(app, ["corpus", "process", "--json"])
    assert processed.exit_code == 0, processed.stdout
    process_payload = _parse_json_output(processed.stdout)
    assert process_payload["data"]["schema_version"] == "ingestion-jobs-v1"
    assert process_payload["data"]["jobs"] == []

    completion = _LocalJsonCompletion()

    def fake_factory(settings: Any = None, **kwargs: Any) -> Any:
        resolved = settings or get_settings()
        engine = cli_module.create_db_engine(resolved.db.url)
        llm = LLMClient(
            settings=resolved.llm,
            engine=engine,
            completion_fn=completion,
            cost_fn=lambda **_: 0.001,
            supports_schema_fn=lambda _model: True,
            sleep=lambda _: None,
            rng=lambda _: 0.0,
        )
        return cli_module.LocalCorpusService(engine=engine, settings=resolved, llm=llm)

    monkeypatch.setattr(cli_module, "create_local_corpus_service", fake_factory)
    report_copy = tmp_path / "copy.json"
    ran = runner.invoke(
        app,
        [
            "corpus",
            "run",
            "Can coolant flow prevent thermal runaway?",
            "--json-out",
            str(report_copy),
            "--json",
        ],
    )
    assert ran.exit_code == 0, ran.stdout
    ran_payload = _parse_json_output(ran.stdout)
    assert ran_payload["command"] == "corpus run"
    assert ran_payload["data"]["schema_version"] == "local-run-v1"
    assert ran_payload["data"]["report"]["schema_version"] == "local-discovery-v1"
    assert report_copy.is_file()
    assert "Local run " not in ran.stdout

    failed = runner.invoke(
        app,
        ["corpus", "run", "unknown", "--document-id", "999", "--json"],
    )
    assert failed.exit_code == 1
    failed_payload = _parse_json_output(failed.stdout)
    assert failed_payload["ok"] is False
    assert failed_payload["error"]["code"] == "local_corpus_error"


def test_library_cli_json_contracts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_url = f"sqlite:///{tmp_path / 'library-json.db'}"
    monkeypatch.setenv("SYNAPSE_DB__URL", db_url)
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    get_settings.cache_clear()
    run_migrations(db_url)
    engine = create_db_engine(db_url)
    try:
        with session_scope(engine) as session:
            paper = PaperRepository(session).upsert(
                source=PaperSource.PUBMED,
                source_id="101",
                pmid="101",
                title="Coolant Flow Study",
                abstract="Coolant flow improves thermal stability.",
            )
            run = RunRepository(session).create_run("fish oil", "raynaud")
            paper_id = paper.id
            run_id = run.id
    finally:
        engine.dispose()

    created = runner.invoke(
        app,
        ["collections", "create", "Battery Safety", "--json"],
    )
    assert created.exit_code == 0, created.stdout
    created_payload = _parse_json_output(created.stdout)
    assert created_payload["command"] == "collections create"
    assert created_payload["data"]["schema_version"] == "library-mutation-v1"
    collection_id = created_payload["data"]["resource_id"]
    assert collection_id

    listed = runner.invoke(app, ["collections", "list", "--json"])
    assert listed.exit_code == 0, listed.stdout
    listed_payload = _parse_json_output(listed.stdout)
    assert listed_payload["data"]["schema_version"] == "collection-list-v1"
    assert listed_payload["data"]["collections"][0]["id"] == collection_id

    saved = runner.invoke(
        app,
        ["collections", "save-paper", str(paper_id), "--json"],
    )
    assert saved.exit_code == 0, saved.stdout
    saved_payload = _parse_json_output(saved.stdout)
    assert saved_payload["data"]["saved_paper"]["paper_id"] == paper_id

    added = runner.invoke(
        app,
        ["collections", "add-paper", collection_id, str(paper_id), "--json"],
    )
    assert added.exit_code == 0, added.stdout
    added_payload = _parse_json_output(added.stdout)
    assert added_payload["data"]["collection_paper"]["paper_id"] == paper_id

    noted = runner.invoke(
        app,
        [
            "collections",
            "note",
            "--collection-id",
            collection_id,
            "--body",
            "Follow up.",
            "--json",
        ],
    )
    assert noted.exit_code == 0, noted.stdout
    noted_payload = _parse_json_output(noted.stdout)
    assert noted_payload["data"]["note"]["target_kind"] == "collection"

    linked = runner.invoke(
        app,
        ["collections", "link-run", collection_id, run_id, "--json"],
    )
    assert linked.exit_code == 0, linked.stdout
    linked_payload = _parse_json_output(linked.stdout)
    assert linked_payload["data"]["run"]["run_id"] == run_id

    shown = runner.invoke(app, ["collections", "show", collection_id, "--json"])
    assert shown.exit_code == 0, shown.stdout
    shown_payload = _parse_json_output(shown.stdout)
    assert shown_payload["data"]["schema_version"] == "collection-detail-v1"
    assert shown_payload["data"]["collection"]["id"] == collection_id
    assert len(shown_payload["data"]["notes"]) == 1
    assert len(shown_payload["data"]["runs"]) == 1

    notes = runner.invoke(
        app,
        ["collections", "notes", "--collection-id", collection_id, "--json"],
    )
    assert notes.exit_code == 0, notes.stdout
    assert _parse_json_output(notes.stdout)["data"]["schema_version"] == "note-list-v1"

    tags = runner.invoke(app, ["collections", "tags", "--json"])
    assert tags.exit_code == 0, tags.stdout
    assert _parse_json_output(tags.stdout)["data"]["schema_version"] == "tag-list-v1"

    saved_list = runner.invoke(app, ["collections", "saved", "--json"])
    assert saved_list.exit_code == 0, saved_list.stdout
    assert _parse_json_output(saved_list.stdout)["data"]["schema_version"] == "saved-paper-list-v1"

    missing = runner.invoke(app, ["collections", "show", "missing", "--json"])
    assert missing.exit_code == 1
    missing_payload = _parse_json_output(missing.stdout)
    assert missing_payload["ok"] is False
    assert missing_payload["error"]["code"] == "collection_not_found"
    assert "Error:" not in missing.stdout

    invalid_kind = runner.invoke(
        app,
        ["collections", "create", "Bad", "--kind", "other", "--json"],
    )
    assert invalid_kind.exit_code == 1
    invalid_payload = _parse_json_output(invalid_kind.stdout)
    assert invalid_payload["error"]["code"] == "invalid_argument"
