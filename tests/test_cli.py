"""Tests for the Synapse command-line interface."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

import synapse.cli as cli_module
from synapse import __version__
from synapse.cli import app
from synapse.clients.llm import LLMClient
from synapse.config import get_settings
from synapse.core.local_corpus import (
    LocalDiscoveryDraft,
    LocalEvidenceReference,
    LocalHypothesis,
)
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.repositories import LocalRunRepository
from synapse.domains.base import DocumentKnowledge, ExtractedClaim, ExtractedConcept
from synapse.services import LocalCorpusService

runner = CliRunner()


def _local_settings_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SYNAPSE_DB__URL", f"sqlite:///{tmp_path / 'cli-corpus.db'}")
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("SYNAPSE_INGESTION__UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()


class _CliLocalCompletion:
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
                        assumptions=["Adequate pump power."],
                        limitations=["Single note."],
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


def test_help() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "synapse" in result.stdout.lower()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == f"synapse {__version__}"


def test_config_redacts_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYNAPSE_PUBMED__API_KEY", "super-secret")

    result = runner.invoke(app, ["config"])

    assert result.exit_code == 0
    assert "super-secret" not in result.stdout
    payload = json.loads(result.stdout)
    assert payload["pubmed"]["api_key"] == "**********"


def test_corpus_cli_add_list_process_and_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _local_settings_env(monkeypatch, tmp_path)
    source = tmp_path / "cooling.md"
    source.write_text(
        "# Cooling\n\nPump forces coolant flow. Coolant flow prevents thermal runaway.\n",
        encoding="utf-8",
    )

    added = runner.invoke(app, ["corpus", "add", str(source)])
    assert added.exit_code == 0, added.stdout
    assert "Pending cooling.md" in added.stdout
    assert "Completed cooling.md" in added.stdout
    assert "document 1" in added.stdout

    listed = runner.invoke(app, ["corpus", "list", "--jobs"])
    assert listed.exit_code == 0, listed.stdout
    assert "Document 1: Cooling (markdown)" in listed.stdout
    assert "concepts=0 claims=0" in listed.stdout
    assert "Completed cooling.md" in listed.stdout

    processed = runner.invoke(app, ["corpus", "process"])
    assert processed.exit_code == 0, processed.stdout
    assert "No pending ingestion jobs." in processed.stdout

    completion = _CliLocalCompletion()
    original_factory = cli_module.create_local_corpus_service

    def fake_factory(settings: Any = None, **kwargs: Any) -> LocalCorpusService:
        resolved = settings or get_settings()
        engine = cli_module.create_db_engine(resolved.db.url)
        llm = LLMClient(
            settings=resolved.llm,
            engine=engine,
            completion_fn=completion,
            cost_fn=lambda **_: 0.001,
            supports_schema_fn=lambda _model: True,
            sleep=lambda _: None,
            rng=lambda: 0.0,
        )
        return LocalCorpusService(engine=engine, settings=resolved, llm=llm)

    assert original_factory is not None
    monkeypatch.setattr(cli_module, "create_local_corpus_service", fake_factory)
    json_out = tmp_path / "out" / "report.json"
    markdown_out = tmp_path / "out" / "report.md"
    ran = runner.invoke(
        app,
        [
            "corpus",
            "run",
            "Can coolant flow prevent thermal runaway?",
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(markdown_out),
        ],
    )
    assert ran.exit_code == 0, ran.stdout
    for expected in (
        "Local run ",
        "Query: Can coolant flow prevent thermal runaway?",
        "Domain profile: engineering",
        "Summary: Coolant flow is linked to runaway prevention.",
        "Hypothesis 1 (confidence 0.80): Coolant flow may prevent thermal runaway.",
        "Chain: Coolant Flow -> Thermal Runaway",
        "Evidence: 1 grounded chunk(s)",
        "Top bridges:",
        "JSON report:",
        "Markdown report:",
        "JSON output:",
        "Markdown output:",
    ):
        assert expected in ran.stdout
    assert json_out.is_file()
    assert markdown_out.is_file()
    report_payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert report_payload["query"] == "Can coolant flow prevent thermal runaway?"
    assert report_payload["domain_profile"] == "engineering"
    assert "# Synapse Local Corpus Discovery Report" in markdown_out.read_text(encoding="utf-8")
    assert completion.schema_calls == ["DocumentKnowledge", "LocalDiscoveryDraft"]

    failed = runner.invoke(
        app,
        ["corpus", "run", "unknown query?", "--document-id", "999"],
    )
    assert failed.exit_code == 1
    assert "Error:" in failed.stdout
    assert "documents not found" in failed.stdout
    assert completion.schema_calls == ["DocumentKnowledge", "LocalDiscoveryDraft"]

    missing = runner.invoke(app, ["corpus", "add", str(tmp_path / "missing.pdf")])
    assert missing.exit_code != 0
    bad_type = tmp_path / "archive.zip"
    bad_type.write_bytes(b"zip")
    unsupported = runner.invoke(app, ["corpus", "add", str(bad_type)])
    assert unsupported.exit_code == 1
    assert "unsupported" in unsupported.stdout.lower()


def test_diff_cli_compares_local_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _local_settings_env(monkeypatch, tmp_path)
    source = tmp_path / "cooling.md"
    source.write_text(
        "# Cooling\n\nPump forces coolant flow. Coolant flow prevents thermal runaway.\n",
        encoding="utf-8",
    )
    assert runner.invoke(app, ["corpus", "add", str(source)]).exit_code == 0

    completion = _CliLocalCompletion()
    original_factory = cli_module.create_local_corpus_service

    def fake_factory(settings: Any = None, **kwargs: Any) -> LocalCorpusService:
        resolved = settings or get_settings()
        engine = cli_module.create_db_engine(resolved.db.url)
        llm = LLMClient(
            settings=resolved.llm,
            engine=engine,
            completion_fn=completion,
            cost_fn=lambda **_: 0.001,
            supports_schema_fn=lambda _model: True,
            sleep=lambda _: None,
            rng=lambda: 0.0,
        )
        return LocalCorpusService(engine=engine, settings=resolved, llm=llm)

    assert original_factory is not None
    monkeypatch.setattr(cli_module, "create_local_corpus_service", fake_factory)
    first = runner.invoke(app, ["corpus", "run", "Can coolant flow prevent thermal runaway?"])
    second = runner.invoke(app, ["corpus", "run", "Can coolant flow prevent thermal runaway?"])
    assert first.exit_code == 0, first.stdout
    assert second.exit_code == 0, second.stdout

    settings = get_settings()
    engine = create_db_engine(settings.db.url)
    try:
        with session_scope(engine) as session:
            runs = LocalRunRepository(session).list_runs()
            assert len(runs) == 2
            run_ids = [run.id for run in runs]
    finally:
        engine.dispose()

    diff = runner.invoke(app, ["diff", run_ids[1], run_ids[0], "--local"])
    assert diff.exit_code == 0, diff.stdout
    assert "Diff local_run:" in diff.stdout
    assert "Reproducibility: identical" in diff.stdout
    assert "Config changes" in diff.stdout
    assert "Model output changes" in diff.stdout
    assert "Informational artifact changes" in diff.stdout

    missing = runner.invoke(app, ["diff", "missing-a", "missing-b", "--local"])
    assert missing.exit_code == 1
    assert "Error (run_not_found)" in missing.stdout


def test_corpus_help_lists_commands() -> None:
    result = runner.invoke(app, ["corpus", "--help"])
    assert result.exit_code == 0
    for command in ("add", "process", "list", "run"):
        assert command in result.stdout


def test_audit_cli_export_verify_and_tamper_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _local_settings_env(monkeypatch, tmp_path)
    source = tmp_path / "cooling.md"
    source.write_text(
        "# Cooling\n\nPump forces coolant flow. Coolant flow prevents thermal runaway.\n",
        encoding="utf-8",
    )
    assert runner.invoke(app, ["corpus", "add", str(source)]).exit_code == 0

    completion = _CliLocalCompletion()
    original_factory = cli_module.create_local_corpus_service

    def fake_factory(settings: Any = None, **kwargs: Any) -> LocalCorpusService:
        resolved = settings or get_settings()
        engine = cli_module.create_db_engine(resolved.db.url)
        llm = LLMClient(
            settings=resolved.llm,
            engine=engine,
            completion_fn=completion,
            cost_fn=lambda **_: 0.001,
            supports_schema_fn=lambda _model: True,
            sleep=lambda _: None,
            rng=lambda: 0.0,
        )
        return LocalCorpusService(engine=engine, settings=resolved, llm=llm)

    assert original_factory is not None
    monkeypatch.setattr(cli_module, "create_local_corpus_service", fake_factory)
    ran = runner.invoke(app, ["corpus", "run", "Can coolant flow prevent thermal runaway?"])
    assert ran.exit_code == 0, ran.stdout

    settings = get_settings()
    engine = create_db_engine(settings.db.url)
    try:
        with session_scope(engine) as session:
            runs = LocalRunRepository(session).list_runs()
            assert len(runs) == 1
            run_id = runs[0].id
            report_json_path = Path(runs[0].report_json_path or "")
    finally:
        engine.dispose()
    report_dir = report_json_path.parent
    bundle_path = report_dir / "audit_bundle.json"
    assert bundle_path.is_file()

    # Simulate a legacy completed local run without audit metadata or bundle.
    bundle_path.unlink()
    engine = create_db_engine(settings.db.url)
    try:
        with session_scope(engine) as session:
            legacy_run = LocalRunRepository(session).get(run_id)
            assert legacy_run is not None
            legacy_run.audit_bundle_path = None
            legacy_run.audit_bundle_hash = None
            legacy_run.audit_bundle_schema_version = None
    finally:
        engine.dispose()
    missing_bundle = runner.invoke(app, ["audit", "verify", run_id, "--local"])
    assert missing_bundle.exit_code == 1
    assert "db_bundle_metadata_mismatch" in missing_bundle.stdout

    exported = runner.invoke(app, ["audit", "export", run_id, "--local"])
    assert exported.exit_code == 0, exported.stdout
    assert "Exported local_run audit bundle:" in exported.stdout
    assert "Bundle hash:" in exported.stdout
    assert bundle_path.is_file()
    bundle_payload = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle_hash = bundle_payload["bundle_hash"]

    verified = runner.invoke(app, ["audit", "verify", run_id, "--local"])
    assert verified.exit_code == 0, verified.stdout
    assert "Audit bundle verified" in verified.stdout
    assert (
        "Checks: bundle_hash, subject_completed, artifacts, evidence_and_content, config_hash"
        in verified.stdout
    )

    standalone = runner.invoke(
        app,
        [
            "audit",
            "verify-bundle",
            str(bundle_path),
            "--expected-bundle-hash",
            bundle_hash,
        ],
    )
    assert standalone.exit_code == 0, standalone.stdout
    assert "Audit bundle verified" in standalone.stdout

    wrong_hash = runner.invoke(
        app,
        [
            "audit",
            "verify-bundle",
            str(bundle_path),
            "--expected-bundle-hash",
            "0" * 64,
        ],
    )
    assert wrong_hash.exit_code == 1
    assert "bundle_hash_mismatch" in wrong_hash.stdout

    copy_path = tmp_path / "copies" / "bundle.json"
    copied = runner.invoke(
        app,
        ["audit", "export", run_id, "--local", "--output", str(copy_path)],
    )
    assert copied.exit_code == 0, copied.stdout
    assert copy_path.is_file()
    copy_verified = runner.invoke(
        app,
        [
            "audit",
            "verify-bundle",
            str(copy_path),
            "--artifact-root",
            str(report_dir),
        ],
    )
    assert copy_verified.exit_code == 0, copy_verified.stdout

    original = report_json_path.read_bytes()
    report_json_path.write_bytes(original.replace(b"coolant", b"COOLANT", 1))
    tampered = runner.invoke(
        app, ["audit", "verify-bundle", str(copy_path), "--artifact-root", str(report_dir)]
    )
    assert tampered.exit_code == 1
    assert "artifact_hash_mismatch" in tampered.stdout
    report_json_path.write_bytes(original)
    assert (
        runner.invoke(
            app, ["audit", "verify-bundle", str(copy_path), "--artifact-root", str(report_dir)]
        ).exit_code
        == 0
    )

    help_result = runner.invoke(app, ["audit", "--help"])
    assert help_result.exit_code == 0
    for command in ("export", "verify", "verify-bundle"):
        assert command in help_result.stdout
