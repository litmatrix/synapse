"""Golden JSON schema and payload contract tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from pydantic import ValidationError

from synapse.contracts import (
    CLI_JSON_SCHEMA_VERSION,
    CONTRACT_MODELS,
    ERROR_CODE_DESCRIPTIONS,
    ERROR_CODES,
    CliEnvelope,
    CliError,
    CliInputError,
    RunSummaryV1,
    build_run_summary,
    error_from_exception,
    make_cli_error,
    make_failure_envelope,
    make_success_envelope,
    render_cli_success,
    render_contract_json,
)
from synapse.core.audit import AuditBundleError
from synapse.core.diff import DiffError

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "contracts" / "v1"


def _load(name: str) -> Any:
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


def test_versioned_schema_snapshots_match_models() -> None:
    for version, model in CONTRACT_MODELS.items():
        fixture_path = FIXTURE_DIR / f"{version}.schema.json"
        assert fixture_path.is_file(), version
        assert _load(fixture_path.name) == model.model_json_schema(), version


def test_golden_payloads_validate_against_schemas_and_models() -> None:
    cases = {
        "cli-json-v1.success.json": "cli-json-v1",
        "cli-json-v1.error.json": "cli-json-v1",
        "run-summary-v1.success.json": "run-summary-v1",
        "audit-verification-v1.failed.json": "audit-verification-v1",
        "collection-detail-v1.success.json": "collection-detail-v1",
        "local-run-v1.success.json": "local-run-v1",
        "evidence-trail-v1.success.json": "evidence-trail-v1",
    }
    for fixture_name, version in cases.items():
        payload = _load(fixture_name)
        schema = _load(f"{version}.schema.json")
        jsonschema.validate(instance=payload, schema=schema)
        assert CONTRACT_MODELS[version].model_validate(payload)
        serialized = render_contract_json(payload)
        assert "api_key" not in serialized.lower()
        assert "secret" not in serialized.lower()
        assert serialized.endswith("\n")

    success_envelope = _load("cli-json-v1.success.json")
    assert success_envelope["schema_version"] == CLI_JSON_SCHEMA_VERSION
    assert success_envelope["ok"] is True
    assert success_envelope["error"] is None
    jsonschema.validate(
        instance=success_envelope["data"],
        schema=_load("run-summary-v1.schema.json"),
    )
    error_envelope = _load("cli-json-v1.error.json")
    assert error_envelope["ok"] is False
    assert error_envelope["data"] is None
    assert error_envelope["error"]["code"] == "run_not_found"

    failed_audit = _load("audit-verification-v1.failed.json")
    assert failed_audit["verified"] is False
    assert failed_audit["error_codes"] == ["artifact_hash_mismatch"]


def test_existing_diff_fixture_validates_against_diff_schema() -> None:
    diff_fixture = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "diff"
        / "pipeline_config_change_expected.json"
    )
    payload = json.loads(diff_fixture.read_text(encoding="utf-8"))
    schema = _load("diff-v1.schema.json")
    jsonschema.validate(instance=payload, schema=schema)
    assert CONTRACT_MODELS["diff-v1"].model_validate(payload)


def test_error_code_registry_is_complete_and_documented() -> None:
    assert ERROR_CODE_DESCRIPTIONS.keys() == ERROR_CODES
    assert "run_not_found" in ERROR_CODES
    assert "invalid_audit_bundle" in ERROR_CODES
    assert "profile_override_invalid" in ERROR_CODES
    docs = (Path(__file__).resolve().parents[1] / "docs" / "contracts.md").read_text(
        encoding="utf-8"
    )
    for code in ERROR_CODES:
        assert code == code.lower()
        assert code.replace("_", "").isalnum()
        assert f"`{code}`" in docs


def test_cli_envelope_and_error_mapping_invariants() -> None:
    payload = RunSummaryV1(run_id="r", config_hash="h", status="completed")
    success = make_success_envelope("run", payload)
    assert success.ok is True
    assert success.data is not None
    assert success.data["schema_version"] == "run-summary-v1"
    assert make_success_envelope("run", payload).model_dump(mode="json") == success.model_dump(
        mode="json"
    )

    with pytest.raises(ValidationError):
        CliEnvelope(command="run", ok=True, data=None, error=None)
    with pytest.raises(ValidationError):
        CliEnvelope(command="run", ok=True, data={}, error=CliError(code="x", message="x"))
    with pytest.raises(ValidationError):
        CliEnvelope(command="run", ok=False, data=None, error=None)

    failure = make_failure_envelope(
        "diff",
        error_from_exception(DiffError("different kinds", code="run_kind_mismatch")),
    )
    assert failure.ok is False
    assert failure.error is not None
    assert failure.error.code == "run_kind_mismatch"

    audit_error = error_from_exception(
        AuditBundleError("missing", code="artifact_missing"),
        details={"local": False},
    )
    assert audit_error.code == "invalid_audit_bundle"
    assert audit_error.details["reason_code"] == "artifact_missing"
    assert audit_error.details["local"] is False

    lookup_error = error_from_exception(
        LookupError("collection not found: c1"),
        not_found_code="collection_not_found",
    )
    assert lookup_error.code == "collection_not_found"

    input_error = error_from_exception(CliInputError("profile_override_invalid", "bad json"))
    assert input_error.code == "profile_override_invalid"

    unknown = error_from_exception(RuntimeError("boom"))
    assert unknown.code == "unexpected_error"

    assert make_cli_error("not_registered", "boom").code == "unexpected_error"
    rendered = render_cli_success("run", payload)
    assert json.loads(rendered)["ok"] is True
    assert rendered == render_cli_success("run", payload)


def test_run_summary_builder_preserves_contract_shape() -> None:
    from synapse.pipeline.runner import PipelineResult

    result = PipelineResult(
        run_id="run-1",
        config_hash="a" * 64,
        status="completed",
        cached=True,
        resumed=False,
        hypothesis_id="hyp-1",
        hypothesis="Hypothesis",
        confidence_score=80.0,
        novelty_score=70.0,
        novelty_status="novel",
        top_bridge={
            "entity_id": "MESH:D013931",
            "rank": 1,
            "score": 0.5,
            "paper_count_a": 1,
            "paper_count_c": 1,
            "novelty_flag": True,
        },
        json_path=Path("/tmp/dossier.json"),
        markdown_path=Path("/tmp/dossier.md"),
        stages={"retrieval": "completed"},
        llm_usage={"calls": 1, "input_tokens": 2, "output_tokens": 3, "cost_usd": 0.1},
    )
    contract = build_run_summary(result)
    assert contract.model_dump(mode="json")["schema_version"] == "run-summary-v1"
    assert contract.cached is True
    assert contract.top_bridge is not None
    assert contract.top_bridge.entity_id == "MESH:D013931"
    assert contract.json_path == "/tmp/dossier.json"
