"""Golden tests for canonical run snapshots, diffs, and reproducibility checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from synapse.core.diff import (
    DIFF_SCHEMA_VERSION,
    CanonicalSnapshot,
    DiffError,
    DiffQuery,
    diff_snapshots,
    snapshot_digests,
)

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "diff"


def _load_json(name: str) -> dict[str, Any]:
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


def _snapshot(name: str) -> CanonicalSnapshot:
    return CanonicalSnapshot.model_validate(_load_json(name))


def _copy_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(payload))


def test_pipeline_config_change_golden_diff_and_fingerprint() -> None:
    left = _snapshot("pipeline_base.json")
    right = _snapshot("pipeline_config_changed.json")

    report = diff_snapshots(left, right)

    assert report.schema_version == DIFF_SCHEMA_VERSION
    assert report.model_dump(mode="json") == _load_json("pipeline_config_change_expected.json")
    assert report.reproducibility.status == "expected_config_change"
    assert report.reproducibility.expected_differences is True
    assert report.reproducibility.deterministically_reproducible is None
    assert report.reproducibility.config_changed is True
    assert report.reproducibility.evidence_changed is False
    assert report.reproducibility.deterministic_output_changed is False
    assert report.reproducibility.model_output_changed is False
    assert {entry.section for entry in report.config_changes} == {"config", "profile"}
    assert report.evidence_changes == []
    assert report.model_output_changes == []
    assert report.counts.artifacts == 1
    assert report.artifact_changes[0].role == "dossier_json"
    assert report.hashes.left.config_fingerprint == "a" * 64
    assert report.hashes.right.config_fingerprint == "e" * 64


def test_local_model_output_variance_golden_diff() -> None:
    left = _snapshot("local_base.json")
    right = _snapshot("local_changed.json")

    report = diff_snapshots(left, right)

    assert report.model_dump(mode="json") == _load_json("local_model_variance_expected.json")
    assert report.reproducibility.status == "model_output_variance"
    assert report.reproducibility.expected_differences is False
    assert report.reproducibility.deterministically_reproducible is True
    assert report.reproducibility.model_output_changed is True
    assert report.reproducibility.deterministic_output_changed is False
    assert {entry.section for entry in report.model_output_changes} == {
        "hypotheses",
        "plans",
        "summary",
    }


def test_identical_snapshot_diff_is_empty_and_ignores_volatile_fields() -> None:
    payload = _load_json("pipeline_base.json")
    left = CanonicalSnapshot.model_validate(payload)
    changed = _copy_payload(payload)
    changed["subject_id"] = "another-run-id"
    changed["label"] = "different display label"
    changed["status"] = "completed"
    changed["artifacts"]["dossier_json"] = {"sha256": "0" * 64, "bytes": 999}
    changed["warnings"] = ["artifact checksum note"]
    right = CanonicalSnapshot.model_validate(changed)

    report = diff_snapshots(left, right)

    assert report.reproducibility.status == "identical"
    assert report.reproducibility.deterministically_reproducible is True
    assert report.config_changes == []
    assert report.evidence_changes == []
    assert report.model_output_changes == []
    assert report.counts.total == 0
    assert report.counts.available == 0
    assert report.hashes.left.snapshot_hash == report.hashes.right.snapshot_hash
    assert report.artifact_changes[0].role == "dossier_json"
    assert report.warnings == ["artifact checksum note"]


def test_evidence_change_is_expected_evidence_change() -> None:
    payload = _load_json("pipeline_base.json")
    left = CanonicalSnapshot.model_validate(payload)
    changed = _copy_payload(payload)
    changed["corpus_hash"] = "0" * 64
    changed["sections"]["corpus"]["corpus_hash"] = "0" * 64
    changed["sections"]["papers"]["A:101"]["content_hash"] = "f" * 64
    right = CanonicalSnapshot.model_validate(changed)

    report = diff_snapshots(left, right)

    assert report.reproducibility.status == "expected_evidence_change"
    assert report.reproducibility.expected_differences is True
    assert report.reproducibility.corpus_changed is True
    assert report.reproducibility.evidence_changed is True
    assert report.reproducibility.deterministically_reproducible is None
    assert report.config_changes == []
    assert {entry.path for entry in report.evidence_changes} == {
        "corpus.corpus_hash",
        "papers[A:101].content_hash",
    }


def test_deterministic_score_and_bridge_drift_is_unexpected() -> None:
    payload = _load_json("pipeline_base.json")
    left = CanonicalSnapshot.model_validate(payload)
    changed = _copy_payload(payload)
    changed["sections"]["scores"]["confidence"]["score"] = 71.0
    changed["sections"]["bridges"]["MESH:B1"]["score"] = 0.42
    changed["sections"]["bridges"]["MESH:B1"]["details"]["pmids_a"] = ["999"]
    right = CanonicalSnapshot.model_validate(changed)

    report = diff_snapshots(left, right)

    assert report.reproducibility.status == "unexpected_drift"
    assert report.reproducibility.deterministically_reproducible is False
    assert report.reproducibility.deterministic_output_changed is True
    assert report.reproducibility.unexpected_differences == ["bridges", "scores"]
    assert report.config_changes == []
    assert report.evidence_changes == []
    assert {entry.path for entry in report.model_output_changes} == {
        "bridges[MESH:B1].details.pmids_a",
        "bridges[MESH:B1].score",
        "scores.confidence.score",
    }
    assert all(entry.deterministic for entry in report.model_output_changes)


def test_local_pattern_and_plan_changes_are_granular_and_deterministic_flag_aware() -> None:
    payload = _load_json("local_base.json")
    left = CanonicalSnapshot.model_validate(payload)
    changed = _copy_payload(payload)
    changed["sections"]["patterns"]["contradiction:abc"]["score"] = 0.2
    changed["sections"]["patterns"]["contradiction:abc"]["evidence"]["doc:0:negative:x"] = {
        "quote": "opposing quote",
        "role": "negative",
    }
    changed["sections"]["plans"]["hypothesis:1"]["sections"]["experiment"]["items"]["Thermal test"][
        "linked_steps"
    ] = [1, 2]
    right = CanonicalSnapshot.model_validate(changed)

    report = diff_snapshots(left, right)

    assert report.reproducibility.status == "unexpected_drift"
    assert report.reproducibility.unexpected_differences == ["patterns"]
    assert {entry.path for entry in report.model_output_changes} == {
        "patterns[contradiction:abc].score",
        "patterns[contradiction:abc].evidence[doc:0:negative:x]",
        "plans[hypothesis:1].sections.experiment.items[Thermal test].linked_steps",
    }


def test_missing_fingerprint_is_indeterminate() -> None:
    payload = _load_json("pipeline_base.json")
    left = CanonicalSnapshot.model_validate(payload)
    changed = _copy_payload(payload)
    changed["config_fingerprint"] = None
    right = CanonicalSnapshot.model_validate(changed)

    report = diff_snapshots(left, right)

    assert report.reproducibility.status == "indeterminate"
    assert report.reproducibility.deterministically_reproducible is None
    assert any("config fingerprint" in note for note in report.reproducibility.notes)


def test_diff_bounds_deterministic_ordering_and_value_truncation() -> None:
    payload = _load_json("pipeline_base.json")
    left = CanonicalSnapshot.model_validate(payload)
    changed = _copy_payload(payload)
    for index in range(10):
        changed["sections"]["config"][f"field_{index}"] = "x" * 300
    right = CanonicalSnapshot.model_validate(changed)

    report = diff_snapshots(
        left,
        right,
        DiffQuery(max_entries=3, max_value_chars=80),
    )

    assert report.truncated is True
    assert report.truncation_reasons == ["max_entries"]
    assert report.counts.total == 3
    assert report.counts.available == 10
    assert [entry.path for entry in report.config_changes] == [
        "config.field_0",
        "config.field_1",
        "config.field_2",
    ]
    assert all(entry.after_truncated for entry in report.config_changes)
    assert all(entry.after_sha256 is not None for entry in report.config_changes)
    assert all(len(str(entry.after)) == 80 for entry in report.config_changes)
    assert diff_snapshots(
        left,
        right,
        DiffQuery(max_entries=3, max_value_chars=80),
    ).model_dump(mode="json") == report.model_dump(mode="json")


def test_snapshot_digests_are_section_sensitive_and_kind_mismatch_rejected() -> None:
    pipeline = _snapshot("pipeline_base.json")
    local = _snapshot("local_base.json")
    digests = snapshot_digests(pipeline)
    assert digests.config_fingerprint == pipeline.config_fingerprint
    assert digests.corpus_hash == pipeline.corpus_hash
    assert set(digests.section_hashes) >= {"config", "profile", "scores"}
    with pytest.raises(DiffError) as exc_info:
        diff_snapshots(pipeline, local)
    assert exc_info.value.code == "run_kind_mismatch"
