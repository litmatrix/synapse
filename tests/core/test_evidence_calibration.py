"""Golden tests for deterministic evidence quality, conflict severity, and falsification."""

from __future__ import annotations

import pytest

from synapse.core.evidence_calibration import (
    assess_conflict_severity,
    assess_evidence_quality,
    build_falsification_summary,
    normalize_retraction_status,
)
from synapse.core.scoring import compute_confidence_score
from synapse.core.synthesis import ChainStep, CritiqueOutput, EvidenceQuote
from synapse.domains.base import (
    ConflictSeveritySpec,
    EvidenceCalibrationSpec,
)
from synapse.domains.biomedical import BIOMEDICAL_PROFILE


def _profile(
    *,
    enabled: bool = True,
    calibration: EvidenceCalibrationSpec | None = None,
    severity: ConflictSeveritySpec | None = None,
    confidence_weight: float = 0.0,
) -> object:
    scoring = BIOMEDICAL_PROFILE.scoring.model_copy(
        update={
            "confidence_weights": {
                **BIOMEDICAL_PROFILE.scoring.confidence_weights,
            },
            "evidence_calibration": calibration
            or EvidenceCalibrationSpec(
                enabled=enabled,
                weight=confidence_weight,
                reference_year=2025,
            ),
            "conflict_severity": severity or ConflictSeveritySpec(),
        }
    )
    return BIOMEDICAL_PROFILE.model_copy(update={"scoring": scoring})


def _study_metadata(
    *,
    study_type: str = "randomized_controlled_trial",
    conflict: bool = False,
) -> list[dict[str, object]]:
    fields = [
        {"field_name": "study_type", "state": "reported", "value_text": study_type},
        {"field_name": "model_population", "state": "reported", "value_text": "adults"},
        {"field_name": "sample_size", "state": "reported", "value_text": "120"},
        {"field_name": "endpoints", "state": "reported", "value_text": "pain score"},
        {
            "field_name": "publication_type",
            "state": "conflict" if conflict else "reported",
            "value_text": None if conflict else "journal_article",
        },
    ]
    return fields


def test_quality_golden_scores_missing_inputs_and_profile_override() -> None:
    profile = _profile()
    high = assess_evidence_quality(
        paper_id=1,
        source_type="pubmed",
        publication_type="journal_article",
        pub_year=2024,
        study_metadata=_study_metadata(),
        retraction_status="none",
        citation_context=10,
        profile=profile,
    )
    assert high.score >= 95.0
    assert high.reliability_level == "high"
    assert high.missing_inputs == []
    assert [component.name for component in high.components] == [
        "study_metadata",
        "source_type",
        "recency",
        "retraction_status",
        "citation_context",
    ]
    assert sum(component.contribution for component in high.components) == pytest.approx(
        high.score, abs=0.2
    )
    assert all(component.explanation for component in high.components)

    low = assess_evidence_quality(
        paper_id=2,
        source_type="manual",
        publication_type="preprint",
        pub_year=2000,
        study_metadata=None,
        retraction_status="retracted",
        citation_context=None,
        profile=profile,
    )
    assert low.score < high.score
    assert low.reliability_level in {"low", "unknown"}
    assert set(low.missing_inputs) >= {"study_metadata", "citation_context"}
    assert "retracted" in low.inputs["retraction_status"]
    retraction_component = next(
        component for component in low.components if component.name == "retraction_status"
    )
    assert retraction_component.value == pytest.approx(0.15)
    assert low.score == pytest.approx(55.5, abs=2.0)

    conflict_metadata = assess_evidence_quality(
        paper_id=1,
        source_type="pubmed",
        publication_type="journal_article",
        pub_year=2024,
        study_metadata=_study_metadata(conflict=True),
        retraction_status="none",
        citation_context=10,
        profile=profile,
    )
    assert "study_metadata_conflict" in conflict_metadata.warnings
    assert conflict_metadata.score < high.score

    repeat = assess_evidence_quality(
        paper_id=1,
        source_type="pubmed",
        publication_type="journal_article",
        pub_year=2024,
        study_metadata=_study_metadata(),
        retraction_status="none",
        citation_context=10,
        profile=profile,
    )
    assert repeat.model_dump(mode="json") == high.model_dump(mode="json")

    overridden = _profile(
        calibration=EvidenceCalibrationSpec(
            enabled=True,
            weight=0.0,
            reference_year=2025,
            recency_weight=0.55,
            retraction_weight=0.05,
        )
    )
    overridden_high = assess_evidence_quality(
        paper_id=1,
        source_type="pubmed",
        publication_type="journal_article",
        pub_year=2024,
        study_metadata=_study_metadata(),
        retraction_status="none",
        citation_context=10,
        profile=overridden,
    )
    assert overridden_high.score != high.score
    assert overridden_high.inputs_hash != high.inputs_hash
    assert overridden_high.scoring_profile_hash != high.scoring_profile_hash


def test_retraction_normalization_conventions() -> None:
    assert normalize_retraction_status(None) == ("unknown", ["retraction_status_missing"])
    assert normalize_retraction_status({"retracted": True, "retraction_reason": "notice"}) == (
        "retracted",
        ["retracted:notice"],
    )
    assert normalize_retraction_status({"erratum": "true"})[0] == "erratum"
    assert normalize_retraction_status({"retracted": False}) == ("none", [])
    assert normalize_retraction_status({"title": "No status"})[0] == "unknown"


def _quality(score: float, *, paper_id: int, retracted: bool = False) -> dict[str, object]:
    return {
        "paper_id": paper_id,
        "quality_score": score,
        "retracted": retracted,
        "reference": {"paper_id": paper_id},
    }


def test_conflict_severity_balance_metadata_retraction_and_overrides() -> None:
    profile = _profile()
    balanced = assess_conflict_severity(
        target_kind="pair",
        target_id="pair:coolant|runaway",
        subject_key="coolant|runaway",
        supporting=[_quality(90, paper_id=1), _quality(88, paper_id=2)],
        opposing=[_quality(86, paper_id=3), _quality(84, paper_id=4)],
        profile=profile,
    )
    assert balanced.severity in {"high", "critical"}
    assert balanced.severity_score >= 65.0
    assert balanced.support_score == pytest.approx(0.89)
    assert balanced.oppose_score == pytest.approx(0.85)
    assert balanced.disagreement_summary["supporting_count"] == 2
    assert balanced.disagreement_summary["opposing_count"] == 2
    assert balanced.disagreement_summary["strongest_supporting"]["reference"] == {"paper_id": 1}
    assert balanced.disagreement_summary["strongest_opposing"]["reference"] == {"paper_id": 3}
    assert [component.name for component in balanced.components] == [
        "quality",
        "balance",
        "breadth",
        "metadata_conflict",
        "retraction_penalty",
        "unknown_penalty",
    ]

    lopsided = assess_conflict_severity(
        target_kind="pair",
        target_id="pair:coolant|runaway",
        subject_key="coolant|runaway",
        supporting=[_quality(95, paper_id=1), _quality(95, paper_id=2)],
        opposing=[_quality(25, paper_id=3)],
        profile=profile,
    )
    assert lopsided.severity_score < balanced.severity_score
    assert lopsided.severity in {"none", "low"}

    one_sided = assess_conflict_severity(
        target_kind="pair",
        target_id="pair:x|y",
        supporting=[_quality(90, paper_id=1)],
        opposing=[],
        profile=profile,
    )
    assert one_sided.severity == "none"
    assert one_sided.severity_score == 0.0

    with_metadata_conflict = assess_conflict_severity(
        target_kind="pattern",
        target_id="pattern:1",
        supporting=[_quality(90, paper_id=1), _quality(88, paper_id=2)],
        opposing=[_quality(86, paper_id=3), _quality(84, paper_id=4)],
        profile=profile,
        metadata_conflict=True,
    )
    assert with_metadata_conflict.severity_score > balanced.severity_score

    retracted_opposition = assess_conflict_severity(
        target_kind="pattern",
        target_id="pattern:retracted",
        supporting=[_quality(90, paper_id=1), _quality(88, paper_id=2)],
        opposing=[_quality(86, paper_id=3, retracted=True), _quality(84, paper_id=4)],
        profile=profile,
    )
    assert retracted_opposition.severity_score < balanced.severity_score
    assert retracted_opposition.disagreement_summary["retracted_count"] == 1

    unknown = assess_conflict_severity(
        target_kind="pattern",
        target_id="pattern:unknown",
        supporting=[_quality(90, paper_id=1), _quality(88, paper_id=2)],
        opposing=[_quality(86, paper_id=3), _quality(84, paper_id=4)],
        profile=profile,
        missing_inputs=["pub_year", "study_metadata"],
    )
    assert unknown.severity_score < balanced.severity_score
    assert any(
        component.name == "unknown_penalty" and component.value == 0.0
        for component in unknown.components
    )

    high_threshold_profile = _profile(
        severity=ConflictSeveritySpec(
            high_threshold=0.99,
            critical_threshold=0.995,
        )
    )
    stricter = assess_conflict_severity(
        target_kind="pair",
        target_id="pair:coolant|runaway",
        subject_key="coolant|runaway",
        supporting=[_quality(90, paper_id=1), _quality(88, paper_id=2)],
        opposing=[_quality(86, paper_id=3), _quality(84, paper_id=4)],
        profile=high_threshold_profile,
    )
    assert stricter.severity_score == pytest.approx(balanced.severity_score)
    assert stricter.severity in {"moderate", "low"}


def test_falsification_summary_thresholds_references_and_determinism() -> None:
    profile = _profile()
    quality = assess_evidence_quality(
        paper_id=1,
        source_type="manual",
        publication_type="preprint",
        pub_year=2000,
        study_metadata=None,
        retraction_status="retracted",
        citation_context=None,
        profile=profile,
    )
    conflict = assess_conflict_severity(
        target_kind="pattern",
        target_id="pattern:1",
        subject_key="coolant|runaway",
        supporting=[_quality(90, paper_id=1), _quality(88, paper_id=2)],
        opposing=[_quality(86, paper_id=3), _quality(84, paper_id=4)],
        profile=profile,
    )
    summary = build_falsification_summary(
        subject_kind="hypothesis",
        subject_id="hyp-1",
        conclusion="Coolant flow prevents thermal runaway.",
        profile=profile,
        confidence_score=72.5,
        quality_assessments=[quality],
        conflict_assessment=conflict,
        unknown_fields=["study_metadata", "pub_year"],
        falsification_criteria=["A failing bench test would refute the mechanism."],
    )
    codes = [signal.code for signal in summary.signals]
    assert codes == sorted(codes)
    assert "retracted_source_impact" in codes
    assert "resolve_missing_quality_inputs" in codes
    assert "higher_quality_replication_needed" in codes
    assert "confidence_drop_threshold" in codes
    assert "resolve_unknown_study_fields" in codes
    assert "validation_falsification_criterion" in codes
    assert "resolve_high_severity_conflict" in codes
    assert summary.anchors["confidence_score"] == 72.5
    assert summary.anchors["conflict_severity"] == conflict.severity
    drop_signal = next(
        signal for signal in summary.signals if signal.code == "confidence_drop_threshold"
    )
    assert "62.5" in drop_signal.statement

    repeated = build_falsification_summary(
        subject_kind="hypothesis",
        subject_id="hyp-1",
        conclusion="Coolant flow prevents thermal runaway.",
        profile=profile,
        confidence_score=72.5,
        quality_assessments=[quality],
        conflict_assessment=conflict,
        unknown_fields=["study_metadata", "pub_year"],
        falsification_criteria=["A failing bench test would refute the mechanism."],
    )
    assert repeated.model_dump(mode="json") == summary.model_dump(mode="json")

    low_conflict = assess_conflict_severity(
        target_kind="pair",
        target_id="pair:a|b",
        subject_key="a|b",
        supporting=[_quality(90, paper_id=1)],
        opposing=[_quality(30, paper_id=2)],
        profile=profile,
    )
    low_summary = build_falsification_summary(
        subject_kind="hypothesis",
        subject_id="hyp-2",
        conclusion="Conclusion",
        profile=profile,
        conflict_assessment=low_conflict,
    )
    assert any(
        signal.code == "additional_high_quality_opposing_evidence" for signal in low_summary.signals
    )


def test_optional_quality_weighted_confidence_component() -> None:
    profile = _profile(
        calibration=EvidenceCalibrationSpec(enabled=True, weight=0.25, reference_year=2025)
    )
    quality = assess_evidence_quality(
        paper_id=1,
        source_type="pubmed",
        publication_type="journal_article",
        pub_year=2024,
        study_metadata=_study_metadata(),
        retraction_status="none",
        citation_context=10,
        profile=profile,
    )
    chain = [
        ChainStep(
            step=1,
            role="A_to_B",
            from_entity="A",
            to_entity="B",
            direction="increases",
            mechanism="mechanism",
            pmids=["101"],
            confidence=0.7,
            confidence_rationale="rationale",
            evidence_quotes=[EvidenceQuote(pmid="101", quote="quote")],
        ),
        ChainStep(
            step=2,
            role="B_to_C",
            from_entity="B",
            to_entity="C",
            direction="increases",
            mechanism="mechanism",
            pmids=["201"],
            confidence=0.7,
            confidence_rationale="rationale",
            evidence_quotes=[EvidenceQuote(pmid="201", quote="quote")],
        ),
    ]
    critic = CritiqueOutput(verdict="accept", summary="ok", issues=[], confidence=0.9)
    kwargs = {
        "paper_count_a": 5,
        "paper_count_c": 5,
        "chain": chain,
        "verification_passed": True,
        "critic": critic,
        "verified_pmids": {"101", "201"},
        "scoring_profile": profile.scoring,
        "evidence_quality": [quality],
    }
    calibrated = compute_confidence_score(**kwargs)
    component = next(item for item in calibrated.components if item.name == "evidence_calibration")
    assert component.weight == pytest.approx(0.25)
    assert component.value > 0.95
    assert component.inputs["assessment_count"] == 1
    assert component.inputs["missing_inputs"] == []
    assert "calibrated evidence quality" in component.explanation

    default = compute_confidence_score(
        paper_count_a=5,
        paper_count_c=5,
        chain=chain,
        verification_passed=True,
        critic=critic,
        verified_pmids={"101", "201"},
    )
    assert "evidence_calibration" not in {item.name for item in default.components}
