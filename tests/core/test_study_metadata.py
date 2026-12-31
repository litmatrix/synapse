"""Fixture tests for grounded study metadata verification, aggregation, and scoring."""

from __future__ import annotations

import pytest

from synapse.core.scoring import compute_confidence_score
from synapse.core.study_metadata import (
    StudyFieldExtraction,
    aggregate_study_metadata,
    extract_study_metadata_patterns,
    metadata_fallback_value,
    normalize_study_value,
    verify_study_metadata,
)
from synapse.core.synthesis import ChainStep, CritiqueOutput, EvidenceQuote
from synapse.domains.base import (
    DocumentChunk,
    ScoringProfile,
    StudyQualityScoringSpec,
)
from synapse.domains.biomedical import BIOMEDICAL_PROFILE
from synapse.domains.engineering import ENGINEERING_PROFILE


def _chunks() -> dict[int, DocumentChunk]:
    return {
        0: DocumentChunk(
            chunk_index=0,
            section_index=1,
            page=2,
            text=(
                "We performed a randomized controlled trial in adult patients with n = 24 "
                "participants receiving fish oil versus placebo. Primary endpoints were "
                "Raynaud attacks and pain score. Limitations include small sample size."
            ),
        ),
        1: DocumentChunk(
            chunk_index=1,
            text="The study reports n = 48 participants in the extension cohort.",
        ),
    }


def test_verify_study_metadata_normalizes_all_fields_and_drops_ungrounded() -> None:
    chunks = _chunks()
    fields = [
        StudyFieldExtraction(
            field_name="study_type",
            value="Randomized Controlled Trial",
            confidence=0.9,
            chunk_index=0,
            evidence_quote="randomized controlled trial",
        ),
        StudyFieldExtraction(
            field_name="model_population",
            value="adult patients",
            confidence=0.8,
            chunk_index=0,
            evidence_quote="adult patients",
        ),
        StudyFieldExtraction(
            field_name="intervention_exposure",
            value="fish oil vs placebo",
            confidence=0.8,
            chunk_index=0,
            evidence_quote="fish oil versus placebo",
        ),
        StudyFieldExtraction(
            field_name="sample_size",
            value="24 participants",
            confidence=0.9,
            chunk_index=0,
            evidence_quote="n = 24 participants",
        ),
        StudyFieldExtraction(
            field_name="endpoints",
            value="Raynaud attacks; pain score",
            confidence=0.8,
            chunk_index=0,
            evidence_quote="Primary endpoints were Raynaud attacks and pain score.",
        ),
        StudyFieldExtraction(
            field_name="limitations",
            value="small sample size",
            confidence=0.7,
            chunk_index=0,
            evidence_quote="Limitations include small sample size.",
        ),
        StudyFieldExtraction(
            field_name="publication_type",
            value="journal article",
            confidence=0.7,
            chunk_index=0,
            evidence_quote="randomized controlled trial",
        ),
        StudyFieldExtraction(
            field_name="study_type",
            value="cohort study",
            confidence=0.9,
            chunk_index=0,
            evidence_quote="this quote is not in the chunk",
        ),
        StudyFieldExtraction(
            field_name="sample_size",
            value="not a number",
            confidence=0.9,
            chunk_index=0,
            evidence_quote="n = 24 participants",
        ),
        StudyFieldExtraction(
            field_name="study_type",
            value="made_up_design",
            confidence=0.9,
            chunk_index=0,
            evidence_quote="randomized controlled trial",
        ),
        StudyFieldExtraction(
            field_name="unknown_field",
            value="x",
            confidence=0.5,
            chunk_index=0,
            evidence_quote="randomized controlled trial",
        ),
    ]
    valid, warnings = verify_study_metadata(
        fields,
        chunks,
        profile=BIOMEDICAL_PROFILE,
        document_id=1,
    )
    names = [field.field_name for field in valid]
    assert names == [
        "study_type",
        "model_population",
        "intervention_exposure",
        "sample_size",
        "endpoints",
        "limitations",
        "publication_type",
    ]
    by_name = {field.field_name: field for field in valid}
    assert by_name["study_type"].value == "randomized_controlled_trial"
    assert by_name["publication_type"].value == "journal_article"
    assert by_name["sample_size"].value == "24"
    assert by_name["endpoints"].value == ["pain score", "Raynaud attacks"]
    assert by_name["study_type"].evidence[0].quote_hash
    assert by_name["study_type"].evidence[0].verified is True
    assert any(w.startswith("ungrounded_study_field:study_type") for w in warnings)
    assert any(w.startswith("invalid_sample_size") for w in warnings)
    assert any(w.startswith("invalid_study_type") for w in warnings)
    assert "invalid_study_field_name:unknown_field" in warnings


def test_sample_size_ranges_and_normalization_errors() -> None:
    assert (
        normalize_study_value("sample_size", "n = 1,200", profile=BIOMEDICAL_PROFILE)[0] == "1200"
    )
    text, value_json, warning = normalize_study_value(
        "sample_size", "12-18", profile=BIOMEDICAL_PROFILE
    )
    assert text == "12-18"
    assert value_json == {"min": 12, "max": 18}
    assert warning is None
    assert normalize_study_value("sample_size", "0", profile=BIOMEDICAL_PROFILE)[2].startswith(
        "invalid_sample_size"
    )
    assert normalize_study_value("study_type", "unknown design", profile=BIOMEDICAL_PROFILE)[
        2
    ].startswith("invalid_study_type")
    assert normalize_study_value("study_type", "  ", profile=BIOMEDICAL_PROFILE)[2] == (
        "empty_study_field_value"
    )


def test_aggregate_conflict_and_explicit_unknown_states() -> None:
    chunks = _chunks()
    valid, warnings = verify_study_metadata(
        [
            StudyFieldExtraction(
                field_name="sample_size",
                value="24",
                chunk_index=0,
                evidence_quote="n = 24 participants",
            ),
            StudyFieldExtraction(
                field_name="sample_size",
                value="48",
                chunk_index=1,
                evidence_quote="n = 48 participants",
            ),
            StudyFieldExtraction(
                field_name="study_type",
                value="randomized_controlled_trial",
                chunk_index=0,
                evidence_quote="randomized controlled trial",
            ),
        ],
        chunks,
        profile=BIOMEDICAL_PROFILE,
        document_id=7,
    )
    stored = aggregate_study_metadata(
        7,
        valid,
        profile=BIOMEDICAL_PROFILE,
        source_kind="llm",
        warnings=warnings,
    )
    assert stored.status == "partial"
    assert stored.conflict_count == 1
    by_name = {field.field_name: field for field in stored.fields}
    assert by_name["study_type"].state == "reported"
    assert by_name["study_type"].value_text == "randomized_controlled_trial"
    sample = by_name["sample_size"]
    assert sample.state == "conflict"
    assert [candidate["value_text"] for candidate in sample.conflict_candidates] == [
        "24",
        "48",
    ]
    assert len(sample.evidence) == 2
    assert by_name["endpoints"].state == "not_reported"
    assert by_name["model_population"].state == "not_reported"
    assert stored.unknown_count == 5
    assert stored.rejected_count == 0
    # Deterministic ordering and payloads regardless of input order.
    stored_reversed = aggregate_study_metadata(
        7,
        list(reversed(valid)),
        profile=BIOMEDICAL_PROFILE,
        source_kind="llm",
        warnings=warnings,
    )
    assert stored_reversed.model_dump(mode="json") == stored.model_dump(mode="json")


def test_deterministic_pattern_fallback_and_metadata_fallback() -> None:
    chunks = list(_chunks().values())
    fields, warnings = extract_study_metadata_patterns(
        chunks,
        profile=BIOMEDICAL_PROFILE,
        document_id=3,
    )
    assert warnings == []
    by_name = {field.field_name: field for field in fields}
    assert by_name["study_type"].value == "randomized_controlled_trial"
    assert {field.value for field in fields if field.field_name == "sample_size"} == {"24", "48"}
    assert any(
        field.field_name == "limitations" and field.evidence_quote.startswith("Limitations include")
        for field in fields
    )
    assert all(field.evidence for field in fields)

    engineering_fields, _ = extract_study_metadata_patterns(
        [DocumentChunk(chunk_index=0, text="A simulation with n = 12 cases.")],
        profile=ENGINEERING_PROFILE,
        document_id=4,
    )
    engineering_by_name = {field.field_name: field for field in engineering_fields}
    assert engineering_by_name["study_type"].value == "simulation"
    assert engineering_by_name["sample_size"].value == "12"

    assert metadata_fallback_value({"zotero_item_type": "journalArticle"}) == "journal_article"
    assert metadata_fallback_value({"ris_type": "JOUR"}) == "journal_article"
    assert metadata_fallback_value({"publication_type": "preprint"}) == "preprint"
    assert metadata_fallback_value({}) is None


def _chain() -> list[ChainStep]:
    return [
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


def _critic() -> CritiqueOutput:
    return CritiqueOutput(verdict="accept", summary="ok", issues=[], confidence=0.9)


def _scoring_profile(enabled: bool, weight: float = 0.3) -> ScoringProfile:
    return ScoringProfile(
        confidence_rubric_version="confidence-study-v1",
        confidence_weights={
            "evidence_support": 0.30,
            "chain_citation": 0.20,
            "verification": 0.15,
            "mechanistic_completeness": 0.15,
            "critic_assessment": 0.20,
        },
        novelty_rubric_version="novelty-v1",
        novelty_weights={"direct_absence": 1.0},
        study_quality=StudyQualityScoringSpec(enabled=enabled, weight=weight),
    )


def test_optional_study_quality_scoring_is_explainable_and_profile_configurable() -> None:
    base_kwargs = {
        "paper_count_a": 5,
        "paper_count_c": 5,
        "chain": _chain(),
        "verification_passed": True,
        "critic": _critic(),
        "verified_pmids": {"101", "201"},
    }
    default = compute_confidence_score(**base_kwargs)
    assert "study_quality" not in {component.name for component in default.components}
    assert default.score == pytest.approx(95.0)

    disabled_profile = _scoring_profile(False)
    disabled = compute_confidence_score(
        **base_kwargs, scoring_profile=disabled_profile, study_metadata=[]
    )
    assert "study_quality" not in {component.name for component in disabled.components}
    assert disabled.score == pytest.approx(default.score)

    reported = [
        {"field_name": "study_type", "state": "reported"},
        {"field_name": "model_population", "state": "reported"},
        {"field_name": "sample_size", "state": "reported"},
        {"field_name": "endpoints", "state": "reported"},
    ]
    enabled_profile = _scoring_profile(True, weight=0.3)
    reported_score = compute_confidence_score(
        **base_kwargs, scoring_profile=enabled_profile, study_metadata=reported
    )
    components = {component.name: component for component in reported_score.components}
    assert "study_quality" in components
    assert components["study_quality"].value == pytest.approx(1.0)
    assert components["study_quality"].weight == pytest.approx(0.3)
    assert components["study_quality"].inputs["reported_field_count"] == 4
    assert "study-metadata" in components["study_quality"].explanation
    assert reported_score.score > default.score

    conflict_metadata = [
        {"field_name": "study_type", "state": "conflict"},
        {"field_name": "model_population", "state": "not_reported"},
        {"field_name": "sample_size", "state": "unknown"},
        {"field_name": "endpoints", "state": "reported"},
    ]
    conflict_score = compute_confidence_score(
        **base_kwargs, scoring_profile=enabled_profile, study_metadata=conflict_metadata
    )
    conflict_components = {component.name: component for component in conflict_score.components}
    assert conflict_components["study_quality"].value < 1.0
    assert conflict_components["study_quality"].inputs["conflict_count"] == 1
    assert conflict_score.score < reported_score.score
