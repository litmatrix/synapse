"""Tests for deterministic confidence and novelty scoring rubrics."""

from __future__ import annotations

import pytest

from synapse.core.scoring import (
    CONFIDENCE_RUBRIC_VERSION,
    CONFIDENCE_WEIGHTS,
    NOVELTY_RUBRIC_VERSION,
    NOVELTY_WEIGHTS,
    compute_confidence_score,
    compute_novelty_score,
)
from synapse.core.synthesis import (
    ChainStep,
    CriticIssue,
    CritiqueOutput,
    EvidenceQuote,
)
from synapse.db.base import NoveltyStatus
from synapse.domains.base import (
    ConfidenceScoringSpec,
    NoveltyScoringSpec,
    ScoringProfile,
    ScoringThresholds,
)


def _step(
    step: int,
    role: str,
    *,
    pmids: list[str],
    direction: str = "increases",
    quote: bool = True,
) -> ChainStep:
    return ChainStep(
        step=step,
        role=role,  # type: ignore[arg-type]
        from_entity="A",
        to_entity="B",
        direction=direction,  # type: ignore[arg-type]
        mechanism="mechanism",
        pmids=pmids,
        confidence=0.7,
        confidence_rationale="rationale",
        evidence_quotes=[EvidenceQuote(pmid=pmids[0], quote="quote")] if quote else [],
    )


def _critic(
    verdict: str = "accept", issues: list[CriticIssue] | None = None, confidence: float = 0.9
) -> CritiqueOutput:
    return CritiqueOutput(
        verdict=verdict,  # type: ignore[arg-type]
        summary="summary",
        issues=issues or [],
        confidence=confidence,
    )


def test_rubric_weights_and_versions() -> None:
    assert sum(CONFIDENCE_WEIGHTS.values()) == pytest.approx(1.0)
    assert sum(NOVELTY_WEIGHTS.values()) == pytest.approx(1.0)
    assert CONFIDENCE_RUBRIC_VERSION == "confidence-rubric-v1"
    assert NOVELTY_RUBRIC_VERSION == "novelty-rubric-v1"


def test_perfect_confidence_score_is_100() -> None:
    chain = [
        _step(1, "A_to_B", pmids=["101", "102"]),
        _step(2, "B_to_C", pmids=["201", "202"]),
    ]

    breakdown = compute_confidence_score(
        paper_count_a=5,
        paper_count_c=5,
        chain=chain,
        verification_passed=True,
        critic=_critic(),
        verified_pmids={"101", "102", "201", "202"},
    )

    assert breakdown.score == pytest.approx(100.0)
    assert breakdown.rubric_version == CONFIDENCE_RUBRIC_VERSION
    assert {component.name for component in breakdown.components} == set(CONFIDENCE_WEIGHTS)
    assert all(component.value == pytest.approx(1.0) for component in breakdown.components)


def test_confidence_score_known_weighted_example() -> None:
    chain = [
        _step(1, "A_to_B", pmids=["101"], direction="increases", quote=True),
        _step(2, "B_to_C", pmids=["201"], direction="unknown", quote=False),
    ]
    critic = _critic(
        "revise",
        issues=[
            CriticIssue(step=1, severity="medium", issue="gap"),
            CriticIssue(step=2, severity="low", issue="detail"),
        ],
        confidence=0.8,
    )

    breakdown = compute_confidence_score(
        paper_count_a=1,
        paper_count_c=2,
        chain=chain,
        verification_passed=True,
        critic=critic,
        verified_pmids={"101", "201", "999"},
    )

    values = {component.name: component.value for component in breakdown.components}
    assert values["evidence_support"] == pytest.approx(0.5)
    assert values["chain_citation"] == pytest.approx(0.75)
    assert values["verification"] == pytest.approx(1.0)
    assert values["mechanistic_completeness"] == pytest.approx(0.7)
    assert values["critic_assessment"] == pytest.approx(0.38)
    assert breakdown.score == pytest.approx(63.1)


def test_confidence_components_respond_to_evidence_and_critic() -> None:
    chain = [
        _step(1, "A_to_B", pmids=["101"], quote=False),
        _step(2, "B_to_C", pmids=["201"], quote=False),
    ]
    base = compute_confidence_score(
        paper_count_a=1,
        paper_count_c=1,
        chain=chain,
        verification_passed=True,
        critic=_critic(),
        verified_pmids={"101", "201"},
    )
    failed_verification = compute_confidence_score(
        paper_count_a=1,
        paper_count_c=1,
        chain=chain,
        verification_passed=False,
        critic=_critic(),
        verified_pmids={"101", "201"},
    )
    with_quotes = compute_confidence_score(
        paper_count_a=1,
        paper_count_c=1,
        chain=[
            _step(1, "A_to_B", pmids=["101"], quote=True),
            _step(2, "B_to_C", pmids=["201"], quote=True),
        ],
        verification_passed=True,
        critic=_critic(),
        verified_pmids={"101", "201"},
    )
    high_issue = compute_confidence_score(
        paper_count_a=1,
        paper_count_c=1,
        chain=chain,
        verification_passed=True,
        critic=_critic(
            "accept",
            issues=[CriticIssue(severity="high", issue="major flaw")],
        ),
        verified_pmids={"101", "201"},
    )

    assert failed_verification.score < base.score
    assert with_quotes.score > base.score
    assert high_issue.score < base.score


def test_confidence_rejects_unknown_pmids_from_breadth() -> None:
    chain = [
        _step(1, "A_to_B", pmids=["888"], quote=False),
        _step(2, "B_to_C", pmids=["201"], quote=False),
    ]
    breakdown = compute_confidence_score(
        paper_count_a=1,
        paper_count_c=1,
        chain=chain,
        verification_passed=True,
        critic=_critic(),
        verified_pmids={"101", "201"},
    )
    component = next(c for c in breakdown.components if c.name == "chain_citation")
    assert component.inputs["distinct_verified_pmids"] == 1
    assert component.inputs["steps_with_valid_pmid"] == pytest.approx(0.5)


def test_perfect_novelty_score_is_novel() -> None:
    breakdown = compute_novelty_score(
        direct_cooccurrence_count=0,
        direct_ratio=0.0,
        overlap_count=0,
        max_direct_overlap_ratio=0.01,
        citation_cross_link_count=0,
        citation_checked_count=10,
        citation_error=None,
        specificity_penalty=1.0,
    )

    assert breakdown.score == pytest.approx(100.0)
    assert breakdown.status is NoveltyStatus.NOVEL
    assert breakdown.rubric_version == NOVELTY_RUBRIC_VERSION
    assert breakdown.thresholds == {"novel": 70.0, "semi_novel": 40.0}


def test_novelty_semi_novel_within_direct_tolerance() -> None:
    breakdown = compute_novelty_score(
        direct_cooccurrence_count=1,
        direct_ratio=0.005,
        overlap_count=0,
        max_direct_overlap_ratio=0.01,
        citation_cross_link_count=0,
        citation_checked_count=10,
        citation_error=None,
        specificity_penalty=1.0,
    )
    values = {component.name: component.value for component in breakdown.components}
    assert values["direct_absence"] == pytest.approx(0.25)
    assert values["citation_absence"] == pytest.approx(1.0)
    assert breakdown.score == pytest.approx(62.5)
    assert breakdown.status is NoveltyStatus.SEMI_NOVEL


def test_novelty_known_when_direct_and_citation_links_high() -> None:
    breakdown = compute_novelty_score(
        direct_cooccurrence_count=5,
        direct_ratio=0.5,
        overlap_count=2,
        max_direct_overlap_ratio=0.01,
        citation_cross_link_count=2,
        citation_checked_count=10,
        citation_error=None,
        specificity_penalty=0.5,
    )
    values = {component.name: component.value for component in breakdown.components}
    assert values["direct_absence"] == 0.0
    assert values["citation_absence"] == pytest.approx(0.8)
    assert values["bridge_specificity"] == pytest.approx(0.5)
    assert breakdown.score == pytest.approx(34.0)
    assert breakdown.status is NoveltyStatus.KNOWN


def test_novelty_citation_error_and_overlap_handling() -> None:
    error_breakdown = compute_novelty_score(
        direct_cooccurrence_count=0,
        direct_ratio=0.0,
        overlap_count=0,
        max_direct_overlap_ratio=0.01,
        citation_cross_link_count=0,
        citation_checked_count=0,
        citation_error="timeout",
        specificity_penalty=1.0,
    )
    assert error_breakdown.score == pytest.approx(70.0)
    assert error_breakdown.status is NoveltyStatus.SEMI_NOVEL

    overlap_breakdown = compute_novelty_score(
        direct_cooccurrence_count=0,
        direct_ratio=0.0,
        overlap_count=2,
        max_direct_overlap_ratio=0.01,
        citation_cross_link_count=0,
        citation_checked_count=10,
        citation_error=None,
        specificity_penalty=1.0,
    )
    values = {component.name: component.value for component in overlap_breakdown.components}
    assert values["direct_absence"] == pytest.approx(0.75)


def test_novelty_status_requires_zero_links_for_novel() -> None:
    breakdown = compute_novelty_score(
        direct_cooccurrence_count=0,
        direct_ratio=0.0,
        overlap_count=0,
        max_direct_overlap_ratio=0.01,
        citation_cross_link_count=1,
        citation_checked_count=100,
        citation_error=None,
        specificity_penalty=1.0,
    )
    assert breakdown.score >= 70.0
    assert breakdown.status is NoveltyStatus.SEMI_NOVEL


def test_custom_scoring_profile_changes_weights_penalties_and_versions() -> None:
    profile = ScoringProfile(
        confidence_rubric_version="confidence-custom-v1",
        confidence_weights={
            "evidence_support": 0.10,
            "chain_citation": 0.15,
            "verification": 0.15,
            "mechanistic_completeness": 0.10,
            "critic_assessment": 0.50,
        },
        novelty_rubric_version="novelty-custom-v1",
        novelty_weights={
            "direct_absence": 0.20,
            "citation_absence": 0.30,
            "bridge_specificity": 0.50,
        },
        critic_issue_penalties={"high": 0.5, "medium": 0.2, "low": 0.05},
        bridge_scoring_version="bridge-custom-v1",
    )
    chain = [
        _step(1, "A_to_B", pmids=["101"], quote=False),
        _step(2, "B_to_C", pmids=["201"], quote=False),
    ]
    critic = _critic(
        "revise",
        issues=[CriticIssue(step=1, severity="high", issue="weak")],
    )

    base_confidence = compute_confidence_score(
        paper_count_a=1,
        paper_count_c=1,
        chain=chain,
        verification_passed=False,
        critic=critic,
        verified_pmids={"101", "201"},
    )
    custom_confidence = compute_confidence_score(
        paper_count_a=1,
        paper_count_c=1,
        chain=chain,
        verification_passed=False,
        critic=critic,
        verified_pmids={"101", "201"},
        scoring_profile=profile,
    )
    assert custom_confidence.rubric_version == "confidence-custom-v1"
    assert custom_confidence.score != base_confidence.score

    novelty_kwargs = {
        "direct_cooccurrence_count": 1,
        "direct_ratio": 0.005,
        "overlap_count": 0,
        "max_direct_overlap_ratio": 0.01,
        "citation_cross_link_count": 1,
        "citation_checked_count": 10,
        "citation_error": None,
        "specificity_penalty": 1.0,
    }
    base_novelty = compute_novelty_score(**novelty_kwargs)
    custom_novelty = compute_novelty_score(**novelty_kwargs, scoring_profile=profile)
    assert custom_novelty.rubric_version == "novelty-custom-v1"
    assert custom_novelty.score != base_novelty.score
    assert custom_novelty.score == pytest.approx((0.20 * 0.25 + 0.30 * 0.9 + 0.50) * 100)


def test_scores_are_deterministic() -> None:
    chain = [
        _step(1, "A_to_B", pmids=["101"]),
        _step(2, "B_to_C", pmids=["201"]),
    ]
    first = compute_confidence_score(
        paper_count_a=2,
        paper_count_c=1,
        chain=chain,
        verification_passed=True,
        critic=_critic("revise"),
        verified_pmids={"101", "201"},
    )
    second = compute_confidence_score(
        paper_count_a=2,
        paper_count_c=1,
        chain=chain,
        verification_passed=True,
        critic=_critic("revise"),
        verified_pmids={"101", "201"},
    )
    assert first.model_dump() == second.model_dump()

    novelty_kwargs = {
        "direct_cooccurrence_count": 0,
        "direct_ratio": 0.0,
        "overlap_count": 0,
        "max_direct_overlap_ratio": 0.01,
        "citation_cross_link_count": 0,
        "citation_checked_count": 5,
        "citation_error": None,
        "specificity_penalty": 0.5,
    }
    assert (
        compute_novelty_score(**novelty_kwargs).model_dump()
        == compute_novelty_score(**novelty_kwargs).model_dump()
    )


def test_declarative_scoring_specs_and_thresholds_validate() -> None:
    with pytest.raises(ValueError):
        ConfidenceScoringSpec(support_cap=0)
    with pytest.raises(ValueError):
        ConfidenceScoringSpec(citation_breadth_cap=0)
    with pytest.raises(ValueError):
        ConfidenceScoringSpec(
            mechanistic_role_weight=0.0,
            mechanistic_direction_weight=0.0,
            mechanistic_quote_weight=0.0,
        )
    with pytest.raises(ValueError):
        ConfidenceScoringSpec(critic_verdict_scores={"accept": 1.5})
    with pytest.raises(ValueError):
        ConfidenceScoringSpec(critic_verdict_scores={})
    with pytest.raises(ValueError):
        ScoringThresholds(novel_threshold=40.0, semi_novel_threshold=70.0)
    with pytest.raises(ValueError):
        ScoringProfile(
            confidence_rubric_version="v1",
            confidence_weights={"evidence_support": 0.0},
            novelty_rubric_version="v1",
            novelty_weights={"direct_absence": 1.0},
        )


def test_custom_confidence_spec_changes_normalization_and_verdict_scores() -> None:
    profile = ScoringProfile(
        confidence_rubric_version="confidence-spec-v1",
        confidence_weights={
            "evidence_support": 0.20,
            "chain_citation": 0.20,
            "verification": 0.20,
            "mechanistic_completeness": 0.20,
            "critic_assessment": 0.20,
        },
        novelty_rubric_version="novelty-spec-v1",
        novelty_weights={
            "direct_absence": 0.50,
            "citation_absence": 0.30,
            "bridge_specificity": 0.20,
        },
        confidence_spec=ConfidenceScoringSpec(
            support_cap=1.0,
            citation_breadth_cap=1.0,
            mechanistic_role_weight=1.0,
            mechanistic_direction_weight=0.0,
            mechanistic_quote_weight=0.0,
            required_roles=("A_to_B",),
            critic_verdict_scores={"accept": 0.8, "revise": 0.4, "reject": 0.0},
        ),
    )
    chain = [
        _step(1, "A_to_B", pmids=["101"], quote=False),
        _step(2, "B_to_C", pmids=["201"], quote=False),
    ]
    critic = _critic("accept")

    base = compute_confidence_score(
        paper_count_a=1,
        paper_count_c=1,
        chain=chain,
        verification_passed=True,
        critic=critic,
        verified_pmids={"101", "201"},
    )
    custom = compute_confidence_score(
        paper_count_a=1,
        paper_count_c=1,
        chain=chain,
        verification_passed=True,
        critic=critic,
        verified_pmids={"101", "201"},
        scoring_profile=profile,
    )

    values = {component.name: component.value for component in custom.components}
    assert values["evidence_support"] == pytest.approx(1.0)
    assert values["chain_citation"] == pytest.approx(1.0)
    assert values["mechanistic_completeness"] == pytest.approx(1.0)
    assert values["critic_assessment"] == pytest.approx(0.8)
    assert custom.score == pytest.approx(96.0)
    assert custom.score != base.score


def test_custom_novelty_spec_and_profile_thresholds_control_status() -> None:
    profile = ScoringProfile(
        confidence_rubric_version="confidence-spec-v1",
        confidence_weights={
            "evidence_support": 0.30,
            "chain_citation": 0.20,
            "verification": 0.15,
            "mechanistic_completeness": 0.15,
            "critic_assessment": 0.20,
        },
        novelty_rubric_version="novelty-spec-v1",
        novelty_weights={
            "direct_absence": 0.50,
            "citation_absence": 0.30,
            "bridge_specificity": 0.20,
        },
        novelty_spec=NoveltyScoringSpec(
            direct_absence_full=0.8,
            direct_absence_overlap_penalty=0.5,
            direct_absence_tolerance_scale=0.4,
            citation_absence_full=0.9,
            citation_absence_scale=0.5,
        ),
        thresholds=ScoringThresholds(novel_threshold=80.0, semi_novel_threshold=50.0),
    )

    novel = compute_novelty_score(
        direct_cooccurrence_count=0,
        direct_ratio=0.0,
        overlap_count=0,
        max_direct_overlap_ratio=0.01,
        citation_cross_link_count=0,
        citation_checked_count=10,
        citation_error=None,
        specificity_penalty=1.0,
        scoring_profile=profile,
    )
    assert novel.score == pytest.approx(87.0)
    assert novel.status is NoveltyStatus.NOVEL
    assert novel.thresholds == {"novel": 80.0, "semi_novel": 50.0}

    semi = compute_novelty_score(
        direct_cooccurrence_count=1,
        direct_ratio=0.005,
        overlap_count=0,
        max_direct_overlap_ratio=0.01,
        citation_cross_link_count=0,
        citation_checked_count=10,
        citation_error=None,
        specificity_penalty=1.0,
        scoring_profile=profile,
    )
    values = {component.name: component.value for component in semi.components}
    assert values["direct_absence"] == pytest.approx(0.2)
    assert values["citation_absence"] == pytest.approx(0.9)
    assert semi.score == pytest.approx(57.0)
    assert semi.status is NoveltyStatus.SEMI_NOVEL

    explicit = compute_novelty_score(
        direct_cooccurrence_count=0,
        direct_ratio=0.0,
        overlap_count=0,
        max_direct_overlap_ratio=0.01,
        citation_cross_link_count=0,
        citation_checked_count=10,
        citation_error=None,
        specificity_penalty=1.0,
        novel_threshold=90.0,
        semi_novel_threshold=60.0,
        scoring_profile=profile,
    )
    assert explicit.thresholds == {"novel": 90.0, "semi_novel": 60.0}
    assert explicit.status is NoveltyStatus.SEMI_NOVEL
    with pytest.raises(ValueError):
        compute_novelty_score(
            direct_cooccurrence_count=0,
            direct_ratio=0.0,
            overlap_count=0,
            max_direct_overlap_ratio=0.01,
            citation_cross_link_count=0,
            citation_checked_count=10,
            citation_error=None,
            specificity_penalty=1.0,
            novel_threshold=40.0,
            semi_novel_threshold=60.0,
        )
