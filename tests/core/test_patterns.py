"""Tests for relation polarity semantics and discovery pattern detectors."""

from __future__ import annotations

from pattern_fixtures import load_pattern_corpus

from synapse.core.evidence import compute_claim_key
from synapse.core.patterns import (
    PATTERN_VERSION,
    combine_polarities,
    detect_contradictions,
    detect_cross_domain_transfers,
    detect_gaps,
    detect_patterns,
    effective_claim_polarity,
    pattern_counts,
    relation_polarity_for,
)
from synapse.domains.base import StoredClaim
from synapse.domains.registry import get_domain_profile


def _claim(
    document_id: int,
    subject: str,
    predicate: str,
    obj: str,
    *,
    polarity: str = "positive",
    confidence: float = 0.9,
) -> StoredClaim:
    subject_norm = " ".join(subject.split()).casefold()
    object_norm = " ".join(obj.split()).casefold()
    return StoredClaim(
        document_id=document_id,
        subject=subject,
        predicate=predicate,
        object=obj,
        subject_normalized=subject_norm,
        object_normalized=object_norm,
        confidence=confidence,
        chunk_index=0,
        evidence_quote=f"{subject} {predicate} {obj}.",
        claim_key=compute_claim_key(
            subject=subject_norm,
            predicate=predicate,
            object=object_norm,
            polarity=polarity,
        ),
        polarity=polarity,  # type: ignore[arg-type]
    )


def test_relation_polarity_semantics_from_domain_profiles() -> None:
    engineering = get_domain_profile("engineering")
    biomedical = get_domain_profile("biomedical")

    assert relation_polarity_for(engineering, "causes") == "positive"
    assert relation_polarity_for(engineering, "improves") == "positive"
    assert relation_polarity_for(engineering, "enables") == "positive"
    assert relation_polarity_for(engineering, "degrades") == "negative"
    assert relation_polarity_for(engineering, "prevents") == "negative"
    assert relation_polarity_for(engineering, "correlates_with") == "neutral"
    assert relation_polarity_for(engineering, "unknown") == "neutral"
    assert relation_polarity_for(engineering, "not_a_relation") == "neutral"
    assert engineering.claims.relation_directed("correlates_with") is False
    assert engineering.claims.relation_directed("causes") is True

    assert relation_polarity_for(biomedical, "increases") == "positive"
    assert relation_polarity_for(biomedical, "activates") == "positive"
    assert relation_polarity_for(biomedical, "decreases") == "negative"
    assert relation_polarity_for(biomedical, "inhibits") == "negative"
    assert relation_polarity_for(biomedical, "co_occurs") == "neutral"
    assert biomedical.claims.relation_directed("co_occurs") is False

    assert combine_polarities("positive", "positive") == "positive"
    assert combine_polarities("negative", "positive") == "negative"
    assert combine_polarities("positive", "negative") == "negative"
    assert combine_polarities("negative", "negative") == "positive"
    assert combine_polarities("neutral", "positive") == "positive"
    assert combine_polarities("neutral", "negative") == "negative"
    assert combine_polarities("positive", "neutral") == "neutral"
    assert combine_polarities("negative", "mixed") == "neutral"


def test_effective_claim_polarity_uses_relation_and_claim_polarity() -> None:
    profile = get_domain_profile("engineering")

    assert effective_claim_polarity(_claim(1, "A", "improves", "B"), profile) == "positive"
    assert effective_claim_polarity(_claim(1, "A", "degrades", "B"), profile) == "negative"
    assert (
        effective_claim_polarity(
            _claim(1, "A", "improves", "B", polarity="negative"),
            profile,
        )
        == "negative"
    )
    assert (
        effective_claim_polarity(
            _claim(1, "A", "prevents", "B", polarity="negative"),
            profile,
        )
        == "positive"
    )
    assert (
        effective_claim_polarity(
            _claim(1, "A", "correlates_with", "B", polarity="negative"),
            profile,
        )
        == "negative"
    )
    assert (
        effective_claim_polarity(
            _claim(1, "A", "causes", "B", polarity="mixed"),
            profile,
        )
        == "neutral"
    )


def test_detect_contradictions_returns_evidence_backed_records() -> None:
    fixture = load_pattern_corpus()
    profile = get_domain_profile("engineering")

    patterns = detect_contradictions(fixture.claims, profile=profile)

    assert len(patterns) == 1
    pattern = patterns[0]
    assert pattern.kind == "contradiction"
    assert pattern.subject == "Coolant Flow"
    assert pattern.object == "Thermal Stability"
    assert pattern.document_ids == [1, 2]
    assert pattern.relation == "improves vs degrades"
    assert pattern.metadata["positive_predicates"] == ["improves"]
    assert pattern.metadata["negative_predicates"] == ["degrades"]
    assert {evidence.document_id for evidence in pattern.evidence} == {1, 2}
    assert {evidence.effective_polarity for evidence in pattern.evidence} == {
        "positive",
        "negative",
    }
    assert {evidence.role for evidence in pattern.evidence} == {"positive", "negative"}
    assert all(evidence.quote for evidence in pattern.evidence)
    assert 0.0 < pattern.score <= 1.0
    assert 0.0 < pattern.confidence <= 1.0
    assert pattern.pattern_id.startswith("contradiction:")

    repeated = detect_contradictions(fixture.claims, profile=profile)
    assert [item.model_dump() for item in repeated] == [item.model_dump() for item in patterns]


def test_detect_contradictions_handles_claim_polarity_and_ignores_neutral() -> None:
    profile = get_domain_profile("engineering")
    claims = [
        _claim(1, "Pump", "improves", "Flow", polarity="positive"),
        _claim(2, "Pump", "improves", "Flow", polarity="negative"),
        _claim(3, "Pump", "correlates_with", "Flow", polarity="positive"),
        _claim(4, "Pump", "correlates_with", "Flow", polarity="neutral"),
    ]

    patterns = detect_contradictions(claims, profile=profile)

    assert len(patterns) == 1
    assert patterns[0].subject == "Pump"
    assert patterns[0].object == "Flow"
    assert patterns[0].metadata["positive_predicates"] == ["improves"]
    assert patterns[0].metadata["negative_predicates"] == ["improves"]
    assert {evidence.claim_polarity for evidence in patterns[0].evidence} == {
        "positive",
        "negative",
    }


def test_detect_gaps_finds_unclaimed_cooccurring_concepts() -> None:
    fixture = load_pattern_corpus()
    profile = get_domain_profile("engineering")

    patterns = detect_gaps(
        fixture.concepts,
        fixture.claims,
        profile=profile,
        relevant_concepts=["Pump", "Thermal Runaway"],
        community_by_node=fixture.community_by_node,
    )

    assert patterns
    gap = next(
        pattern
        for pattern in patterns
        if {pattern.subject, pattern.object} == {"Pump", "Thermal Runaway"}
    )
    assert gap.kind == "gap"
    assert gap.relation is None
    assert gap.document_ids == [1]
    assert gap.claim_keys == []
    assert gap.metadata["crosses_communities"] is True
    assert gap.metadata["priority"] == 1.0
    assert gap.evidence
    assert all(evidence.role == "co_occurrence" for evidence in gap.evidence)
    assert {evidence.document_id for evidence in gap.evidence} == {1}
    assert all(evidence.quote for evidence in gap.evidence)
    assert 0.0 < gap.score <= 1.0
    assert gap.pattern_id.startswith("gap:")
    assert not any(
        {pattern.subject, pattern.object} == {"Coolant Flow", "Thermal Stability"}
        for pattern in patterns
    )


def test_detect_cross_domain_transfers_links_claims_across_communities() -> None:
    fixture = load_pattern_corpus()
    profile = get_domain_profile("engineering")

    patterns = detect_cross_domain_transfers(
        fixture.claims,
        profile=profile,
        community_by_node=fixture.community_by_node,
    )

    assert patterns
    transfer = next(
        pattern
        for pattern in patterns
        if pattern.subject == "Pump" and pattern.object == "Thermal Runaway"
    )
    assert transfer.kind == "cross_domain_transfer"
    assert transfer.concepts == ["Pump", "Coolant Flow", "Thermal Runaway"]
    assert transfer.document_ids == [1, 2]
    assert transfer.relation == "causes->prevents"
    assert transfer.metadata["bridge_concept"] == "Coolant Flow"
    assert transfer.metadata["source_community"] == "C01"
    assert transfer.metadata["target_community"] == "C02"
    assert transfer.metadata["source_document_id"] == 1
    assert transfer.metadata["target_document_id"] == 2
    assert {evidence.role for evidence in transfer.evidence} == {"source", "target"}
    assert {evidence.document_id for evidence in transfer.evidence} == {1, 2}
    assert all(evidence.quote for evidence in transfer.evidence)
    assert 0.0 < transfer.score <= 1.0
    assert transfer.pattern_id.startswith("cross_domain_transfer:")

    same_domain = detect_cross_domain_transfers(
        fixture.claims,
        profile=profile,
        community_by_node={
            "concept:pump": "C01",
            "concept:coolant flow": "C01",
            "concept:thermal stability": "C01",
            "concept:thermal runaway": "C01",
            "concept:unrelated": "C02",
        },
    )
    assert same_domain == []


def test_detect_patterns_combines_ranks_and_counts_all_kinds() -> None:
    fixture = load_pattern_corpus()
    profile = get_domain_profile("engineering")

    patterns = detect_patterns(
        fixture.concepts,
        fixture.claims,
        profile=profile,
        relevant_concepts=["Pump", "Thermal Runaway"],
        community_by_node=fixture.community_by_node,
    )

    assert PATTERN_VERSION == "pattern-v1"
    assert {pattern.kind for pattern in patterns} == {
        "contradiction",
        "gap",
        "cross_domain_transfer",
    }
    counts = pattern_counts(patterns)
    assert counts["contradiction"] == 1
    assert counts["gap"] >= 1
    assert counts["cross_domain_transfer"] == 1
    assert sum(counts.values()) == len(patterns)
    assert all(pattern.evidence for pattern in patterns)
    assert all(pattern.pattern_id for pattern in patterns)
    scores = [pattern.score for pattern in patterns]
    assert scores == sorted(scores, reverse=True)
    assert len({pattern.pattern_id for pattern in patterns}) == len(patterns)

    capped = detect_patterns(
        fixture.concepts,
        fixture.claims,
        profile=profile,
        relevant_concepts=["Pump", "Thermal Runaway"],
        community_by_node=fixture.community_by_node,
        max_patterns=2,
    )
    assert len(capped) == 2
    assert [pattern.model_dump() for pattern in capped] == [
        pattern.model_dump() for pattern in patterns[:2]
    ]


def test_detect_patterns_handles_empty_corpus() -> None:
    profile = get_domain_profile("engineering")
    assert detect_patterns([], [], profile=profile) == []
    assert pattern_counts([]) == {
        "contradiction": 0,
        "gap": 0,
        "cross_domain_transfer": 0,
    }
    assert detect_contradictions([], profile=profile) == []
    assert detect_gaps([], [], profile=profile) == []
    assert detect_cross_domain_transfers([], profile=profile) == []
