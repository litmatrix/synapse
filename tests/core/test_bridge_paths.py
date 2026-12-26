"""Tests for bounded bridge path search, scoring, and models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from synapse.core.bridge_paths import (
    BridgePathConstraints,
    compute_bridge_path_hash,
    find_bridge_paths,
)
from synapse.core.universal_graph import UniversalGraph


def _graph() -> UniversalGraph:
    universal = UniversalGraph()
    universal.add_node("a", kind="entity", label="Anchor A", supporting_pmids=["101"])
    universal.add_node("b", kind="concept", label="Middle B")
    universal.add_node("c", kind="entity", label="Anchor C", supporting_pmids=["201"])
    universal.add_node("d", kind="concept", label="Detour D")
    universal.add_edge(
        "a",
        "b",
        kind="claim",
        weight=1.8,
        supporting_pmids=["101"],
        supporting_claims=["claim-1"],
        evidence=["A affects B."],
    )
    universal.add_edge(
        "b",
        "c",
        kind="co_mention",
        weight=1.0,
        supporting_pmids=["201"],
    )
    universal.add_edge(
        "a",
        "d",
        kind="co_mention",
        weight=1.0,
        supporting_pmids=["301"],
    )
    universal.add_edge(
        "d",
        "c",
        kind="claim",
        weight=1.2,
        supporting_pmids=["301"],
        evidence=["D affects C."],
    )
    return universal


def test_bridge_path_constraints_validate_bounds_and_weights() -> None:
    with pytest.raises(ValidationError):
        BridgePathConstraints(max_hops=0)
    with pytest.raises(ValidationError):
        BridgePathConstraints(max_hops=7)
    with pytest.raises(ValidationError):
        BridgePathConstraints(max_paths=0)
    with pytest.raises(ValidationError):
        BridgePathConstraints(
            edge_support_weight=0.0,
            evidence_weight=0.0,
            community_weight=0.0,
            specificity_weight=0.0,
            brevity_weight=0.0,
        )


def test_find_bridge_paths_ranks_direct_and_multi_hop_paths_with_provenance() -> None:
    universal = _graph()
    constraints = BridgePathConstraints(max_hops=2, max_paths=10)

    result = find_bridge_paths(
        universal,
        source_nodes=["a"],
        target_nodes=["c"],
        constraints=constraints,
    )

    assert len(result.communities) >= 2
    assert [(path.rank, path.hops, path.path_kind) for path in result.paths] == [
        (1, 2, "multi_hop"),
        (2, 2, "multi_hop"),
    ]
    first = result.paths[0]
    assert first.nodes == ["a", "b", "c"]
    assert first.score == pytest.approx(result.paths[1].score)
    assert 0.0 < first.score < 1.0
    assert set(first.score_components) >= {
        "edge_support",
        "evidence_coverage",
        "community_crossing",
        "specificity",
        "brevity",
    }
    assert set(first.community_ids) == {cid for cid in first.community_ids if cid}
    assert len(first.community_ids) == len(first.nodes)
    assert first.supporting_pmids == ["101", "201"]
    assert first.supporting_claims == ["claim-1"]
    assert first.supporting_evidence
    assert [step.source for step in first.steps] == first.nodes[:-1]

    repeated = find_bridge_paths(
        universal,
        source_nodes=["a"],
        target_nodes=["c"],
        constraints=constraints,
    )
    assert [path.model_dump() for path in repeated.paths] == [
        path.model_dump() for path in result.paths
    ]

    bounded = find_bridge_paths(
        universal,
        source_nodes=["a"],
        target_nodes=["c"],
        constraints=BridgePathConstraints(max_hops=1),
    )
    assert bounded.paths == []
    assert bounded.communities == result.communities


def test_find_bridge_paths_symmetric_dedupes_and_caps_per_source() -> None:
    universal = UniversalGraph()
    universal.add_edge("a", "b", kind="claim", weight=1.0, supporting_pmids=["1"])
    universal.add_edge("b", "c", kind="claim", weight=1.0, supporting_pmids=["2"])

    symmetric = find_bridge_paths(
        universal,
        source_nodes=["a", "b"],
        target_nodes=["a", "b"],
        constraints=BridgePathConstraints(max_hops=1),
        symmetric=True,
    )
    assert len(symmetric.paths) == 1
    assert symmetric.paths[0].nodes in (["a", "b"], ["b", "a"])
    assert symmetric.paths[0].path_hash == compute_bridge_path_hash(min(("a", "b"), ("b", "a")))

    star = UniversalGraph()
    star.add_node("s", kind="entity")
    for target in ("t1", "t2", "t3"):
        star.add_node(target, kind="entity")
        star.add_edge("s", target, kind="claim", weight=1.0, supporting_pmids=[target])
    capped = find_bridge_paths(
        star,
        source_nodes=["s"],
        target_nodes=["t1", "t2", "t3"],
        constraints=BridgePathConstraints(max_hops=1, max_paths_per_source=1),
    )
    assert len(capped.paths) == 1
    assert capped.truncated is True
    assert "max_paths_per_source" in capped.truncation_reasons


def test_find_bridge_paths_records_bounds_and_missing_anchors() -> None:
    universal = UniversalGraph()
    universal.add_node("s", kind="entity")
    for index in range(5):
        mid = f"m{index}"
        universal.add_node(mid, kind="entity")
        universal.add_edge("s", mid, kind="claim", weight=1.0, supporting_pmids=[str(index)])
    universal.add_edge("m0", "t", kind="claim", weight=1.0, supporting_pmids=["9"])
    universal.add_node("t", kind="entity")

    result = find_bridge_paths(
        universal,
        source_nodes=["s"],
        target_nodes=["t"],
        constraints=BridgePathConstraints(max_hops=2, max_nodes=3),
    )
    assert result.truncated is True
    assert "max_nodes" in result.truncation_reasons

    empty = find_bridge_paths(
        universal,
        source_nodes=["missing"],
        target_nodes=["t"],
    )
    assert empty.paths == []
    assert empty.communities == result.communities

    filtered = find_bridge_paths(
        universal,
        source_nodes=["s"],
        target_nodes=["t"],
        constraints=BridgePathConstraints(max_hops=2, min_score=1.0),
    )
    assert filtered.paths == []


def test_bridge_path_hash_is_order_sensitive_and_deterministic() -> None:
    left = compute_bridge_path_hash(["a", "b", "c"])
    right = compute_bridge_path_hash(["c", "b", "a"])
    assert left == compute_bridge_path_hash(["a", "b", "c"])
    assert len(left) == 64
    assert left != right


def test_bridge_path_scoring_rewards_evidence_and_crossing() -> None:
    universal = _graph()
    result = find_bridge_paths(
        universal,
        source_nodes=["a"],
        target_nodes=["c"],
        constraints=BridgePathConstraints(max_hops=2),
    )
    best = result.paths[0]
    assert best.score_components["evidence_coverage"] > 0.5
    assert best.score_components["community_crossing"] >= 0.0
    assert best.score_components["specificity"] > 0.0
    assert best.score_components["brevity"] == pytest.approx(0.5)
    for path in result.paths:
        assert 0.0 <= path.score <= 1.0
        assert path.score_components["edge_support"] > 0.0
        assert isinstance(path.score_components, dict)
