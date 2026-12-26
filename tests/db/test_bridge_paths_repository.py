"""Tests for run-scoped bridge path persistence."""

from __future__ import annotations

import pytest
from sqlalchemy.engine import Engine

from synapse.core.bridge_paths import (
    BridgePath,
    BridgePathConstraints,
    BridgePathStep,
    compute_bridge_path_hash,
)
from synapse.db.engine import session_scope
from synapse.db.repositories import BridgePathRepository, RunRepository


def _path(nodes: list[str], *, score: float = 0.75, rank: int = 1) -> BridgePath:
    return BridgePath(
        path_hash=compute_bridge_path_hash(nodes),
        path_kind="direct" if len(nodes) == 2 else "multi_hop",
        rank=rank,
        nodes=nodes,
        labels=[f"Label {node}" for node in nodes],
        community_ids=["C01" for _ in nodes],
        crosses_communities=False,
        hops=len(nodes) - 1,
        score=score,
        score_components={"edge_support": 0.9, "evidence_coverage": 1.0},
        source_anchors=[nodes[0]],
        target_anchors=[nodes[-1]],
        steps=[
            BridgePathStep(
                source=nodes[index],
                target=nodes[index + 1],
                kind="claim",
                weight=1.5,
                evidence=[f"evidence-{index}"],
            )
            for index in range(len(nodes) - 1)
        ],
        supporting_pmids=["101"],
        supporting_documents=["1"],
        supporting_claims=["claim-1"],
        supporting_evidence=["A claims B."],
    )


def test_bridge_path_repository_replaces_and_roundtrips(engine: Engine) -> None:
    with session_scope(engine) as session:
        run = RunRepository(session).create_run("fish oil", "raynaud")
        run_id = run.id
        repo = BridgePathRepository(session)
        first = _path(["a", "b"], rank=1)
        duplicate = _path(["a", "b"], rank=1)
        second = _path(["a", "b", "c"], score=0.5, rank=2)

        stored = repo.replace_paths(run_id, [second, first, duplicate])
        assert [path.path_hash for path in stored] == [
            first.path_hash,
            second.path_hash,
        ]
        assert repo.count_paths(run_id) == 2
        assert repo.get_paths(run_id, limit=1)[0].rank == 1

        replaced = repo.replace_paths(run_id, [first])
        assert len(replaced) == 1
        assert replaced[0].model_dump() == first.model_dump()
        assert repo.count_paths(run_id) == 1

        repo.replace_paths(run_id, [])
        assert repo.get_paths(run_id) == []


def test_bridge_path_repository_requires_existing_run(engine: Engine) -> None:
    with session_scope(engine) as session:
        repo = BridgePathRepository(session)
        with pytest.raises(LookupError):
            repo.replace_paths("missing-run", [])


def test_bridge_path_constraints_defaults() -> None:
    constraints = BridgePathConstraints()
    assert constraints.max_hops == 3
    assert constraints.max_paths == 50
    assert constraints.max_paths_per_source == 5
    assert constraints.max_frontier == 200
    assert constraints.max_nodes == 300
    assert constraints.max_edges == 2000
    assert constraints.edge_support_weight == pytest.approx(0.35)
    assert constraints.community_weight == pytest.approx(0.20)
