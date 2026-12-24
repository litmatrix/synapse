"""Tests for persisted citation edges and discovery paths."""

from __future__ import annotations

from sqlalchemy.orm import Session

from synapse.core.citation_chase import CitationEdge, CitationStep, DiscoveryPath, compute_path_hash
from synapse.db.models import CitationEdge as CitationEdgeRow
from synapse.db.models import DiscoveryPath as DiscoveryPathRow
from synapse.db.repositories import CitationRepository, RunRepository


def _path(
    root: str,
    target: str,
    *,
    side: str = "A",
    path_kind: str = "expansion",
    direction: str = "references",
) -> DiscoveryPath:
    citing = root if direction == "references" else target
    cited = target if direction == "references" else root
    step = CitationStep(
        from_pmid=root,
        to_pmid=target,
        direction=direction,  # type: ignore[arg-type]
        citing_pmid=citing,
        cited_pmid=cited,
    )
    nodes = [root, target]
    return DiscoveryPath(
        path_kind=path_kind,  # type: ignore[arg-type]
        side=side,  # type: ignore[arg-type]
        root_pmid=root,
        target_pmid=target,
        depth=1,
        nodes=nodes,
        steps=[step],
        path_hash=compute_path_hash(
            path_kind=path_kind,
            side=side,
            root_pmid=root,
            nodes=nodes,
            directions=[direction],
        ),
    )


def test_replace_and_query_citation_graph(session: Session, run_repo: RunRepository) -> None:
    run = run_repo.create_run("fish oil", "raynaud")
    repo = CitationRepository(session)
    edges = [
        CitationEdge(
            citing_pmid="101",
            cited_pmid="201",
            discovered_via="references",
            queried_pmid="101",
            first_hop=1,
            first_root_pmid="101",
            record_metadata={"title": "Paper 201"},
        ),
        CitationEdge(
            citing_pmid="201",
            cited_pmid="301",
            discovered_via="citations",
            queried_pmid="201",
            first_hop=2,
            first_root_pmid="101",
        ),
    ]
    paths = [
        _path("101", "201"),
        _path("101", "301", path_kind="cross_corpus", direction="citations"),
    ]

    repo.replace_run_graph(run.id, edges, paths)
    session.commit()

    stored_edges = repo.get_edges(run.id)
    assert [(edge.citing_pmid, edge.cited_pmid) for edge in stored_edges] == [
        ("101", "201"),
        ("201", "301"),
    ]
    assert stored_edges[0].discovered_via == "references"
    assert stored_edges[0].record_metadata == {"title": "Paper 201"}
    assert [edge.cited_pmid for edge in repo.get_edges(run.id, citing_pmid="101")] == ["201"]
    assert [edge.citing_pmid for edge in repo.get_edges(run.id, cited_pmid="301")] == ["201"]

    stored_paths = repo.get_paths(run.id)
    assert [(path.path_kind, path.root_pmid, path.target_pmid) for path in stored_paths] == [
        ("cross_corpus", "101", "301"),
        ("expansion", "101", "201"),
    ]
    assert stored_paths[1].steps[0].direction == "references"
    assert [path.target_pmid for path in repo.get_paths(run.id, path_kind="expansion")] == ["201"]
    assert [path.target_pmid for path in repo.get_paths(run.id, side="A", limit=1)] == ["301"]
    assert repo.count_edges(run.id) == 2
    assert repo.count_paths(run.id) == 2
    assert repo.count_paths(run.id, path_kind="cross_corpus") == 1

    cross = repo.get_cross_side_edges(run.id, ["101", "201"], ["201", "301"])
    assert [(edge.citing_pmid, edge.cited_pmid) for edge in cross] == [
        ("101", "201"),
        ("201", "301"),
    ]
    assert repo.get_cross_side_edges(run.id, [], ["201"]) == []
    assert repo.get_cross_side_edges(run.id, ["999"], ["201"]) == []


def test_replace_run_graph_is_idempotent_and_deduplicates_inputs(
    session: Session, run_repo: RunRepository
) -> None:
    run = run_repo.create_run("fish oil", "raynaud")
    repo = CitationRepository(session)
    edge = CitationEdge(
        citing_pmid="101",
        cited_pmid="201",
        discovered_via="references",
        queried_pmid="101",
        first_hop=1,
        first_root_pmid="101",
    )
    path = _path("101", "201")

    repo.replace_run_graph(run.id, [edge, edge], [path, path])
    repo.replace_run_graph(run.id, [edge], [path])
    session.flush()

    assert session.query(CitationEdgeRow).filter_by(run_id=run.id).count() == 1
    assert session.query(DiscoveryPathRow).filter_by(run_id=run.id).count() == 1

    repo.replace_run_graph(run.id, [], [])
    session.flush()
    assert repo.get_edges(run.id) == []
    assert repo.get_paths(run.id) == []
