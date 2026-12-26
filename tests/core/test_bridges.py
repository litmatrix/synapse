"""Tests for Stage 3 bridge graph construction, scoring, and persistence."""

from __future__ import annotations

import math
from typing import Any

import networkx as nx
import pytest
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from synapse.core.bridge_paths import BridgePathConstraints
from synapse.core.bridges import (
    PMI_CAP,
    SCORING_VERSION,
    BridgeConstraints,
    BridgeScoringStage,
    build_paper_entity_graph,
    build_stage3_universal_graph,
    build_topic_graph,
    compute_bridge_centrality,
    compute_bridge_metrics,
)
from synapse.db.base import EntityType, MentionSource, PaperSource, RunPaperSide, RunStatus
from synapse.db.engine import session_scope
from synapse.db.models import Run, RunBridge
from synapse.db.repositories import (
    BridgePathRepository,
    BridgeRepository,
    EntityRepository,
    LocalKnowledgeRepository,
    MentionRepository,
    PaperRepository,
    RunRepository,
)
from synapse.domains.base import StoredClaim


def _default_disjointness() -> dict[str, Any]:
    return {
        "direct_cooccurrence_count": 0,
        "direct_ratio": 0.0,
        "overlap_count": 0,
        "status": "disjoint",
        "citation": {"cross_link_count": 0, "error": None},
    }


def _seed_run(
    engine: Engine,
    papers: list[tuple[str, str, list[tuple[str, EntityType, int]]]],
    *,
    disjointness: dict[str, Any] | None = None,
    background: list[tuple[str, list[tuple[str, EntityType, int]]]] | None = None,
    aliases: list[tuple[str, str]] | None = None,
    claims: dict[str, list[StoredClaim]] | None = None,
    scope_key: str = "corpus:testscope",
) -> str:
    with session_scope(engine) as session:
        paper_repo = PaperRepository(session)
        entity_repo = EntityRepository(session)
        mention_repo = MentionRepository(session)
        run_repo = RunRepository(session)
        run = run_repo.create_run("fish oil", "raynaud")
        paper_by_pmid: dict[str, Any] = {}

        for pmid, side, entity_mentions in papers:
            paper = paper_repo.upsert(
                source=PaperSource.PUBMED,
                source_id=pmid,
                pmid=pmid,
                title=f"Paper {pmid}",
                abstract=f"Abstract {pmid}",
            )
            paper_by_pmid[pmid] = paper
            run_repo.add_papers(run.id, [paper.id], RunPaperSide(side))
            for entity_id, entity_type, count in entity_mentions:
                entity_repo.upsert(
                    entity_id=entity_id,
                    name=f"Entity {entity_id}",
                    entity_type=entity_type,
                    source_db="manual",
                )
                mention_repo.upsert_mention(
                    paper_id=paper.id,
                    entity_id=entity_id,
                    source=MentionSource.MANUAL,
                    mention_count=count,
                    sample_text=f"Entity {entity_id}",
                )
        for entity_id, alias in aliases or []:
            entity_repo.add_alias(entity_id, alias, "manual")
        if claims:
            knowledge = LocalKnowledgeRepository(session)
            for pmid, claim_list in claims.items():
                paper = paper_by_pmid[pmid]
                knowledge.replace_claims(
                    paper.id,
                    [claim.model_copy(update={"document_id": paper.id}) for claim in claim_list],
                )
        for pmid, entity_mentions in background or []:
            paper = paper_repo.upsert(
                source=PaperSource.PUBMED,
                source_id=pmid,
                pmid=pmid,
                title=f"Background {pmid}",
                abstract=f"Background abstract {pmid}",
            )
            for entity_id, entity_type, count in entity_mentions:
                entity_repo.upsert(
                    entity_id=entity_id,
                    name=f"Entity {entity_id}",
                    entity_type=entity_type,
                    source_db="manual",
                )
                mention_repo.upsert_mention(
                    paper_id=paper.id,
                    entity_id=entity_id,
                    source=MentionSource.MANUAL,
                    mention_count=count,
                    sample_text=f"Entity {entity_id}",
                )

        pmids_a = [pmid for pmid, side, _ in papers if side == "A"]
        pmids_c = [pmid for pmid, side, _ in papers if side == "C"]
        run_repo.set_manifest(
            run.id,
            {
                "stage": "retrieval",
                "corpus": {
                    "scope_key": scope_key,
                    "pmids_a": pmids_a,
                    "pmids_c": pmids_c,
                },
                "disjointness": disjointness or _default_disjointness(),
                "entity_extraction": {"status": "completed"},
            },
        )
        run_repo.update_status(run.id, RunStatus.RUNNING)
        run_repo.update_status(run.id, RunStatus.COMPLETED)
        return run.id


def _metrics(**overrides: Any) -> Any:
    params: dict[str, Any] = {
        "a_count": 5,
        "c_count": 5,
        "total_a": 10,
        "total_c": 10,
        "background_df": 2,
        "background_papers": 100,
        "centrality": 0.5,
        "constraints": BridgeConstraints(),
    }
    params.update(overrides)
    return compute_bridge_metrics(**params)


def test_compute_bridge_metrics_formula() -> None:
    metrics = _metrics()

    assert metrics.freq_a == pytest.approx(0.5)
    assert metrics.freq_c == pytest.approx(0.5)
    assert metrics.freq_geom == pytest.approx(0.5)
    assert metrics.pmi_a == pytest.approx(math.log(25.0))
    assert metrics.pmi_c == pytest.approx(math.log(25.0))
    assert metrics.pmi_component == pytest.approx(math.log(25.0))
    assert metrics.ubiquity == pytest.approx(0.02)
    assert metrics.specificity_penalty == pytest.approx(1.0 / 1.02)
    expected_score = 0.5 * (1.0 + math.log(25.0)) * (1.0 + 0.5) ** 0.5 * (1.0 / 1.02)
    assert metrics.score == pytest.approx(expected_score)


def test_specificity_penalty_penalizes_ubiquitous_entities() -> None:
    rare = _metrics(background_df=2, background_papers=100)
    hub = _metrics(background_df=50, background_papers=100)

    assert hub.specificity_penalty < rare.specificity_penalty
    assert hub.score < rare.score


def test_score_components_increase_score() -> None:
    base = _metrics(centrality=0.0)
    higher_centrality = _metrics(centrality=1.0)
    assert higher_centrality.score > base.score

    weak_pmi = _metrics(background_df=10, background_papers=100)
    strong_pmi = _metrics(background_df=1, background_papers=100)
    assert strong_pmi.score > weak_pmi.score

    low_freq = _metrics(a_count=1, c_count=1)
    high_freq = _metrics(a_count=9, c_count=9)
    assert high_freq.freq_geom > low_freq.freq_geom
    assert high_freq.score > low_freq.score


def test_pmi_is_clamped_and_zero_background_handled() -> None:
    huge_pmi = _metrics(
        a_count=10,
        c_count=10,
        total_a=10,
        total_c=10,
        background_df=1,
        background_papers=100_000,
    )
    assert huge_pmi.pmi_component == PMI_CAP

    no_background = _metrics(background_df=0, background_papers=0)
    assert no_background.pmi_component == 0.0
    assert no_background.specificity_penalty == 1.0

    zero_corpus = _metrics(total_a=0, total_c=0)
    assert zero_corpus.freq_geom == 0.0
    assert zero_corpus.score == 0.0


def test_constraints_validation() -> None:
    with pytest.raises(ValidationError):
        BridgeConstraints(top_k=0)
    with pytest.raises(ValidationError):
        BridgeConstraints(max_candidates=0)
    with pytest.raises(ValidationError):
        BridgeConstraints(min_support_a=0)
    with pytest.raises(ValidationError):
        BridgeConstraints(freq_weight=-1)
    with pytest.raises(ValidationError):
        BridgeConstraints(pmi_weight=-0.1)
    with pytest.raises(ValidationError):
        BridgeConstraints(centrality_weight=-1)
    with pytest.raises(ValidationError):
        BridgeConstraints(specificity_lambda=-0.1)

    constraints = BridgeConstraints()
    assert constraints.top_k == 20
    assert constraints.max_candidates == 300
    assert constraints.centrality_weight == pytest.approx(0.5)
    assert constraints.allowed_entity_types == frozenset(
        {
            EntityType.GENE,
            EntityType.CHEMICAL,
            EntityType.DISEASE,
            EntityType.PATHWAY,
        }
    )


def test_build_topic_graph_is_bipartite_with_weights() -> None:
    graph = build_topic_graph(
        {"MESH:D2": (1, 1), "MESH:D1": (2, 4)},
        total_a=10,
        total_c=20,
    )

    assert nx.is_bipartite(graph)
    assert list(graph.nodes()) == ["A", "C", "MESH:D1", "MESH:D2"]
    assert graph.nodes["A"]["bipartite"] == 0
    assert graph.nodes["MESH:D1"]["bipartite"] == 1
    assert graph.edges["A", "MESH:D1"]["weight"] == pytest.approx(0.2)
    assert graph.edges["A", "MESH:D1"]["paper_count"] == 2
    assert graph.edges["C", "MESH:D1"]["weight"] == pytest.approx(0.2)
    assert graph.edges["A", "MESH:D2"]["weight"] == pytest.approx(0.1)
    assert graph.edges["C", "MESH:D2"]["weight"] == pytest.approx(0.05)


def test_paper_entity_graph_and_centrality_ordering() -> None:
    mentions = [
        (1, "A", "MESH:B1"),
        (2, "A", "MESH:B1"),
        (3, "C", "MESH:B1"),
        (4, "C", "MESH:B1"),
        (1, "A", "MESH:B2"),
        (3, "C", "MESH:B2"),
        (2, "A", "MESH:B3"),
    ]
    graph = build_paper_entity_graph(mentions)

    assert nx.is_bipartite(graph)
    centrality = compute_bridge_centrality(mentions)
    assert centrality["MESH:B1"] > centrality["MESH:B2"] > 0.0
    assert centrality["MESH:B3"] == 0.0
    assert all(0.0 <= value <= 1.0 for value in centrality.values())
    assert compute_bridge_centrality(mentions) == centrality

    with pytest.raises(ValueError):
        build_paper_entity_graph([(1, "X", "MESH:B1")])
    with pytest.raises(ValueError):
        build_paper_entity_graph([(1, "A", "MESH:B1"), (1, "C", "MESH:B1")])


def test_centrality_without_both_sides_is_empty() -> None:
    assert compute_bridge_centrality([(1, "A", "MESH:B1")]) == {}
    assert compute_bridge_centrality([]) == {}


def test_stage_ranks_candidates_and_persists(engine: Engine) -> None:
    run_id = _seed_run(
        engine,
        [
            (
                "101",
                "A",
                [("MESH:B1", EntityType.CHEMICAL, 2), ("MESH:B2", EntityType.DISEASE, 1)],
            ),
            ("102", "A", [("MESH:B1", EntityType.CHEMICAL, 1)]),
            (
                "201",
                "C",
                [("MESH:B1", EntityType.CHEMICAL, 1), ("MESH:B2", EntityType.DISEASE, 1)],
            ),
            ("202", "C", [("MESH:B1", EntityType.CHEMICAL, 1)]),
            ("103", "A", [("MESH:B3", EntityType.GENE, 1)]),
            ("203", "C", [("MESH:B4", EntityType.PROTEIN, 1)]),
        ],
    )
    stage = BridgeScoringStage(engine=engine)

    result = stage.run(run_id)

    assert [bridge.entity_id for bridge in result.bridges] == ["MESH:B1", "MESH:B2"]
    assert [bridge.rank for bridge in result.bridges] == [1, 2]
    assert result.bridges[0].score > result.bridges[1].score > 0
    assert all(bridge.novelty_flag is True for bridge in result.bridges)
    first = result.bridges[0]
    assert first.paper_count_a == 2
    assert first.paper_count_c == 2
    assert first.details is not None
    assert first.details["pmids_a"] == ["101", "102"]
    assert first.details["pmids_c"] == ["201", "202"]
    assert first.details["mention_count_a"] == 3
    assert first.details["mention_count_c"] == 2
    assert first.details["entity_type"] == "CHEMICAL"
    assert first.details["scoring_version"] == SCORING_VERSION
    assert first.details["background_papers"] == 6
    assert first.details["global_df"] == 4

    assert result.stage_manifest["status"] == "completed"
    assert result.stage_manifest["scoring_version"] == SCORING_VERSION
    assert result.stage_manifest["counts"] == {
        "candidates_total": 2,
        "candidates_scored": 2,
        "candidates_truncated": False,
        "bridges_stored": 2,
    }
    assert result.stage_manifest["corpus"] == {
        "scope_key": "corpus:testscope",
        "papers_a": 3,
        "papers_c": 3,
        "papers_total": 6,
        "background_papers": 6,
    }
    assert result.stage_manifest["novelty"]["novelty_flag"] is True
    assert result.stage_manifest["novelty"]["strictly_novel"] is True
    assert result.stage_manifest["novelty"]["citation_novel"] is True
    assert result.stage_manifest["query_entity_ids_excluded"] == []

    with session_scope(engine) as session:
        ranked = BridgeRepository(session).list_ranked(run_id)
        assert [row.entity_id for row in ranked] == ["MESH:B1", "MESH:B2"]
        assert [row.rank for row in ranked] == [1, 2]
        assert ranked[0].score == pytest.approx(result.bridges[0].score)
        run = session.get(Run, run_id)
        assert run is not None
        assert run.status is RunStatus.COMPLETED
        assert run.manifest["stage"] == "retrieval"
        assert run.manifest["entity_extraction"]["status"] == "completed"
        assert run.manifest["bridge_scoring"] == result.stage_manifest

    second = stage.run(run_id)
    assert second.stage_manifest["counts"] == result.stage_manifest["counts"]
    assert [
        (bridge.entity_id, bridge.rank, bridge.score, bridge.details) for bridge in second.bridges
    ] == [
        (bridge.entity_id, bridge.rank, bridge.score, bridge.details) for bridge in result.bridges
    ]
    with session_scope(engine) as session:
        assert session.scalar(select(func.count()).select_from(RunBridge)) == 2


def test_top_k_and_candidate_truncation(engine: Engine) -> None:
    run_id = _seed_run(
        engine,
        [
            (
                "101",
                "A",
                [
                    ("MESH:B1", EntityType.CHEMICAL, 1),
                    ("MESH:B2", EntityType.CHEMICAL, 1),
                    ("MESH:B3", EntityType.CHEMICAL, 1),
                ],
            ),
            (
                "102",
                "A",
                [("MESH:B1", EntityType.CHEMICAL, 1), ("MESH:B2", EntityType.CHEMICAL, 1)],
            ),
            ("103", "A", [("MESH:B1", EntityType.CHEMICAL, 1)]),
            (
                "201",
                "C",
                [
                    ("MESH:B1", EntityType.CHEMICAL, 1),
                    ("MESH:B2", EntityType.CHEMICAL, 1),
                    ("MESH:B3", EntityType.CHEMICAL, 1),
                ],
            ),
        ],
    )
    stage = BridgeScoringStage(engine=engine)

    result = stage.run(
        run_id,
        constraints=BridgeConstraints(top_k=1, max_candidates=2),
    )

    counts = result.stage_manifest["counts"]
    assert counts["candidates_total"] == 3
    assert counts["candidates_scored"] == 2
    assert counts["candidates_truncated"] is True
    assert counts["bridges_stored"] == 1
    assert [bridge.entity_id for bridge in result.bridges] == ["MESH:B1"]
    assert result.bridges[0].rank == 1
    with session_scope(engine) as session:
        stored = BridgeRepository(session).list_ranked(run_id)
        assert [row.entity_id for row in stored] == ["MESH:B1"]


def test_novelty_flags_reflect_direct_and_citation_links(engine: Engine) -> None:
    direct_links = _default_disjointness()
    direct_links.update(
        {
            "direct_cooccurrence_count": 3,
            "direct_ratio": 0.5,
            "overlap_count": 1,
            "status": "connected",
            "citation": {"cross_link_count": 2, "error": None},
        }
    )
    run_id = _seed_run(
        engine,
        [
            ("101", "A", [("MESH:B1", EntityType.CHEMICAL, 1)]),
            ("201", "C", [("MESH:B1", EntityType.CHEMICAL, 1)]),
        ],
        disjointness=direct_links,
    )
    result = BridgeScoringStage(engine=engine).run(run_id)

    novelty = result.stage_manifest["novelty"]
    assert novelty["direct_cooccurrence_count"] == 3
    assert novelty["citation_cross_link_count"] == 2
    assert novelty["strictly_novel"] is False
    assert novelty["citation_novel"] is False
    assert novelty["novelty_flag"] is False
    assert all(bridge.novelty_flag is False for bridge in result.bridges)

    citation_error = _default_disjointness()
    citation_error["citation"] = {"cross_link_count": 0, "error": "timeout"}
    error_run_id = _seed_run(
        engine,
        [
            ("111", "A", [("MESH:C1", EntityType.CHEMICAL, 1)]),
            ("211", "C", [("MESH:C1", EntityType.CHEMICAL, 1)]),
        ],
        disjointness=citation_error,
        scope_key="corpus:citerror",
    )
    error_result = BridgeScoringStage(engine=engine).run(error_run_id)
    error_novelty = error_result.stage_manifest["novelty"]
    assert error_novelty["strictly_novel"] is True
    assert error_novelty["citation_novel"] is False
    assert error_novelty["novelty_flag"] is False
    assert error_novelty["citation_error"] == "timeout"


def test_query_entity_excluded_and_background_mentions_counted(engine: Engine) -> None:
    run_id = _seed_run(
        engine,
        [
            (
                "101",
                "A",
                [
                    ("MESH:A0", EntityType.CHEMICAL, 1),
                    ("MESH:B1", EntityType.CHEMICAL, 1),
                ],
            ),
            (
                "201",
                "C",
                [
                    ("MESH:A0", EntityType.CHEMICAL, 1),
                    ("MESH:B1", EntityType.CHEMICAL, 1),
                ],
            ),
        ],
        aliases=[("MESH:A0", "fish oil")],
        background=[
            ("901", [("MESH:B1", EntityType.CHEMICAL, 3)]),
            ("902", [("MESH:Z1", EntityType.CHEMICAL, 1)]),
        ],
    )

    result = BridgeScoringStage(engine=engine).run(run_id)

    assert result.stage_manifest["query_entity_ids_excluded"] == ["MESH:A0"]
    assert [bridge.entity_id for bridge in result.bridges] == ["MESH:B1"]
    assert result.stage_manifest["corpus"]["background_papers"] == 4
    details = result.bridges[0].details
    assert details is not None
    assert details["global_df"] == 3
    assert details["background_papers"] == 4
    assert details["specificity_penalty"] == pytest.approx(1.0 / (1.0 + 0.75))


def test_stage_handles_no_candidates(engine: Engine) -> None:
    run_id = _seed_run(
        engine,
        [
            ("101", "A", [("UniProt:P1", EntityType.PROTEIN, 1)]),
            ("201", "C", [("UniProt:P1", EntityType.PROTEIN, 1)]),
        ],
    )

    result = BridgeScoringStage(engine=engine).run(run_id)

    assert result.bridges == []
    assert result.stage_manifest["counts"]["bridges_stored"] == 0
    assert result.stage_manifest["status"] == "completed"
    with session_scope(engine) as session:
        assert BridgeRepository(session).list_ranked(run_id) == []


def test_stage_validates_run_and_manifest(engine: Engine) -> None:
    stage = BridgeScoringStage(engine=engine)
    with pytest.raises(LookupError):
        stage.run("missing-run")

    with session_scope(engine) as session:
        run = RunRepository(session).create_run("fish oil", "raynaud")
        no_manifest_id = run.id
    with pytest.raises(ValueError):
        stage.run(no_manifest_id)

    no_extraction_id = _seed_run(
        engine,
        [
            ("101", "A", [("MESH:B1", EntityType.CHEMICAL, 1)]),
            ("201", "C", [("MESH:B1", EntityType.CHEMICAL, 1)]),
        ],
    )
    with session_scope(engine) as session:
        repo = RunRepository(session)
        run = repo.get(no_extraction_id)
        assert run is not None
        manifest = dict(run.manifest)
        manifest.pop("entity_extraction")
        repo.set_manifest(no_extraction_id, manifest)
    with pytest.raises(ValueError):
        stage.run(no_extraction_id)


def test_failure_records_stage_error(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    run_id = _seed_run(
        engine,
        [
            ("101", "A", [("MESH:B1", EntityType.CHEMICAL, 1)]),
            ("201", "C", [("MESH:B1", EntityType.CHEMICAL, 1)]),
        ],
    )

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("bridge db broke")

    monkeypatch.setattr(BridgeRepository, "replace_bridges", _boom)
    with pytest.raises(RuntimeError, match="bridge db broke"):
        BridgeScoringStage(engine=engine).run(run_id)

    with session_scope(engine) as session:
        run = session.get(Run, run_id)
        assert run is not None
        assert run.manifest["stage"] == "retrieval"
        assert run.manifest["entity_extraction"]["status"] == "completed"
        bridge_manifest = run.manifest["bridge_scoring"]
        assert bridge_manifest["status"] == "failed"
        assert "bridge db broke" in bridge_manifest["error"]
        assert session.scalar(select(func.count()).select_from(RunBridge)) == 0


def _stored_claim(
    subject: str,
    predicate: str,
    obj: str,
    *,
    confidence: float = 0.9,
) -> StoredClaim:
    return StoredClaim(
        document_id=1,
        subject=subject,
        predicate=predicate,
        object=obj,
        subject_normalized=" ".join(subject.split()).casefold(),
        object_normalized=" ".join(obj.split()).casefold(),
        confidence=confidence,
        chunk_index=0,
        evidence_quote=f"{subject} {predicate} {obj}.",
        claim_key=f"{subject.casefold()}|{predicate}|{obj.casefold()}",
    )


def test_stage_builds_and_persists_universal_bridge_paths(engine: Engine) -> None:
    run_id = _seed_run(
        engine,
        [
            (
                "101",
                "A",
                [
                    ("MESH:A0", EntityType.CHEMICAL, 1),
                    ("MESH:B1", EntityType.CHEMICAL, 1),
                ],
            ),
            (
                "102",
                "A",
                [
                    ("MESH:B1", EntityType.CHEMICAL, 1),
                    ("MESH:B2", EntityType.CHEMICAL, 1),
                ],
            ),
            (
                "201",
                "C",
                [
                    ("MESH:B1", EntityType.CHEMICAL, 1),
                    ("MESH:C0", EntityType.DISEASE, 1),
                ],
            ),
            (
                "202",
                "C",
                [
                    ("MESH:B2", EntityType.CHEMICAL, 1),
                    ("MESH:C0", EntityType.DISEASE, 1),
                ],
            ),
        ],
        aliases=[
            ("MESH:A0", "fish oil"),
            ("MESH:C0", "raynaud"),
            ("MESH:B1", "bridge molecule"),
        ],
        claims={
            "101": [_stored_claim("fish oil", "affects", "bridge molecule")],
            "201": [_stored_claim("bridge molecule", "inhibits", "raynaud")],
        },
    )

    result = BridgeScoringStage(engine=engine).run(run_id)

    path_manifest = result.stage_manifest["bridge_paths"]
    assert path_manifest["anchors"] == {
        "source": ["MESH:A0"],
        "target": ["MESH:C0"],
    }
    assert path_manifest["counts"]["paths_stored"] == len(result.paths)
    assert path_manifest["counts"]["communities"] >= 1
    assert path_manifest["truncated"] is False
    assert path_manifest["truncation_reasons"] == []
    assert len(path_manifest["paths"]) == len(result.paths)
    assert result.paths
    top = result.paths[0]
    assert top.rank == 1
    assert top.nodes[0] == "MESH:A0"
    assert top.nodes[-1] == "MESH:C0"
    assert top.labels[0] == "Entity MESH:A0"
    assert top.supporting_pmids
    assert "101" in top.supporting_pmids
    assert "201" in top.supporting_pmids
    assert top.supporting_claims
    assert top.score_components["edge_support"] > 0.0
    assert [step.source for step in top.steps] == top.nodes[:-1]
    two_hop = next(path for path in result.paths if path.nodes == ["MESH:A0", "MESH:B1", "MESH:C0"])
    assert two_hop.hops == 2

    with session_scope(engine) as session:
        stored = BridgePathRepository(session).get_paths(run_id)
        assert [path.model_dump() for path in stored] == [
            path.model_dump() for path in result.paths
        ]
        assert BridgePathRepository(session).count_paths(run_id) == len(result.paths)

    custom = BridgeScoringStage(engine=engine).run(
        run_id,
        path_constraints=BridgePathConstraints(max_hops=2, max_paths=2),
    )
    assert custom.stage_manifest["bridge_paths"]["constraints"]["max_hops"] == 2
    assert len(custom.paths) <= 2
    assert all(path.hops <= 2 for path in custom.paths)
    assert any(path.nodes == ["MESH:A0", "MESH:B1", "MESH:C0"] for path in custom.paths)
    with session_scope(engine) as session:
        assert BridgePathRepository(session).count_paths(run_id) == len(custom.paths)


def test_build_stage3_graph_maps_claims_to_entities_or_concept_nodes() -> None:
    claim = _stored_claim("Unknown Thing", "causes", "Bridge Molecule", confidence=0.8)
    universal, sources, targets, truncated = build_stage3_universal_graph(
        paper_mentions={
            1: {"E:A": 1, "E:B": 2},
            2: {"E:B": 1, "E:C": 1},
        },
        pmid_by_paper_id={1: "101", 2: "201"},
        side_by_paper={1: "A", 2: "C"},
        entity_names={
            "E:A": "Fish Oil",
            "E:B": "Bridge Molecule",
            "E:C": "Raynaud",
        },
        entity_types={
            "E:A": EntityType.CHEMICAL,
            "E:B": EntityType.CHEMICAL,
            "E:C": EntityType.DISEASE,
        },
        selected_ids=["E:B"],
        query_entity_ids_a=["E:A"],
        query_entity_ids_c=["E:C"],
        claims=[claim],
        resolve_entity_ids=lambda name: ["E:B"] if name == "Bridge Molecule" else [],
        constraints=BridgePathConstraints(),
    )

    assert sources == ["E:A"]
    assert targets == ["E:C"]
    assert truncated == []
    assert universal.has_node("concept:unknown thing")
    assert universal.graph.nodes["concept:unknown thing"]["kind"] == "concept"
    assert universal.graph.nodes["E:B"]["supporting_pmids"] == ["101", "201"]
    assert universal.graph.has_edge("E:A", "E:B")
    assert universal.graph["E:A"]["E:B"]["kind"] == "co_mention"
    claim_edge = universal.graph["concept:unknown thing"]["E:B"]
    assert claim_edge["kind"] == "claim"
    assert claim_edge["supporting_pmids"] == ["101"]
    assert claim_edge["supporting_claims"] == [claim.claim_key]
    assert claim_edge["evidence"] == [claim.evidence_quote]
    assert claim_edge["weight"] == pytest.approx(1.8)
