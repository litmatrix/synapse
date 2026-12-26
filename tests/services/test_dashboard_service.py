"""Tests for the Streamlit-free dashboard application service."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.engine import Engine

from synapse.config import Settings
from synapse.core.bridge_paths import (
    BridgePath,
    BridgePathStep,
    compute_bridge_path_hash,
)
from synapse.core.citation_chase import (
    CitationEdge,
    CitationStep,
    DiscoveryPath,
    compute_path_hash,
)
from synapse.core.dossier import Dossier
from synapse.core.similar_work import SimilarWorkCandidate
from synapse.db.engine import session_scope
from synapse.db.repositories import (
    BridgePathRepository,
    CitationRepository,
    HypothesisRepository,
    RunRepository,
    SimilarWorkRepository,
)
from synapse.services import (
    DashboardService,
    RunRequest,
    create_dashboard_service,
)


def _settings(tmp_path: Path, engine: Engine) -> Settings:
    return Settings(
        _env_file=None,
        db={"url": str(engine.url)},  # type: ignore[arg-type]
        report_dir=tmp_path / "reports",
    )


def _service(
    tmp_path: Path,
    engine: Engine,
    fakes: Any,
) -> DashboardService:
    return DashboardService(
        engine=engine,
        settings=_settings(tmp_path, engine),
        clients_factory=fakes.factory,
    )


def test_run_pipeline_completed_dossier_and_reads(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    fakes = pipeline_fakes()
    service = _service(tmp_path, engine, fakes)
    request = RunRequest(entity_a="fish oil", entity_c="raynaud", before_year=1986)

    outcome = service.run_pipeline(request)

    assert outcome.success is True
    assert outcome.cached is False
    assert outcome.run_id is not None
    assert outcome.error is None
    assert outcome.detail is not None
    assert outcome.detail.dossier is not None
    assert outcome.detail.dossier.hypothesis.statement
    assert outcome.detail.stages == {
        "retrieval": "completed",
        "entity_extraction": "completed",
        "claim_extraction": "completed",
        "bridge_scoring": "completed",
        "synthesis": "completed",
        "dossier": "completed",
    }
    assert fakes.tracker.client_builds == 1
    assert len(fakes.completion.calls) == 3

    build_count = fakes.tracker.client_builds
    calls = len(fakes.completion.calls)
    runs = service.list_runs()
    assert len(runs) == 1
    item = runs[0]
    assert item.run_id == outcome.run_id
    assert item.entity_a == "fish oil"
    assert item.entity_c == "raynaud"
    assert item.status == "completed"
    assert item.has_dossier is True
    assert item.error is None
    assert item.confidence_score is not None
    assert item.novelty_score is not None
    assert item.novelty_status in {"novel", "semi_novel", "known"}

    detail = service.get_run(outcome.run_id)
    assert detail.dossier == outcome.detail.dossier
    assert detail.domain_profile == "biomedical"
    assert detail.domain_profile_version == "1"
    assert detail.dossier_error is None
    assert detail.dossier_json_path is not None and Path(detail.dossier_json_path).is_file()
    assert detail.dossier_markdown_path is not None
    assert Path(detail.dossier_markdown_path).is_file()

    latest = service.get_latest_completed()
    assert latest is not None
    assert latest.summary.run_id == outcome.run_id

    json_text = service.get_dossier_json(outcome.run_id)
    markdown_text = service.get_dossier_markdown(outcome.run_id)
    assert json_text == Path(detail.dossier_json_path).read_text(encoding="utf-8")
    assert markdown_text == Path(detail.dossier_markdown_path).read_text(encoding="utf-8")
    assert json_text.startswith("{")
    assert "# Synapse Hypothesis Dossier" in markdown_text
    assert Dossier.model_validate_json(json_text) == detail.dossier

    # Fall back to the stored dossier when materialized artifacts are missing.
    Path(detail.dossier_json_path).unlink()
    Path(detail.dossier_markdown_path).unlink()
    fallback_json = service.get_dossier_json(outcome.run_id)
    fallback_markdown = service.get_dossier_markdown(outcome.run_id)
    assert Dossier.model_validate_json(fallback_json) == detail.dossier
    assert fallback_markdown == markdown_text

    assert fakes.tracker.client_builds == build_count
    assert len(fakes.completion.calls) == calls


def test_citation_chase_run_request_options_and_detail(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    fakes = pipeline_fakes()
    service = _service(tmp_path, engine, fakes)
    request = RunRequest(
        entity_a="fish oil",
        entity_c="raynaud",
        citation_chase_entity_roots=True,
        citation_max_depth=2,
        citation_max_frontier=5,
        citation_max_nodes=50,
        citation_max_edges=500,
        citation_max_paths=40,
        citation_max_paths_per_target=3,
        citation_max_lookups=30,
        max_llm_calls=8,
    )

    outcome = service.run_pipeline(request)

    assert outcome.success is True
    assert outcome.run_id is not None
    assert outcome.detail is not None
    assert outcome.detail.citation_graph["version"] == "citation-chase-v1"
    assert outcome.detail.citation_graph["persisted"] is True
    assert outcome.detail.citation_graph["edges_count"] == 0
    assert outcome.detail.citation_paths == []

    config = service._build_config(request)
    assert config.seed_expansion.chase_entity_roots is True
    assert config.seed_expansion.max_hops == 2
    assert config.seed_expansion.max_nodes_per_hop == 5
    assert config.seed_expansion.max_nodes_total == 50
    assert config.seed_expansion.max_edges_total == 500
    assert config.seed_expansion.max_paths_total == 40
    assert config.seed_expansion.max_paths_per_target == 3
    assert config.seed_expansion.max_lookups_total == 30

    node = ["101", "103"]
    step = CitationStep(
        from_pmid="101",
        to_pmid="103",
        direction="references",
        citing_pmid="101",
        cited_pmid="103",
    )
    path = DiscoveryPath(
        path_kind="expansion",
        side="A",
        root_pmid="101",
        target_pmid="103",
        depth=1,
        nodes=node,
        steps=[step],
        path_hash=compute_path_hash(
            path_kind="expansion",
            side="A",
            root_pmid="101",
            nodes=node,
            directions=["references"],
        ),
    )
    edge = CitationEdge(
        citing_pmid="101",
        cited_pmid="103",
        discovered_via="references",
        queried_pmid="101",
        first_hop=1,
        first_root_pmid="101",
    )
    with session_scope(engine) as session:
        assert RunRepository(session).get(outcome.run_id) is not None
        CitationRepository(session).replace_run_graph(outcome.run_id, [edge], [path])

    detail = service.get_run(outcome.run_id)
    assert len(detail.citation_paths) == 1
    stored_path = detail.citation_paths[0]
    assert stored_path.path_kind == "expansion"
    assert stored_path.side == "A"
    assert stored_path.root_pmid == "101"
    assert stored_path.target_pmid == "103"
    assert stored_path.nodes == ["101", "103"]
    assert stored_path.directions == ["references"]
    assert stored_path.steps[0]["citing_pmid"] == "101"


def test_run_detail_includes_persisted_bridge_paths(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    fakes = pipeline_fakes()
    service = _service(tmp_path, engine, fakes)
    outcome = service.run_pipeline(RunRequest(entity_a="fish oil", entity_c="raynaud"))
    assert outcome.success is True
    assert outcome.run_id is not None
    nodes = ["MESH:A0", "MESH:B1", "MESH:C0"]
    path = BridgePath(
        path_hash=compute_bridge_path_hash(nodes),
        path_kind="multi_hop",
        rank=1,
        nodes=nodes,
        labels=["A", "Bridge", "C"],
        community_ids=["C01", "C02", "C02"],
        crosses_communities=True,
        hops=2,
        score=0.77,
        score_components={"edge_support": 0.9},
        source_anchors=["MESH:A0"],
        target_anchors=["MESH:C0"],
        steps=[
            BridgePathStep(source="MESH:A0", target="MESH:B1", kind="claim", weight=1.5),
            BridgePathStep(source="MESH:B1", target="MESH:C0", kind="claim", weight=1.2),
        ],
        supporting_pmids=["101", "201"],
        supporting_claims=["claim-a"],
        supporting_evidence=["A affects bridge."],
    )
    with session_scope(engine) as session:
        BridgePathRepository(session).replace_paths(outcome.run_id, [path])

    detail = service.get_run(outcome.run_id)
    assert [stored.model_dump() for stored in detail.bridge_paths] == [path.model_dump()]
    assert detail.bridge_paths_manifest["version"] == "bridge-path-v1"
    assert "paths_stored" in detail.bridge_paths_manifest["counts"]
    assert detail.scoring_provenance["validation_template"] == (
        "biomedical-experimental-protocol:protocol-v1"
    )
    assert len(detail.scoring_provenance["scoring_profile_hash"]) == 64
    assert detail.scoring_provenance["scoring_thresholds"] == {
        "novel": 70.0,
        "semi_novel": 40.0,
    }


def test_similar_work_request_options_and_detail(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    fakes = pipeline_fakes()
    service = _service(tmp_path, engine, fakes)
    request = RunRequest(
        entity_a="fish oil",
        entity_c="raynaud",
        similar_work=True,
        similar_methods="bibliographic-coupling,co-citation",
        similar_max_anchors=4,
        similar_max_neighbors=12,
        similar_max_lookups=30,
        similar_max_candidates=15,
        similar_max_candidates_total=25,
        similar_min_shared=2,
        similar_min_score=0.1,
        similar_bibliographic_weight=1.5,
        similar_co_citation_weight=0.5,
        similar_embedding_weight=0.25,
        similar_include_query_anchors=False,
        max_llm_calls=8,
    )

    outcome = service.run_pipeline(request)

    assert outcome.success is True
    assert outcome.run_id is not None
    assert outcome.detail is not None
    assert outcome.detail.similar_work["version"] == "similar-work-v1"
    assert outcome.detail.similar_work["enabled"] is True
    assert outcome.detail.similar_work["persisted"] is True
    assert outcome.detail.similar_candidates == []

    config = service._build_config(request)
    similar = config.similar_work
    assert similar.enabled is True
    assert similar.methods == frozenset({"bibliographic_coupling", "co_citation"})
    assert similar.max_anchors_per_side == 4
    assert similar.max_neighbors_per_anchor == 12
    assert similar.max_two_hop_lookups_per_side == 30
    assert similar.max_candidates_per_side == 15
    assert similar.max_candidates_total == 25
    assert similar.min_shared_neighbors == 2
    assert similar.min_similarity_score == pytest.approx(0.1)
    assert similar.bibliographic_coupling_weight == pytest.approx(1.5)
    assert similar.co_citation_weight == pytest.approx(0.5)
    assert similar.embedding_weight == pytest.approx(0.25)
    assert similar.include_query_hits_as_anchors is False
    assert similar.enabled_for_mode("entity_pair") is True

    candidate = SimilarWorkCandidate(
        side="A",
        anchor_pmid="101",
        anchor_pmids=["101"],
        candidate_pmid="303",
        method="bibliographic_coupling",
        score=0.9,
        rank=1,
        shared_neighbor_count=2,
        shared_neighbors=["201", "202"],
        component_scores={"overlap": 0.9, "raw_shared": 2.0},
        status="included",
    )
    with session_scope(engine) as session:
        SimilarWorkRepository(session).replace_run_candidates(outcome.run_id, [candidate])

    detail = service.get_run(outcome.run_id)
    assert len(detail.similar_candidates) == 1
    stored = detail.similar_candidates[0]
    assert stored.side == "A"
    assert stored.candidate_pmid == "303"
    assert stored.anchor_pmid == "101"
    assert stored.method == "bibliographic_coupling"
    assert stored.score == pytest.approx(0.9)
    assert stored.shared_neighbor_count == 2
    assert stored.shared_neighbors == ["201", "202"]
    assert stored.status == "included"


def test_citation_map_reads_stored_graph_without_building_clients(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    fakes = pipeline_fakes()
    seeding = _service(tmp_path, engine, fakes)
    outcome = seeding.run_pipeline(RunRequest(entity_a="fish oil", entity_c="raynaud"))
    assert outcome.success and outcome.run_id is not None
    edge = CitationEdge(
        citing_pmid="201",
        cited_pmid="101",
        discovered_via="references",
        queried_pmid="201",
        first_hop=1,
        first_root_pmid="201",
        record_metadata={"pmid": "101", "cited_by_count": 12},
    )
    with session_scope(engine) as session:
        CitationRepository(session).replace_run_graph(outcome.run_id, [edge], [])

    def fail_factory(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("citation map read must not build pipeline clients")

    read_service = DashboardService(
        engine=engine,
        settings=_settings(tmp_path, engine),
        clients_factory=fail_factory,
    )
    view = read_service.get_citation_map(outcome.run_id)

    assert view.run_id == outcome.run_id
    assert view.paper_count == 4
    assert view.corpus_paper_count == 4
    assert view.citation_edge_count == 1
    assert view.has_citation_edges is True
    assert view.bridge_count == 1
    assert view.author_count == 1
    nodes = {node.id: node for node in view.nodes}
    paper_101 = nodes["paper:101"]
    assert paper_101.citation_count == 1
    assert paper_101.reference_count == 0
    assert paper_101.cited_by_count == 12
    assert paper_101.authors == ["Ada Lovelace"]
    assert paper_101.year == 1980
    paper_201 = nodes["paper:201"]
    assert paper_201.reference_count == 1
    assert paper_201.side == "C"
    assert nodes["bridge:MESH:D013931"].label == "Thromboxane"
    assert ("citation", "paper:201", "paper:101") in {
        (edge.kind, edge.source, edge.target) for edge in view.edges
    }

    bridge_clustered = read_service.get_citation_map(
        outcome.run_id,
        cluster_mode="bridge",
        include_authors=False,
        include_bridges=False,
    )
    assert bridge_clustered.author_count == 0
    assert bridge_clustered.bridge_count == 0
    assert bridge_clustered.cluster_mode == "bridge"

    with pytest.raises(LookupError):
        read_service.get_citation_map("missing-run")
    with pytest.raises(ValueError):
        read_service.get_citation_map(outcome.run_id, year_from=2000, year_to=1990)


def test_claim_extraction_request_options_build_config(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    service = _service(tmp_path, engine, pipeline_fakes())
    request = RunRequest(
        entity_a="fish oil",
        entity_c="raynaud",
        claim_extraction=True,
        max_claims_per_document=7,
        claim_max_batches_per_document=2,
    )
    config = service._build_config(request)
    assert config.claims.enabled is True
    assert config.claims.max_claims_per_document == 7
    assert config.claims.max_batches_per_document == 2


def test_read_paths_never_build_clients(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    fakes = pipeline_fakes()
    seeding = _service(tmp_path, engine, fakes)
    outcome = seeding.run_pipeline(RunRequest(entity_a="fish oil", entity_c="raynaud"))
    assert outcome.success and outcome.run_id is not None

    def fail_factory(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("read path must not build pipeline clients")

    read_service = DashboardService(
        engine=engine,
        settings=_settings(tmp_path, engine),
        clients_factory=fail_factory,
    )

    assert len(read_service.list_runs()) == 1
    detail = read_service.get_run(outcome.run_id)
    assert detail.dossier is not None
    assert read_service.get_latest_completed() is not None
    assert read_service.get_dossier_json(outcome.run_id)
    assert read_service.get_dossier_markdown(outcome.run_id)


def test_cached_request_reuses_completed_run(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    fakes = pipeline_fakes()
    service = _service(tmp_path, engine, fakes)
    request = RunRequest(entity_a="fish oil", entity_c="raynaud", before_year=1986)

    first = service.run_pipeline(request)
    builds = fakes.tracker.client_builds
    calls = len(fakes.completion.calls)
    second = service.run_pipeline(request)

    assert first.success is True
    assert second.success is True
    assert second.cached is True
    assert second.run_id == first.run_id
    assert second.detail is not None and second.detail.dossier is not None
    assert fakes.tracker.client_builds == builds
    assert len(fakes.completion.calls) == calls
    assert len(service.list_runs()) == 1


def test_failed_pipeline_returns_structured_failure(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    fakes = pipeline_fakes(fail_keyword="fish oil")
    service = _service(tmp_path, engine, fakes)

    outcome = service.run_pipeline(RunRequest(entity_a="fish oil", entity_c="raynaud"))

    assert outcome.success is False
    assert outcome.cached is False
    assert outcome.run_id is not None
    assert outcome.error is not None
    assert "synthesis" in outcome.error
    assert "provider down" in outcome.error
    assert outcome.detail is not None
    detail = outcome.detail
    assert detail.summary.status == "failed"
    assert detail.summary.has_dossier is False
    assert detail.summary.error is not None
    assert detail.stages["synthesis"] == "failed"
    assert detail.dossier is None
    assert detail.dossier_error is not None

    listed = service.list_runs()
    assert len(listed) == 1
    assert listed[0].status == "failed"
    assert listed[0].has_dossier is False
    assert listed[0].error is not None
    assert service.get_latest_completed() is None
    with pytest.raises(ValueError):
        service.get_dossier_json(outcome.run_id)


def test_background_job_cancellation_and_resume(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    entered = threading.Event()
    release = threading.Event()
    blocked = False

    def before_call(kwargs: dict[str, object]) -> None:
        nonlocal blocked
        if not blocked:
            blocked = True
            entered.set()
            assert release.wait(timeout=5)

    fakes = pipeline_fakes(before_completion_call=before_call)
    service = _service(tmp_path, engine, fakes)
    request = RunRequest(entity_a="fish oil", entity_c="raynaud", before_year=1986)

    job = service.start_run(request)
    assert job.job_id
    assert job.state in {"running", "completed"}
    assert entered.wait(timeout=5)

    cancelling = service.cancel_job(job.job_id)
    assert cancelling is not None
    assert cancelling.state == "running"
    assert cancelling.cancel_requested is True
    release.set()

    final = service.wait_for_job(job.job_id, timeout=10)
    assert final is not None
    assert final.state == "cancelled"
    assert final.cancel_requested is True
    assert final.run_id is not None
    assert final.detail is not None
    assert final.detail.summary.status == "cancelled"
    assert final.detail.stages["retrieval"] == "completed"
    assert final.detail.stages["entity_extraction"] == "completed"
    assert final.detail.stages["bridge_scoring"] == "completed"
    assert final.detail.stages["synthesis"] == "cancelled"
    assert final.detail.dossier is None
    assert service.get_job("missing") is None

    resumed_job = service.start_run(request)
    resumed = service.wait_for_job(resumed_job.job_id, timeout=10)
    assert resumed is not None
    assert resumed.state == "completed"
    assert resumed.run_id == final.run_id
    assert resumed.detail is not None and resumed.detail.dossier is not None
    assert resumed.detail.summary.status == "completed"


def test_start_run_reuses_cached_completed_run(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    fakes = pipeline_fakes()
    service = _service(tmp_path, engine, fakes)
    request = RunRequest(entity_a="fish oil", entity_c="raynaud", before_year=1986)

    first_job = service.start_run(request)
    first = service.wait_for_job(first_job.job_id, timeout=10)
    assert first is not None
    assert first.state == "completed"
    assert first.cached is False
    calls = len(fakes.completion.calls)
    builds = fakes.tracker.client_builds

    second_job = service.start_run(request)
    second = service.wait_for_job(second_job.job_id, timeout=10)
    assert second is not None
    assert second.state == "completed"
    assert second.cached is True
    assert second.run_id == first.run_id
    assert len(fakes.completion.calls) == calls
    assert fakes.tracker.client_builds == builds


def test_seed_and_hybrid_requests_build_expected_configs(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    fakes = pipeline_fakes()
    service = _service(tmp_path, engine, fakes)

    seed_request = RunRequest(
        retrieval_mode="seed_papers",
        seed_a_text="PMID:101",
        seed_c_text="201",
        seed_expansion="none",
    )
    seed_outcome = service.run_pipeline(seed_request)

    assert seed_outcome.success is True
    assert seed_outcome.run_id is not None
    assert seed_outcome.detail is not None
    assert seed_outcome.detail.summary.retrieval_mode == "seed_papers"
    assert seed_outcome.detail.summary.seed_count == 2
    assert seed_outcome.detail.retrieval_mode == "seed_papers"
    seeds_a = seed_outcome.detail.seeds["A"]
    assert [(seed.input, seed.resolved_pmid, seed.status) for seed in seeds_a] == [
        ("pmid:101", "101", "included")
    ]
    assert seed_outcome.detail.expansion["directions"] == []

    hybrid_request = RunRequest(
        entity_a="fish oil",
        entity_c="raynaud",
        retrieval_mode="hybrid",
        seed_a_text="102",
        seed_c_text="202",
        seed_expansion="references",
    )
    hybrid_outcome = service.run_pipeline(hybrid_request)

    assert hybrid_outcome.success is True
    assert hybrid_outcome.detail is not None
    assert hybrid_outcome.detail.retrieval_mode == "hybrid"
    assert hybrid_outcome.detail.summary.seed_count == 2
    assert hybrid_outcome.detail.expansion["directions"] == ["references"]
    assert len(service.list_runs()) == 2

    invalid = service.run_pipeline(
        RunRequest(
            retrieval_mode="seed_papers",
            seed_a_text="not a seed",
            seed_c_text="201",
        )
    )
    assert invalid.success is False
    assert invalid.error is not None


def test_background_job_progress_reports_stages_events_and_usage(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    import time

    entered = threading.Event()
    release = threading.Event()
    blocked = False

    def before_call(kwargs: dict[str, object]) -> None:
        nonlocal blocked
        if not blocked:
            blocked = True
            entered.set()
            assert release.wait(timeout=5)

    fakes = pipeline_fakes(before_completion_call=before_call)
    service = _service(tmp_path, engine, fakes)
    request = RunRequest(entity_a="fish oil", entity_c="raynaud")

    job = service.start_run(request)
    assert job.job_id
    assert entered.wait(timeout=5)
    status = None
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = service.get_job(job.job_id)
        assert status is not None
        if (
            status.progress is not None
            and status.progress.completed_stages == 4
            and status.progress.current_stage == "synthesis"
        ):
            break
        time.sleep(0.05)
    assert status is not None and status.progress is not None
    progress = status.progress
    assert progress.run_id == status.run_id
    assert progress.status == "running"
    assert progress.retrieval_mode == "entity_pair"
    assert progress.current_stage == "synthesis"
    assert progress.completed_stages == 4
    assert progress.total_stages == 6
    assert progress.progress_ratio == pytest.approx(4 / 6, rel=1e-3)
    assert progress.elapsed_seconds is not None
    assert progress.llm_budget_calls == 8
    assert progress.llm_budget_cost_usd == pytest.approx(1.0)
    stage_by_name = {stage.name: stage for stage in progress.stages}
    assert stage_by_name["retrieval"].status == "completed"
    assert stage_by_name["retrieval"].summary is not None
    assert "A 2 papers" in stage_by_name["retrieval"].summary
    assert stage_by_name["entity_extraction"].status == "completed"
    assert "papers annotated" in (stage_by_name["entity_extraction"].summary or "")
    assert stage_by_name["claim_extraction"].status == "completed"
    assert stage_by_name["claim_extraction"].summary == "disabled"
    assert stage_by_name["bridge_scoring"].status == "completed"
    assert "bridges stored" in (stage_by_name["bridge_scoring"].summary or "")
    assert stage_by_name["synthesis"].status == "running"
    assert stage_by_name["dossier"].status == "pending"
    assert any(event.kind == "run_created" for event in progress.events)
    assert any(event.kind == "stage_completed" for event in progress.events)
    assert any("Bridge scoring completed" in event.message for event in progress.events)

    release.set()
    final = service.wait_for_job(job.job_id, timeout=10)
    assert final is not None
    assert final.state == "completed"
    assert final.progress is not None
    assert final.progress.status == "completed"
    assert final.progress.completed_stages == 6
    assert final.progress.progress_ratio == pytest.approx(1.0)
    assert final.progress.llm_calls == 3
    assert final.progress.llm_cost_usd == pytest.approx(0.006)
    assert any(event.kind == "run_completed" for event in final.progress.events)
    assert final.progress.stages[-1].summary is not None
    assert "Confidence" in final.progress.stages[-1].summary


def test_invalid_request_and_corrupt_dossier_are_reported(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    with pytest.raises(ValidationError):
        RunRequest(entity_a="   ", entity_c="raynaud")
    with pytest.raises(ValidationError):
        RunRequest(entity_a="fish oil", entity_c="raynaud", max_llm_calls=0)

    fakes = pipeline_fakes()
    service = _service(tmp_path, engine, fakes)

    invalid = service.run_pipeline(
        RunRequest(entity_a="fish oil", entity_c="raynaud", before_year=1000)
    )
    assert invalid.success is False
    assert invalid.run_id is None
    assert invalid.error is not None
    assert fakes.tracker.client_builds == 0

    invalid_domain = service.run_pipeline(
        RunRequest(
            entity_a="fish oil",
            entity_c="raynaud",
            domain_profile="missing-domain",
        )
    )
    assert invalid_domain.success is False
    assert invalid_domain.error is not None
    assert "unknown domain profile" in invalid_domain.error
    assert fakes.tracker.client_builds == 0

    outcome = service.run_pipeline(RunRequest(entity_a="fish oil", entity_c="raynaud"))
    assert outcome.success and outcome.run_id is not None
    with session_scope(engine) as session:
        hypothesis = HypothesisRepository(session).list_for_run(outcome.run_id)[-1]
        hypothesis.dossier = {"schema_version": "dossier-v1", "broken": True}

    detail = service.get_run(outcome.run_id)
    assert detail.summary.has_dossier is True
    assert detail.dossier is None
    assert detail.dossier_error is not None
    assert "could not be validated" in detail.dossier_error
    with pytest.raises(ValueError):
        service.get_dossier_markdown(outcome.run_id)

    with pytest.raises(LookupError):
        service.get_run("missing-run")


def test_factory_creates_migrated_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYNAPSE_DB__URL", f"sqlite:///{tmp_path / 'factory.db'}")
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))

    service = create_dashboard_service(Settings(_env_file=None))

    assert service.list_runs() == []
    assert service.get_latest_completed() is None
