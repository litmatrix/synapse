"""Service tests for deterministic run/report diffs and reproducibility checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy.engine import Engine

from synapse.config import IngestionSettings, Settings
from synapse.core.diff import DiffQuery, diff_snapshots
from synapse.core.local_corpus import (
    LocalDiscoveryReport,
    LocalEvidenceReference,
    LocalGraphSummary,
    LocalHypothesis,
)
from synapse.core.patterns import DiscoveryPattern, PatternEvidence
from synapse.core.queries import RetrievalConstraints
from synapse.core.validation import (
    StructuredValidationPlan,
    ValidationEvidenceReference,
    ValidationPlanItem,
    ValidationPlanSection,
)
from synapse.db.engine import session_scope
from synapse.db.repositories import HypothesisRepository, LocalRunRepository, RunRepository
from synapse.pipeline.config import RunConfig
from synapse.pipeline.runner import PipelineRunner
from synapse.services import (
    DashboardService,
    LocalCorpusService,
)
from synapse.services.diff import build_local_snapshot, build_pipeline_snapshot


def _settings(tmp_path: Path, engine: Engine) -> Settings:
    return Settings(
        _env_file=None,
        db={"url": str(engine.url)},  # type: ignore[arg-type]
        report_dir=tmp_path / "reports",
        ingestion=IngestionSettings(upload_dir=tmp_path / "uploads"),
    )


def _pipeline_service(tmp_path: Path, engine: Engine, fakes: Any) -> DashboardService:
    return DashboardService(
        engine=engine,
        settings=_settings(tmp_path, engine),
        clients_factory=fakes.factory,
    )


def _pipeline_config(tmp_path: Path, **overrides: Any) -> RunConfig:
    params: dict[str, Any] = {
        "entity_a_text": "fish oil",
        "entity_c_text": "raynaud",
        "retrieval": RetrievalConstraints(before_year=1986, citation_check_limit=0),
        "output_dir": tmp_path / "reports",
    }
    params.update(overrides)
    return RunConfig(**params)


def test_pipeline_diff_identical_force_runs_and_volatile_invariance(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    fakes = pipeline_fakes()
    settings = _settings(tmp_path, engine)
    runner = PipelineRunner(
        engine=engine,
        settings=settings,
        clients_factory=fakes.factory,
    )
    config = _pipeline_config(tmp_path)
    left = runner.run(config, force=True)
    right = runner.run(config, force=True)
    assert left.run_id != right.run_id

    service = DashboardService(
        engine=engine,
        settings=settings,
        clients_factory=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("diff read path must not build pipeline clients")
        ),
    )
    report = service.diff_runs(left.run_id, right.run_id)

    assert report.schema_version == "diff-v1"
    assert report.reproducibility.status == "identical"
    assert report.reproducibility.deterministically_reproducible is True
    assert report.config_changes == []
    assert report.evidence_changes == []
    assert report.model_output_changes == []
    assert report.counts.total == 0
    assert report.hashes.left.config_fingerprint == config.fingerprint()
    assert report.hashes.right.config_fingerprint == config.fingerprint()
    assert report.hashes.left.snapshot_hash == report.hashes.right.snapshot_hash
    # Raw dossier checksums differ because artifacts embed run_id/generated_at,
    # but this is informational and does not break reproducibility.
    assert report.artifact_changes
    assert report.reproducibility.status != "unexpected_drift"

    before = build_pipeline_snapshot(engine, left.run_id)
    with session_scope(engine) as session:
        run = RunRepository(session).get(left.run_id)
        assert run is not None
        manifest = dict(run.manifest or {})
        pipeline = dict(manifest.get("pipeline") or {})
        pipeline["finished_at"] = "2030-01-01T00:00:00+00:00"
        stages = dict(pipeline.get("stages") or {})
        synthesis = dict(stages.get("synthesis") or {})
        synthesis["attempts"] = 99
        synthesis["finished_at"] = "2030-01-01T00:00:00+00:00"
        stages["synthesis"] = synthesis
        pipeline["stages"] = stages
        manifest["pipeline"] = pipeline
        run.manifest = manifest
        config_snapshot = dict(run.config_snapshot or {})
        raw_config = dict(config_snapshot.get("config") or {})
        raw_config["output_dir"] = "/tmp/relocated"
        llm = dict(raw_config.get("llm") or {})
        llm.update({"max_calls": 99, "max_tokens": 999, "max_cost_usd": 99.0})
        raw_config["llm"] = llm
        config_snapshot["config"] = raw_config
        run.config_snapshot = config_snapshot
    after = build_pipeline_snapshot(engine, left.run_id)
    volatile_diff = diff_snapshots(before, after)
    assert volatile_diff.reproducibility.status == "identical"
    assert volatile_diff.counts.total == 0
    assert volatile_diff.hashes.left.snapshot_hash == volatile_diff.hashes.right.snapshot_hash


def test_pipeline_diff_config_change_and_unexpected_score_drift(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    fakes = pipeline_fakes()
    settings = _settings(tmp_path, engine)
    runner = PipelineRunner(
        engine=engine,
        settings=settings,
        clients_factory=fakes.factory,
    )
    base_config = _pipeline_config(tmp_path)
    left = runner.run(base_config, force=True)
    right = runner.run(base_config, force=True)
    service = DashboardService(engine=engine, settings=settings)

    with session_scope(engine) as session:
        hypothesis = HypothesisRepository(session).list_for_run(right.run_id)[-1]
        dossier = dict(hypothesis.dossier or {})
        scores = dict(dossier.get("scores") or {})
        confidence = dict(scores.get("confidence") or {})
        confidence["score"] = 12.5
        scores["confidence"] = confidence
        dossier["scores"] = scores
        hypothesis.dossier = dossier

    drift = service.diff_runs(left.run_id, right.run_id)
    assert drift.reproducibility.status == "unexpected_drift"
    assert drift.reproducibility.deterministically_reproducible is False
    assert drift.reproducibility.unexpected_differences == ["scores"]
    assert [entry.path for entry in drift.model_output_changes] == ["scores.confidence.score"]
    assert drift.model_output_changes[0].deterministic is True
    assert drift.model_output_changes[0].before == 85.0
    assert drift.model_output_changes[0].after == 12.5

    changed_config = _pipeline_config(
        tmp_path,
        retrieval=RetrievalConstraints(before_year=None, citation_check_limit=0),
    )
    changed_run = runner.run(changed_config, force=True)
    config_diff = service.diff_runs(left.run_id, changed_run.run_id)
    assert config_diff.reproducibility.status == "expected_config_change"
    assert config_diff.reproducibility.expected_differences is True
    assert config_diff.reproducibility.config_changed is True
    assert config_diff.hashes.left.config_fingerprint != config_diff.hashes.right.config_fingerprint
    assert any(
        entry.section == "config" and entry.path == "config.retrieval.before_year"
        for entry in config_diff.config_changes
    )


def _local_report(
    *,
    run_id: str,
    document_id: int,
    query: str = "How does coolant flow prevent thermal runaway?",
    statement: str = "Coolant flow may prevent thermal runaway.",
    summary: str = "Coolant flow evidence supports a mechanism.",
    plan_description: str = "Run pack thermal test.",
    pattern_score: float = 0.75,
    generated_at: str = "2026-01-01T00:00:00+00:00",
) -> LocalDiscoveryReport:
    quote = "Coolant flow prevents thermal runaway."
    plan = StructuredValidationPlan(
        objective="Validate coolant flow.",
        sections=[
            ValidationPlanSection(
                name="experiment",
                title="Experiment",
                items=[
                    ValidationPlanItem(
                        title="Thermal test",
                        description=plan_description,
                        linked_steps=[1],
                        evidence=[
                            ValidationEvidenceReference(
                                document_id=document_id,
                                chunk_index=0,
                                quote=quote,
                            )
                        ],
                    )
                ],
            )
        ],
    )
    pattern = DiscoveryPattern(
        pattern_id="gap:abc",
        kind="gap",
        title="Gap: Pump ↔ Thermal Runaway",
        summary="No direct claim connects the concepts.",
        score=pattern_score,
        confidence=0.7,
        subject="Pump",
        object="Thermal Runaway",
        concepts=["Pump", "Thermal Runaway"],
        document_ids=[document_id],
        evidence=[
            PatternEvidence(
                document_id=document_id,
                chunk_index=0,
                quote=quote,
                role="gap",
                subject="Pump",
                object="Thermal Runaway",
            )
        ],
    )
    return LocalDiscoveryReport(
        run_id=run_id,
        query=query,
        domain_profile="engineering",
        document_ids=[document_id],
        generated_at=generated_at,
        summary=summary,
        hypotheses=[
            LocalHypothesis(
                statement=statement,
                mechanism_chain=["Coolant Flow", "Thermal Runaway"],
                rationale="Grounded in the document.",
                confidence=0.8,
                structured_plan=plan,
                evidence=[
                    LocalEvidenceReference(
                        document_id=document_id,
                        chunk_index=0,
                        quote=quote,
                    )
                ],
            )
        ],
        patterns=[pattern],
        graph=LocalGraphSummary(
            document_count=1,
            concept_count=2,
            claim_count=1,
            graph_nodes=2,
            graph_edges=1,
            community_count=0,
        ),
    )


def _insert_local_run(
    engine: Engine,
    report: LocalDiscoveryReport,
) -> str:
    with session_scope(engine) as session:
        repo = LocalRunRepository(session)
        run = repo.create_run(
            query=report.query,
            domain_profile=report.domain_profile,
            document_ids=report.document_ids,
        )
        run_id = run.id
        report = report.model_copy(update={"run_id": run_id})
        repo.mark_completed(
            run_id,
            report=report.model_dump(mode="json"),
            report_json_path="",
            report_markdown_path="",
            warnings=[],
        )
        return run_id


def test_local_diff_model_variance_pattern_drift_and_evidence_change(
    tmp_path: Path, engine: Engine
) -> None:
    settings = _settings(tmp_path, engine)
    service = LocalCorpusService(engine=engine, settings=settings)
    service.process_job(
        service.enqueue_upload(
            "battery_cooling.md",
            b"# Battery Cooling\n\nCoolant flow prevents thermal runaway.",
        ).job_id
    )
    service.process_job(
        service.enqueue_upload(
            "alternate_cooling.md",
            b"# Alternate Cooling\n\nCoolant flow prevents thermal runaway in packs.",
        ).job_id
    )
    base_report = _local_report(run_id="placeholder", document_id=1)
    left_id = _insert_local_run(engine, base_report)

    changed_model_id = _insert_local_run(
        engine,
        _local_report(
            run_id="placeholder",
            document_id=1,
            summary="Updated summary text.",
            plan_description="Run longer pack thermal test.",
            generated_at="2026-01-02T00:00:00+00:00",
        ),
    )
    variance = service.diff_runs(left_id, changed_model_id)
    assert variance.reproducibility.status == "model_output_variance"
    assert variance.reproducibility.deterministically_reproducible is True
    assert variance.reproducibility.config_changed is False
    assert variance.reproducibility.evidence_changed is False
    assert variance.reproducibility.deterministic_output_changed is False
    assert {entry.section for entry in variance.model_output_changes} == {
        "plans",
        "summary",
    }

    drift_id = _insert_local_run(
        engine,
        _local_report(run_id="placeholder", document_id=1, pattern_score=0.2),
    )
    drift = service.diff_runs(left_id, drift_id)
    assert drift.reproducibility.status == "unexpected_drift"
    assert drift.reproducibility.unexpected_differences == ["patterns"]
    assert [entry.path for entry in drift.model_output_changes] == ["patterns[gap:abc].score"]
    assert drift.model_output_changes[0].deterministic is True

    evidence_changed_id = _insert_local_run(
        engine,
        _local_report(run_id="placeholder", document_id=2),
    )
    evidence_diff = service.diff_runs(left_id, evidence_changed_id)
    assert evidence_diff.reproducibility.status == "expected_evidence_change"
    assert evidence_diff.reproducibility.expected_differences is True
    assert evidence_diff.reproducibility.config_changed is False
    assert evidence_diff.reproducibility.corpus_changed is True
    assert evidence_diff.reproducibility.evidence_changed is True
    assert any(entry.path == "corpus.corpus_hash" for entry in evidence_diff.evidence_changes)
    assert any(entry.section == "documents" for entry in evidence_diff.evidence_changes)

    # Volatile generated timestamps must not change the local snapshot hash.
    before = build_local_snapshot(engine, left_id)
    with session_scope(engine) as session:
        run = LocalRunRepository(session).get(left_id)
        assert run is not None
        report = dict(run.report or {})
        report["generated_at"] = "2031-01-01T00:00:00+00:00"
        run.report = report
        run.finished_at = run.finished_at.replace(year=2031) if run.finished_at else None
    after = build_local_snapshot(engine, left_id)
    volatile = diff_snapshots(before, after)
    assert volatile.reproducibility.status == "identical"
    assert volatile.counts.total == 0
    assert volatile.hashes.left.snapshot_hash == volatile.hashes.right.snapshot_hash


def test_local_diff_query_change_is_config_change_and_bounds() -> None:
    report_left = _local_report(run_id="left", document_id=1)
    report_right = _local_report(
        run_id="right",
        document_id=1,
        query="How does coolant flow affect pack safety?",
    )
    # Build snapshots via pure fixture-like helpers through an engine-backed run
    # is covered above; here validate the diff models' query bounds directly.
    from synapse.core.diff import CanonicalSnapshot

    left = CanonicalSnapshot(
        subject_kind="local_run",
        subject_id="left",
        config_fingerprint="a" * 64,
        corpus_hash="b" * 64,
        sections={"config": {"query": report_left.query}},
    )
    right = CanonicalSnapshot(
        subject_kind="local_run",
        subject_id="right",
        config_fingerprint="c" * 64,
        corpus_hash="b" * 64,
        sections={"config": {"query": report_right.query}},
    )
    report = diff_snapshots(left, right, DiffQuery(max_entries=1))
    assert report.reproducibility.status == "expected_config_change"
    assert report.config_changes[0].path == "config.query"
    assert report.truncated is False
