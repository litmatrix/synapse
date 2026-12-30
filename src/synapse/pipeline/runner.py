"""Resumable, cached pipeline runner orchestrating Stages 1 through 5."""

from __future__ import annotations

import copy
import hashlib
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy.engine import Engine

from synapse.cancellation import CancellationToken, PipelineCancelledError
from synapse.config import Settings
from synapse.core.audit import (
    AUDIT_BUNDLE_FILENAME,
    build_pipeline_audit_bundle_from_db,
    persist_pipeline_audit_metadata,
    verify_audit_bundle_file,
    verify_pipeline_run_audit,
    write_audit_bundle,
)
from synapse.core.bridges import BridgeScoringStage
from synapse.core.claims import ClaimExtractionStage
from synapse.core.corpus_scope import CollectionScopeSnapshot, collection_scope_from_mapping
from synapse.core.dossier import Dossier, DossierStage, render_dossier_markdown
from synapse.core.embeddings import CachedEmbeddingService
from synapse.core.extraction import EntityExtractionStage
from synapse.core.queries import QuerySpec
from synapse.core.retrieval import RetrievalStage
from synapse.core.synthesis import SynthesisStage
from synapse.db.base import RunStatus, utcnow
from synapse.db.engine import session_scope
from synapse.db.repositories import (
    BridgeRepository,
    CollectionRepository,
    HypothesisRepository,
    LLMCallRepository,
    RunRepository,
)
from synapse.pipeline.clients import PipelineClients, build_pipeline_clients
from synapse.pipeline.config import RunConfig
from synapse.pipeline.progress import (
    STAGE_LABELS,
    PipelineProgressEvent,
    ProgressEventKind,
)

PIPELINE_STAGES: tuple[str, ...] = (
    "retrieval",
    "entity_extraction",
    "claim_extraction",
    "bridge_scoring",
    "synthesis",
    "dossier",
)
logger = logging.getLogger("synapse.pipeline")
ProgressCallback = Callable[[PipelineProgressEvent], None]


class PipelineError(Exception):
    """Pipeline stage failure with run and stage context."""

    def __init__(self, message: str, *, run_id: str, stage: str) -> None:
        super().__init__(message)
        self.run_id = run_id
        self.stage = stage


@dataclass(frozen=True)
class PipelineResult:
    run_id: str
    config_hash: str
    status: str
    cached: bool
    resumed: bool
    hypothesis_id: str | None
    hypothesis: str | None
    confidence_score: float | None
    novelty_score: float | None
    novelty_status: str | None
    top_bridge: dict[str, Any] | None
    json_path: Path | None
    markdown_path: Path | None
    stages: dict[str, str]
    llm_usage: dict[str, Any]
    collection_scope: CollectionScopeSnapshot | None = None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    try:
        temp_path.write_text(text, encoding="utf-8")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _empty_stage_state() -> dict[str, Any]:
    return {
        "status": "pending",
        "attempts": 0,
        "started_at": None,
        "finished_at": None,
        "error": None,
    }


def _pipeline_initial_state(config: RunConfig, config_hash: str) -> dict[str, Any]:
    profile = config.resolve_domain_profile()
    return {
        "status": "running",
        "config_hash": config_hash,
        "pipeline_version": config.pipeline_version,
        "domain_profile": profile.name,
        "domain_profile_version": profile.version,
        "run_config": config.model_dump(mode="json"),
        "started_at": utcnow().isoformat(),
        "finished_at": None,
        "current_stage": None,
        "error": None,
        "stages": {stage: _empty_stage_state() for stage in PIPELINE_STAGES},
    }


class PipelineRunner:
    """Execute, resume, or reuse a complete Synapse run."""

    def __init__(
        self,
        *,
        engine: Engine,
        settings: Settings,
        clients_factory: Callable[[Settings, Engine, RunConfig], PipelineClients] | None = None,
        log: logging.Logger | None = None,
    ) -> None:
        self._engine = engine
        self._settings = settings
        self._clients_factory = clients_factory or build_pipeline_clients
        self._log = log or logger

    def _output_dir(self, config: RunConfig) -> Path:
        return (
            Path(config.output_dir) if config.output_dir is not None else self._settings.report_dir
        )

    def _emit_progress(
        self,
        callback: ProgressCallback | None,
        kind: ProgressEventKind,
        message: str,
        *,
        run_id: str | None = None,
        stage: str | None = None,
        status: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        if callback is None:
            return
        event = PipelineProgressEvent(
            kind=kind,
            message=message,
            run_id=run_id,
            stage=stage,
            status=status,
            data=dict(data or {}),
        )
        try:
            callback(event)
        except Exception:
            self._log.debug("progress callback failed", exc_info=True)

    def _read_run(self, run_id: str) -> tuple[RunStatus, dict[str, Any]] | None:
        with session_scope(self._engine) as session:
            run = RunRepository(session).get(run_id)
            if run is None:
                return None
            return run.status, copy.deepcopy(dict(run.manifest or {}))

    def _artifact_valid(self, run_id: str, stage: str) -> bool:
        with session_scope(self._engine) as session:
            run = RunRepository(session).get(run_id)
            if run is None:
                return False
            manifest = copy.deepcopy(dict(run.manifest or {}))
            hypotheses = HypothesisRepository(session).list_for_run(run_id)
            hypothesis = hypotheses[-1] if hypotheses else None

        if stage == "retrieval":
            corpus = manifest.get("corpus")
            disjointness = manifest.get("disjointness")
            return (
                isinstance(corpus, dict)
                and bool(corpus.get("scope_key"))
                and isinstance(disjointness, dict)
                and bool(disjointness.get("status") or "direct_cooccurrence_count" in disjointness)
            )
        if stage == "entity_extraction":
            section = manifest.get("entity_extraction")
            return isinstance(section, dict) and section.get("status") == "completed"
        if stage == "claim_extraction":
            section = manifest.get("claim_extraction")
            return section is None or (
                isinstance(section, dict) and section.get("status") == "completed"
            )
        if stage == "bridge_scoring":
            section = manifest.get("bridge_scoring")
            return isinstance(section, dict) and section.get("status") == "completed"
        if stage == "synthesis":
            section = manifest.get("synthesis")
            if not isinstance(section, dict) or section.get("status") != "completed":
                return False
            if hypothesis is None or not isinstance(hypothesis.dossier, dict):
                return False
            return "synthesis" in hypothesis.dossier or (
                hypothesis.dossier.get("schema_version") == "dossier-v1"
            )
        if stage == "dossier":
            section = manifest.get("dossier")
            if not isinstance(section, dict) or section.get("status") != "completed":
                return False
            if hypothesis is None or not isinstance(hypothesis.dossier, dict):
                return False
            if (
                hypothesis.confidence_score is None
                or hypothesis.novelty_score is None
                or hypothesis.experimental_protocol is None
            ):
                return False
            try:
                Dossier.model_validate(hypothesis.dossier)
            except Exception:
                return False
            return True
        return False

    def _stage_complete(self, run_id: str, stage: str) -> bool:
        snapshot = self._read_run(run_id)
        if snapshot is None:
            return False
        _, manifest = snapshot
        pipeline = manifest.get("pipeline")
        if not isinstance(pipeline, dict):
            return False
        stages = pipeline.get("stages")
        if not isinstance(stages, dict):
            return False
        entry = stages.get(stage)
        if not isinstance(entry, dict) or entry.get("status") != "completed":
            return False
        return self._artifact_valid(run_id, stage)

    def _run_complete(self, run_id: str) -> bool:
        snapshot = self._read_run(run_id)
        if snapshot is None:
            return False
        status, manifest = snapshot
        pipeline = manifest.get("pipeline")
        if status is not RunStatus.COMPLETED or not isinstance(pipeline, dict):
            return False
        if pipeline.get("status") != "completed":
            return False
        stages = pipeline.get("stages")
        if not isinstance(stages, dict):
            return False
        for stage in PIPELINE_STAGES:
            entry = stages.get(stage)
            if isinstance(entry, dict) and entry.get("status") == "completed":
                continue
            if stage == "claim_extraction" and entry is None:
                continue
            return False
        return all(
            self._artifact_valid(run_id, stage)
            for stage in PIPELINE_STAGES
            if stage in stages or stage != "claim_extraction"
        )

    def _create_run(self, config: RunConfig, config_hash: str) -> str:
        with session_scope(self._engine) as session:
            repo = RunRepository(session)
            run = repo.create_run(
                config.entity_a_text,
                config.entity_c_text,
                constraints=config.retrieval.model_dump(mode="json"),
                pipeline_version=config.pipeline_version,
                config_snapshot=config.to_snapshot(),
                config_hash=config_hash,
            )
            repo.set_manifest(run.id, {"pipeline": _pipeline_initial_state(config, config_hash)})
            repo.update_status(run.id, RunStatus.RUNNING)
            if config.collection_scope is not None:
                CollectionRepository(session).add_run(config.collection_scope.collection_id, run.id)
            return run.id

    def _prepare_resume_run(self, run_id: str, config: RunConfig, config_hash: str) -> None:
        with session_scope(self._engine) as session:
            repo = RunRepository(session)
            run = repo.get(run_id)
            if run is None:
                raise LookupError(f"run not found: {run_id}")
            if run.status is RunStatus.COMPLETED:
                raise ValueError(f"completed run cannot be resumed: {run_id}")
            if run.status in {RunStatus.FAILED, RunStatus.CANCELLED}:
                repo.reopen_run(run_id)
            elif run.status is RunStatus.PENDING:
                repo.update_status(run_id, RunStatus.RUNNING)
            if run.config_hash is None:
                run.config_hash = config_hash
            manifest = copy.deepcopy(dict(run.manifest or {}))
            pipeline = manifest.get("pipeline")
            if not isinstance(pipeline, dict):
                pipeline = _pipeline_initial_state(config, config_hash)
                pipeline["started_at"] = (
                    run.started_at.isoformat() if run.started_at else utcnow().isoformat()
                )
            else:
                pipeline["status"] = "running"
                pipeline["finished_at"] = None
                pipeline["error"] = None
                pipeline["current_stage"] = None
                stages = pipeline.get("stages")
                if not isinstance(stages, dict):
                    stages = {}
                    pipeline["stages"] = stages
                for stage in PIPELINE_STAGES:
                    stages.setdefault(stage, _empty_stage_state())
            manifest["pipeline"] = pipeline
            repo.set_manifest(run_id, manifest)

    def _update_pipeline(self, run_id: str, mutator: Callable[[dict[str, Any]], None]) -> None:
        with session_scope(self._engine) as session:
            repo = RunRepository(session)
            run = repo.get(run_id)
            if run is None:
                raise LookupError(f"run not found: {run_id}")
            manifest = copy.deepcopy(dict(run.manifest or {}))
            pipeline = manifest.get("pipeline")
            if not isinstance(pipeline, dict):
                pipeline = {
                    "status": "running",
                    "stages": {stage: _empty_stage_state() for stage in PIPELINE_STAGES},
                }
            stages = pipeline.get("stages")
            if not isinstance(stages, dict):
                stages = {}
                pipeline["stages"] = stages
            for stage in PIPELINE_STAGES:
                stages.setdefault(stage, _empty_stage_state())
            mutator(pipeline)
            manifest["pipeline"] = pipeline
            repo.set_manifest(run_id, manifest)

    def _mark_stage_running(self, run_id: str, stage: str) -> None:
        def mutate(pipeline: dict[str, Any]) -> None:
            stages = pipeline["stages"]
            stage_index = PIPELINE_STAGES.index(stage)
            for later in PIPELINE_STAGES[stage_index + 1 :]:
                later_entry = stages[later]
                later_entry["status"] = "pending"
                later_entry["started_at"] = None
                later_entry["finished_at"] = None
                later_entry["error"] = None
            entry = stages[stage]
            entry["status"] = "running"
            entry["attempts"] = int(entry.get("attempts", 0)) + 1
            entry["started_at"] = utcnow().isoformat()
            entry["finished_at"] = None
            entry["error"] = None
            pipeline["status"] = "running"
            pipeline["current_stage"] = stage
            pipeline["finished_at"] = None
            pipeline["error"] = None

        self._update_pipeline(run_id, mutate)

    def _mark_stage_completed(self, run_id: str, stage: str) -> None:
        def mutate(pipeline: dict[str, Any]) -> None:
            entry = pipeline["stages"][stage]
            entry["status"] = "completed"
            entry["finished_at"] = utcnow().isoformat()
            entry["error"] = None
            if pipeline.get("current_stage") == stage:
                pipeline["current_stage"] = None

        self._update_pipeline(run_id, mutate)

    def _mark_stage_cancelled(self, run_id: str, stage: str, error: str) -> None:
        def mutate(pipeline: dict[str, Any]) -> None:
            entry = pipeline["stages"][stage]
            entry["status"] = "cancelled"
            entry["finished_at"] = utcnow().isoformat()
            entry["error"] = error[:2000]
            if pipeline.get("current_stage") == stage:
                pipeline["current_stage"] = None

        self._update_pipeline(run_id, mutate)

    def _mark_stage_failed(self, run_id: str, stage: str, error: str) -> None:
        def mutate(pipeline: dict[str, Any]) -> None:
            entry = pipeline["stages"][stage]
            entry["status"] = "failed"
            entry["finished_at"] = utcnow().isoformat()
            entry["error"] = error[:2000]
            pipeline["status"] = "failed"
            pipeline["current_stage"] = stage
            pipeline["finished_at"] = utcnow().isoformat()
            pipeline["error"] = error[:2000]

        self._update_pipeline(run_id, mutate)

    def _mark_pipeline_completed(self, run_id: str, *, at: datetime | None = None) -> None:
        timestamp = at or utcnow()
        finished_at = timestamp.isoformat()

        def mutate(pipeline: dict[str, Any]) -> None:
            pipeline["status"] = "completed"
            pipeline["current_stage"] = None
            pipeline["finished_at"] = finished_at
            pipeline["error"] = None

        self._update_pipeline(run_id, mutate)
        with session_scope(self._engine) as session:
            repo = RunRepository(session)
            run = repo.get(run_id)
            if run is None:
                return
            if run.status is RunStatus.RUNNING:
                repo.update_status(run_id, RunStatus.COMPLETED, at=timestamp)
            elif run.status is RunStatus.PENDING:
                repo.update_status(run_id, RunStatus.RUNNING)
                repo.update_status(run_id, RunStatus.COMPLETED, at=timestamp)

    def _mark_pipeline_failed(self, run_id: str, error: str) -> None:
        def mutate(pipeline: dict[str, Any]) -> None:
            pipeline["status"] = "failed"
            pipeline["finished_at"] = utcnow().isoformat()
            pipeline["error"] = error[:2000]

        self._update_pipeline(run_id, mutate)
        with session_scope(self._engine) as session:
            repo = RunRepository(session)
            run = repo.get(run_id)
            if run is None:
                return
            if run.status is RunStatus.RUNNING or run.status is RunStatus.PENDING:
                repo.update_status(run_id, RunStatus.FAILED, error=error)

    def _mark_pipeline_cancelled(self, run_id: str, error: str) -> None:
        def mutate(pipeline: dict[str, Any]) -> None:
            pipeline["status"] = "cancelled"
            pipeline["current_stage"] = None
            pipeline["finished_at"] = utcnow().isoformat()
            pipeline["error"] = error[:2000]

        self._update_pipeline(run_id, mutate)
        with session_scope(self._engine) as session:
            repo = RunRepository(session)
            run = repo.get(run_id)
            if run is None:
                return
            if run.status is RunStatus.RUNNING or run.status is RunStatus.PENDING:
                repo.update_status(run_id, RunStatus.CANCELLED, error=error[:2000])

    def _materialize_dossier(self, run_id: str, output_dir: Path) -> tuple[Path, Path, str, str]:
        with session_scope(self._engine) as session:
            hypotheses = HypothesisRepository(session).list_for_run(run_id)
            if not hypotheses or not isinstance(hypotheses[-1].dossier, dict):
                raise ValueError(f"run {run_id} has no dossier to materialize")
            dossier = Dossier.model_validate(hypotheses[-1].dossier)

        target_dir = output_dir / run_id
        json_path = target_dir / "dossier.json"
        markdown_path = target_dir / "dossier.md"
        json_text = dossier.model_dump_json(indent=2) + "\n"
        markdown = render_dossier_markdown(dossier)
        _atomic_write_text(json_path, json_text)
        _atomic_write_text(markdown_path, markdown)
        json_sha256 = _sha256(json_text)
        markdown_sha256 = _sha256(markdown)

        artifacts = {
            "json_path": str(json_path),
            "markdown_path": str(markdown_path),
            "json_sha256": json_sha256,
            "markdown_sha256": markdown_sha256,
        }
        with session_scope(self._engine) as session:
            repo = RunRepository(session)
            run = repo.get(run_id)
            if run is not None:
                manifest = copy.deepcopy(dict(run.manifest or {}))
                dossier_manifest = manifest.get("dossier")
                if (
                    isinstance(dossier_manifest, dict)
                    and dossier_manifest.get("artifacts") != artifacts
                ):
                    dossier_manifest["artifacts"] = artifacts
                    manifest["dossier"] = dossier_manifest
                    repo.set_manifest(run_id, manifest)
        return json_path, markdown_path, json_sha256, markdown_sha256

    def _materialize_audit_bundle(
        self,
        run_id: str,
        output_dir: Path,
        *,
        finished_at: str | None = None,
        subject_status: str | None = None,
        require_completed: bool = True,
        verify_db: bool = False,
    ) -> Path:
        try:
            bundle = build_pipeline_audit_bundle_from_db(
                self._engine,
                run_id,
                default_output_dir=output_dir,
                finished_at=finished_at,
                subject_status=subject_status,
                require_completed=require_completed,
            )
            bundle_path = output_dir / run_id / AUDIT_BUNDLE_FILENAME
            write_audit_bundle(bundle_path, bundle)
            report = verify_audit_bundle_file(
                bundle_path,
                artifact_root=bundle_path.parent,
            )
            if not report.verified:
                codes = ", ".join(report.error_codes)
                raise RuntimeError(f"audit bundle failed verification: {codes}")
            persist_pipeline_audit_metadata(
                self._engine,
                run_id,
                bundle_path=bundle_path,
                bundle=bundle,
            )
            if verify_db:
                db_report = verify_pipeline_run_audit(self._engine, run_id)
                if not db_report.verified:
                    codes = ", ".join(db_report.error_codes)
                    raise RuntimeError(f"audit bundle failed database verification: {codes}")
            return bundle_path
        except Exception as exc:
            message = str(exc)
            if not message.startswith("audit bundle failed"):
                message = f"audit bundle failed: {message}"
            raise RuntimeError(message) from exc

    def _build_result(
        self,
        *,
        run_id: str,
        config_hash: str,
        cached: bool,
        resumed: bool,
        output_dir: Path,
    ) -> PipelineResult:
        with session_scope(self._engine) as session:
            run = RunRepository(session).get(run_id)
            manifest = copy.deepcopy(dict(run.manifest or {})) if run is not None else {}
            hypotheses = HypothesisRepository(session).list_for_run(run_id)
            hypothesis = hypotheses[-1] if hypotheses else None
            bridges = BridgeRepository(session).list_ranked(run_id)
            calls = LLMCallRepository(session).list_for_run(run_id)
        pipeline = manifest.get("pipeline")
        pipeline_dict: dict[str, Any] = pipeline if isinstance(pipeline, dict) else {}
        raw_stages = pipeline_dict.get("stages")
        stages: dict[str, Any] = raw_stages if isinstance(raw_stages, dict) else {}
        stage_statuses: dict[str, str] = {}
        for stage in PIPELINE_STAGES:
            entry = stages.get(stage)
            if isinstance(entry, dict):
                stage_statuses[stage] = str(entry.get("status", "pending"))
            elif stage == "claim_extraction":
                stage_statuses[stage] = "completed"
            else:
                stage_statuses[stage] = "pending"
        dossier_manifest = manifest.get("dossier")
        dossier_manifest = dossier_manifest if isinstance(dossier_manifest, dict) else {}
        artifacts = dossier_manifest.get("artifacts")
        artifacts = artifacts if isinstance(artifacts, dict) else {}
        json_path = artifacts.get("json_path")
        markdown_path = artifacts.get("markdown_path")
        top_bridge: dict[str, Any] | None = None
        if bridges:
            top = bridges[0]
            top_bridge = {
                "entity_id": top.entity_id,
                "rank": top.rank,
                "score": top.score,
                "paper_count_a": top.paper_count_a,
                "paper_count_c": top.paper_count_c,
                "novelty_flag": top.novelty_flag,
            }
        if not json_path:
            fallback_dir = output_dir / run_id
            json_path = str(fallback_dir / "dossier.json")
            markdown_path = str(fallback_dir / "dossier.md")
        llm_usage = {
            "calls": len(calls),
            "input_tokens": sum(int(call.input_tokens or 0) for call in calls),
            "output_tokens": sum(int(call.output_tokens or 0) for call in calls),
            "cost_usd": float(sum(float(call.cost_usd or 0.0) for call in calls)),
        }
        scope_payload = manifest.get("collection_scope")
        collection_scope: CollectionScopeSnapshot | None = None
        if isinstance(scope_payload, dict):
            try:
                collection_scope = collection_scope_from_mapping(scope_payload)
            except Exception:
                collection_scope = None
        return PipelineResult(
            run_id=run_id,
            config_hash=config_hash,
            status="completed",
            cached=cached,
            resumed=resumed,
            hypothesis_id=hypothesis.id if hypothesis is not None else None,
            hypothesis=hypothesis.hypothesis_text if hypothesis is not None else None,
            confidence_score=(hypothesis.confidence_score if hypothesis is not None else None),
            novelty_score=hypothesis.novelty_score if hypothesis is not None else None,
            novelty_status=(
                hypothesis.novelty_status.value
                if hypothesis is not None and hypothesis.novelty_status is not None
                else None
            ),
            top_bridge=top_bridge,
            json_path=Path(str(json_path)),
            markdown_path=Path(str(markdown_path)),
            stages=stage_statuses,
            llm_usage=llm_usage,
            collection_scope=collection_scope,
        )

    def _run_stage(
        self,
        stage: str,
        *,
        run_id: str,
        config: RunConfig,
        clients: PipelineClients,
        output_dir: Path,
        cancel_token: CancellationToken | None = None,
    ) -> None:
        domain_profile = config.resolve_domain_profile()
        if stage == "retrieval":
            embedding_client = getattr(clients, "embedding", None)
            embed_fn = getattr(embedding_client, "embed", None)
            embedding_model = getattr(embedding_client, "model", None)
            embedding_service = (
                CachedEmbeddingService(
                    embedder=embed_fn,
                    engine=self._engine,
                    model=embedding_model if isinstance(embedding_model, str) else None,
                )
                if callable(embed_fn) and isinstance(embedding_model, str)
                else None
            )
            RetrievalStage(
                engine=self._engine,
                pubmed=clients.pubmed,
                europepmc=clients.europepmc,
                pipeline_version=config.pipeline_version,
                cancel_token=cancel_token,
                embed_fn=embed_fn if callable(embed_fn) else None,
                embedding_service=embedding_service,
            ).run_in_run(
                run_id,
                config.entity_a_text,
                config.entity_c_text,
                constraints=config.retrieval,
                query_a=QuerySpec(text=config.entity_a_text, synonyms=config.a_synonyms),
                query_c=QuerySpec(text=config.entity_c_text, synonyms=config.c_synonyms),
                retrieval_mode=config.retrieval_mode,
                seed_papers_a=config.seed_papers_a,
                seed_papers_c=config.seed_papers_c,
                seed_expansion=config.seed_expansion,
                similar_work=config.similar_work,
                collection_scope=config.collection_scope,
            )
        elif stage == "entity_extraction":
            EntityExtractionStage(
                engine=self._engine,
                pubtator=clients.pubtator,
                pipeline_version=config.pipeline_version,
                cancel_token=cancel_token,
                domain_profile=domain_profile,
            ).run(run_id, constraints=config.extraction)
        elif stage == "claim_extraction":
            ClaimExtractionStage(
                engine=self._engine,
                llm=clients.llm,
                pipeline_version=config.pipeline_version,
                cancel_token=cancel_token,
                domain_profile=domain_profile,
            ).run(run_id, constraints=config.claims)
        elif stage == "bridge_scoring":
            BridgeScoringStage(
                engine=self._engine,
                pipeline_version=config.pipeline_version,
                cancel_token=cancel_token,
                domain_profile=domain_profile,
            ).run(
                run_id,
                constraints=config.bridges,
                path_constraints=config.bridge_paths,
            )
        elif stage == "synthesis":
            SynthesisStage(
                engine=self._engine,
                llm=clients.llm,
                pipeline_version=config.pipeline_version,
                cancel_token=cancel_token,
            ).run(run_id, constraints=config.synthesis)
        elif stage == "dossier":
            DossierStage(
                engine=self._engine,
                llm=clients.llm,
                output_dir=output_dir,
                pipeline_version=config.pipeline_version,
                cancel_token=cancel_token,
                domain_profile=domain_profile,
            ).run(run_id, constraints=config.dossier)
        else:
            raise ValueError(f"unknown pipeline stage: {stage}")

    def _execute_stages(
        self,
        *,
        run_id: str,
        config: RunConfig,
        clients: PipelineClients,
        output_dir: Path,
        cancel_token: CancellationToken | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        set_cancel_token = getattr(clients.llm, "set_cancel_token", None)
        if callable(set_cancel_token):
            set_cancel_token(cancel_token)
        for stage in PIPELINE_STAGES:
            label = STAGE_LABELS.get(stage, stage)
            if self._stage_complete(run_id, stage):
                self._log.info("stage %s skipped (already completed)", stage)
                self._emit_progress(
                    progress_callback,
                    "stage_skipped",
                    f"{label} skipped (already completed)",
                    run_id=run_id,
                    stage=stage,
                    status="completed",
                )
                continue
            stage_started = False
            started = time.monotonic()
            try:
                if cancel_token is not None:
                    cancel_token.raise_if_cancelled(run_id=run_id, stage=stage)
                self._mark_stage_running(run_id, stage)
                stage_started = True
                self._emit_progress(
                    progress_callback,
                    "stage_started",
                    f"{label} started",
                    run_id=run_id,
                    stage=stage,
                    status="running",
                )
                self._run_stage(
                    stage,
                    run_id=run_id,
                    config=config,
                    clients=clients,
                    output_dir=output_dir,
                    cancel_token=cancel_token,
                )
                if not self._artifact_valid(run_id, stage):
                    raise RuntimeError(f"{stage} completed without valid artifacts")
                self._mark_stage_completed(run_id, stage)
            except PipelineCancelledError as exc:
                message = str(exc) or "cancelled by user"
                if stage_started:
                    self._mark_stage_cancelled(run_id, stage, message)
                self._mark_pipeline_cancelled(run_id, message)
                self._log.info("stage %s cancelled", stage)
                self._emit_progress(
                    progress_callback,
                    "stage_cancelled",
                    f"{label} cancelled",
                    run_id=run_id,
                    stage=stage,
                    status="cancelled",
                )
                raise PipelineCancelledError(message, run_id=run_id, stage=stage) from exc
            except Exception as exc:
                self._mark_stage_failed(run_id, stage, str(exc))
                self._mark_pipeline_failed(run_id, str(exc))
                self._log.error("stage %s failed: %s", stage, exc)
                self._emit_progress(
                    progress_callback,
                    "stage_failed",
                    f"{label} failed: {exc}",
                    run_id=run_id,
                    stage=stage,
                    status="failed",
                )
                raise PipelineError(f"{stage} failed: {exc}", run_id=run_id, stage=stage) from exc
            elapsed = time.monotonic() - started
            self._log.info(
                "stage %s completed in %.2fs",
                stage,
                elapsed,
            )
            self._emit_progress(
                progress_callback,
                "stage_completed",
                f"{label} completed in {elapsed:.1f}s",
                run_id=run_id,
                stage=stage,
                status="completed",
                data={"duration_seconds": round(elapsed, 2)},
            )

    def run(
        self,
        config: RunConfig,
        *,
        resume_run_id: str | None = None,
        force: bool = False,
        cancel_token: CancellationToken | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> PipelineResult:
        config_hash = config.fingerprint()
        output_dir = self._output_dir(config)
        run_id: str | None = None
        cached = False
        resumed = False

        if resume_run_id is not None:
            snapshot = self._read_run(resume_run_id)
            if snapshot is None:
                raise LookupError(f"run not found: {resume_run_id}")
            status, manifest = snapshot
            stored_hash = manifest.get("pipeline", {}).get("config_hash")
            if stored_hash is not None and stored_hash != config_hash:
                raise ValueError(f"run {resume_run_id} was created with a different config hash")
            if status is RunStatus.COMPLETED:
                if not self._run_complete(resume_run_id):
                    raise ValueError(f"completed run {resume_run_id} has invalid artifacts")
                run_id = resume_run_id
                cached = True
            else:
                run_id = resume_run_id
                resumed = True
        elif not force:
            with session_scope(self._engine) as session:
                matches = RunRepository(session).find_by_config_hash(config_hash)
                match_ids = [run.id for run in matches]

            for candidate_id in match_ids:
                if self._run_complete(candidate_id):
                    run_id = candidate_id
                    cached = True
                    break
            if run_id is None:
                for candidate_id in match_ids:
                    snapshot = self._read_run(candidate_id)
                    if snapshot is not None and snapshot[0] is not RunStatus.COMPLETED:
                        run_id = candidate_id
                        resumed = True
                        break

        if run_id is not None and config.collection_scope is not None:
            with session_scope(self._engine) as session:
                collection_repo = CollectionRepository(session)
                if collection_repo.get(config.collection_scope.collection_id) is not None:
                    collection_repo.add_run(config.collection_scope.collection_id, run_id)

        if run_id is None:
            run_id = self._create_run(config, config_hash)
            self._log.info(
                "created run %s (%s -> %s, config=%s)",
                run_id,
                config.entity_a_text,
                config.entity_c_text,
                config_hash[:12],
            )
            self._emit_progress(
                progress_callback,
                "run_created",
                f"Created run {run_id[:8]} ({config.entity_a_text} → {config.entity_c_text})",
                run_id=run_id,
                status="running",
                data={"config_hash": config_hash},
            )
        elif cached:
            self._log.info("reusing completed run %s (config=%s)", run_id, config_hash[:12])
            self._emit_progress(
                progress_callback,
                "run_cached",
                f"Reusing cached completed run {run_id[:8]}",
                run_id=run_id,
                status="completed",
                data={"config_hash": config_hash},
            )
        else:
            self._prepare_resume_run(run_id, config, config_hash)
            self._log.info("resuming run %s (config=%s)", run_id, config_hash[:12])
            self._emit_progress(
                progress_callback,
                "run_resumed",
                f"Resuming run {run_id[:8]}",
                run_id=run_id,
                status="running",
                data={"config_hash": config_hash},
            )

        if cached:
            self._materialize_dossier(run_id, output_dir)
            try:
                self._materialize_audit_bundle(
                    run_id,
                    output_dir,
                    require_completed=True,
                    verify_db=True,
                )
            except RuntimeError as exc:
                raise PipelineError(str(exc), run_id=run_id, stage="audit") from exc
            result = self._build_result(
                run_id=run_id,
                config_hash=config_hash,
                cached=True,
                resumed=False,
                output_dir=output_dir,
            )
            self._emit_progress(
                progress_callback,
                "run_completed",
                f"Cached run {run_id[:8]} is ready",
                run_id=run_id,
                status="completed",
                data={"cached": True},
            )
            return result

        clients: PipelineClients | None = None
        try:
            clients = self._clients_factory(self._settings, self._engine, config)
            self._execute_stages(
                run_id=run_id,
                config=config,
                clients=clients,
                output_dir=output_dir,
                cancel_token=cancel_token,
                progress_callback=progress_callback,
            )
            self._emit_progress(
                progress_callback,
                "message",
                "Writing dossier artifacts",
                run_id=run_id,
                stage="dossier",
                status="running",
            )
            self._materialize_dossier(run_id, output_dir)
            finished_at = utcnow()
            self._materialize_audit_bundle(
                run_id,
                output_dir,
                finished_at=finished_at.isoformat(),
                subject_status="completed",
                require_completed=False,
            )
            self._mark_pipeline_completed(run_id, at=finished_at)
            self._emit_progress(
                progress_callback,
                "run_completed",
                f"Run {run_id[:8]} completed successfully",
                run_id=run_id,
                status="completed",
            )
        except PipelineCancelledError:
            self._emit_progress(
                progress_callback,
                "run_cancelled",
                f"Run {run_id[:8]} cancelled",
                run_id=run_id,
                status="cancelled",
            )
            raise
        except PipelineError as exc:
            self._emit_progress(
                progress_callback,
                "run_failed",
                f"Run {run_id[:8]} failed: {exc}",
                run_id=run_id,
                stage=exc.stage,
                status="failed",
            )
            raise
        except Exception as exc:
            self._mark_pipeline_failed(run_id, str(exc))
            self._log.error("pipeline failed: %s", exc)
            self._emit_progress(
                progress_callback,
                "run_failed",
                f"Run {run_id[:8]} failed: {exc}",
                run_id=run_id,
                status="failed",
            )
            raise PipelineError(str(exc), run_id=run_id, stage="pipeline") from exc
        finally:
            if clients is not None:
                clients.close()

        self._log.info("run %s completed (cached=%s, resumed=%s)", run_id, cached, resumed)
        return self._build_result(
            run_id=run_id,
            config_hash=config_hash,
            cached=False,
            resumed=resumed,
            output_dir=output_dir,
        )
