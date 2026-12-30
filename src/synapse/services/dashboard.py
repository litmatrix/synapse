"""Application service for the Streamlit dashboard.

All database access, dossier validation, run configuration, and pipeline
execution live here so the UI remains a thin rendering layer.
"""

from __future__ import annotations

import contextlib
import copy
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy.engine import Engine

from synapse.cancellation import CancellationToken, PipelineCancelledError
from synapse.config import Settings, ensure_runtime_dirs, get_settings
from synapse.core.bridge_paths import BridgePath
from synapse.core.citation_map import (
    CitationMapView,
    ClusterMode,
    MapBridge,
    MapCitationEdge,
    MapPaper,
    build_citation_map,
)
from synapse.core.claims import ClaimExtractionConstraints
from synapse.core.corpus_scope import (
    CollectionScopeSnapshot,
    collection_scope_from_mapping,
)
from synapse.core.diff import DiffQuery, DiffReport
from synapse.core.dossier import Dossier, render_dossier_markdown
from synapse.core.queries import RetrievalConstraints
from synapse.core.seeds import (
    RetrievalMode,
    SeedExpansionConstraints,
    parse_seed_expansion_directions,
    parse_seed_lines,
)
from synapse.core.similar_work import (
    SimilarWorkConstraints,
    parse_similar_work_methods,
)
from synapse.db.base import utcnow
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import Hypothesis, Run
from synapse.db.repositories import (
    BridgePathRepository,
    BridgeRepository,
    CitationRepository,
    EntityRepository,
    HypothesisRepository,
    LLMCallRepository,
    PaperRepository,
    RunRepository,
    SimilarWorkRepository,
)
from synapse.pipeline.clients import PipelineClients
from synapse.pipeline.config import LLMRunOverrides, RunConfig
from synapse.pipeline.logging import configure_logging
from synapse.pipeline.progress import STAGE_LABELS, PipelineProgressEvent
from synapse.pipeline.runner import PIPELINE_STAGES, PipelineError, PipelineRunner
from synapse.services.collection_scope import resolve_collection_scope
from synapse.services.diff import build_pipeline_run_diff
from synapse.services.evidence_trail import (
    EvidenceTrailQuery,
    EvidenceTrailView,
    build_pipeline_evidence_trail,
)

ClientsFactory = Callable[[Settings, Engine, RunConfig], PipelineClients]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunRequest(_StrictModel):
    """User-supplied inputs for launching a pipeline run."""

    entity_a: str = ""
    entity_c: str = ""
    domain_profile: str = "biomedical"
    retrieval_mode: RetrievalMode = RetrievalMode.ENTITY_PAIR
    seed_a_text: str = ""
    seed_c_text: str = ""
    seed_expansion: Literal["both", "references", "citations", "none"] = "both"
    seed_max_hops: int = Field(default=1, ge=1, le=3)
    seed_results_per_seed: int = Field(default=25, ge=1, le=500)
    citation_max_depth: int | None = Field(default=None, ge=1, le=3)
    citation_max_frontier: int = Field(default=50, ge=1, le=500)
    citation_max_nodes: int = Field(default=500, ge=1, le=5000)
    citation_max_edges: int = Field(default=5000, ge=1, le=50000)
    citation_max_paths: int = Field(default=1000, ge=1, le=10000)
    citation_max_paths_per_target: int = Field(default=2, ge=1, le=10)
    citation_max_lookups: int = Field(default=500, ge=1, le=10000)
    citation_chase_entity_roots: bool = False
    similar_work: bool | None = None
    similar_methods: str = "both"
    similar_max_anchors: int = Field(default=10, ge=1, le=100)
    similar_max_neighbors: int = Field(default=50, ge=1, le=500)
    similar_max_lookups: int = Field(default=100, ge=0, le=1000)
    similar_max_candidates: int = Field(default=100, ge=1, le=500)
    similar_max_candidates_total: int = Field(default=200, ge=1, le=1000)
    similar_min_shared: int = Field(default=1, ge=1, le=100)
    similar_min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    similar_bibliographic_weight: float = Field(default=1.0, ge=0.0)
    similar_co_citation_weight: float = Field(default=1.0, ge=0.0)
    similar_embedding_weight: float = Field(default=0.5, ge=0.0)
    similar_include_query_anchors: bool = True
    claim_extraction: bool = False
    max_claims_per_document: int = Field(default=20, ge=1)
    claim_max_batches_per_document: int = Field(default=4, ge=1)
    before_year: int | None = None
    max_papers_per_side: int = Field(default=200, ge=1)
    max_llm_calls: int = Field(default=8, ge=1)
    max_cost_usd: float = Field(default=1.0, ge=0.0)
    collection_id: str | None = Field(default=None, max_length=64)
    project_id: str | None = Field(default=None, max_length=64)

    @field_validator("entity_a", "entity_c")
    @classmethod
    def _strip_entity(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def _validate_entity_inputs(self) -> RunRequest:
        if self.retrieval_mode is RetrievalMode.ENTITY_PAIR and (
            not self.entity_a or not self.entity_c
        ):
            raise ValueError("entity_a and entity_c must not be empty")
        if self.retrieval_mode is RetrievalMode.HYBRID and (not self.entity_a or not self.entity_c):
            raise ValueError("hybrid retrieval mode requires entity_a and entity_c labels")
        if self.collection_id is not None and self.project_id is not None:
            raise ValueError("collection_id and project_id are mutually exclusive")
        return self


class RunListItem(_StrictModel):
    """Compact run summary used for selection and listings."""

    run_id: str
    entity_a: str
    entity_c: str
    status: str
    created_at: str | None = None
    confidence_score: float | None = None
    novelty_score: float | None = None
    novelty_status: str | None = None
    has_dossier: bool = False
    error: str | None = None
    retrieval_mode: str = "entity_pair"
    seed_count: int = 0
    domain_profile: str = "biomedical"
    collection_scope: CollectionScopeSnapshot | None = None


class SeedResolution(_StrictModel):
    """Resolved seed-paper entry exposed to the dashboard."""

    input: str
    resolved_pmid: str | None = None
    status: str


class CitationPathView(_StrictModel):
    """Bounded discovery path exposed to dashboard provenance."""

    path_kind: str
    side: str | None = None
    root_pmid: str
    target_pmid: str
    depth: int
    nodes: list[str] = Field(default_factory=list)
    directions: list[str] = Field(default_factory=list)
    steps: list[dict[str, Any]] = Field(default_factory=list)
    path_hash: str


class SimilarWorkCandidateView(_StrictModel):
    """Bounded method-level Similar Work candidate exposed to provenance."""

    side: str | None = None
    anchor_pmid: str
    candidate_pmid: str
    method: str
    score: float
    rank: int = 0
    shared_neighbor_count: int = 0
    shared_neighbors: list[str] = Field(default_factory=list)
    component_scores: dict[str, float] = Field(default_factory=dict)
    status: str = "candidate"
    exclusion_reason: str | None = None


class RunDetail(_StrictModel):
    """Validated run detail with stage states, dossier, and artifact paths."""

    summary: RunListItem
    stages: dict[str, str]
    dossier: Dossier | None = None
    dossier_error: str | None = None
    dossier_json_path: str | None = None
    dossier_markdown_path: str | None = None
    retrieval_mode: str = "entity_pair"
    seeds: dict[str, list[SeedResolution]] = Field(default_factory=dict)
    expansion: dict[str, Any] = Field(default_factory=dict)
    citation_graph: dict[str, Any] = Field(default_factory=dict)
    citation_paths: list[CitationPathView] = Field(default_factory=list)
    similar_work: dict[str, Any] = Field(default_factory=dict)
    similar_candidates: list[SimilarWorkCandidateView] = Field(default_factory=list)
    bridge_paths: list[BridgePath] = Field(default_factory=list)
    bridge_paths_manifest: dict[str, Any] = Field(default_factory=dict)
    scoring_provenance: dict[str, Any] = Field(default_factory=dict)
    retrieval_warnings: list[str] = Field(default_factory=list)
    domain_profile: str = "biomedical"
    domain_profile_version: str = "1"


class RunLaunchResult(_StrictModel):
    """Outcome of a dashboard-triggered pipeline launch."""

    success: bool
    run_id: str | None = None
    cached: bool = False
    cancelled: bool = False
    error: str | None = None
    detail: RunDetail | None = None


JobState = Literal["running", "completed", "failed", "cancelled"]


class RunEvent(_StrictModel):
    """A timestamped progress event emitted during a pipeline run."""

    timestamp: str
    kind: str
    message: str
    stage: str | None = None


class StageProgress(_StrictModel):
    """Progress snapshot for one pipeline stage."""

    name: str
    label: str
    status: str
    attempts: int = 0
    started_at: str | None = None
    finished_at: str | None = None
    duration_seconds: float | None = None
    error: str | None = None
    summary: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class RunProgress(_StrictModel):
    """Aggregated live progress for a background pipeline run."""

    run_id: str
    status: str
    retrieval_mode: str = "entity_pair"
    current_stage: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    elapsed_seconds: float | None = None
    completed_stages: int = 0
    total_stages: int = 6
    progress_ratio: float = 0.0
    stages: list[StageProgress] = Field(default_factory=list)
    events: list[RunEvent] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_cost_usd: float = 0.0
    llm_budget_calls: int | None = None
    llm_budget_cost_usd: float | None = None


class RunJobStatus(_StrictModel):
    """Snapshot of a background dashboard pipeline job."""

    job_id: str
    state: JobState
    cancel_requested: bool = False
    run_id: str | None = None
    cached: bool = False
    error: str | None = None
    detail: RunDetail | None = None
    progress: RunProgress | None = None


@dataclass
class _BackgroundJob:
    job_id: str
    token: CancellationToken
    config_hash: str = ""
    started_at: str = field(default_factory=lambda: utcnow().isoformat())
    done: threading.Event = field(default_factory=threading.Event)
    state: JobState = "running"
    run_id: str | None = None
    events: list[RunEvent] = field(default_factory=list)
    result: RunLaunchResult | None = None


@dataclass(frozen=True)
class _JobSnapshot:
    job_id: str
    state: JobState
    cancel_requested: bool
    config_hash: str
    started_at: str
    run_id: str | None
    events: tuple[RunEvent, ...]
    result: RunLaunchResult | None


_JOBS: dict[str, _BackgroundJob] = {}
_JOBS_LOCK = threading.Lock()


def _snapshot_job_locked(job: _BackgroundJob) -> _JobSnapshot:
    result = job.result
    run_id = job.run_id or (result.run_id if result is not None else None)
    return _JobSnapshot(
        job_id=job.job_id,
        state=job.state,
        cancel_requested=job.token.is_cancelled,
        config_hash=job.config_hash,
        started_at=job.started_at,
        run_id=run_id,
        events=tuple(job.events),
        result=result,
    )


def _prune_terminal_jobs_locked() -> None:
    if len(_JOBS) < 100:
        return
    terminal = [
        job_id for job_id, job in _JOBS.items() if job.state != "running" and job.done.is_set()
    ]
    while len(_JOBS) >= 100 and terminal:
        _JOBS.pop(terminal.pop(0), None)


def _manifest_sections(manifest: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    pipeline = manifest.get("pipeline")
    pipeline_dict = pipeline if isinstance(pipeline, dict) else {}
    dossier = manifest.get("dossier")
    dossier_dict = dossier if isinstance(dossier, dict) else {}
    return pipeline_dict, dossier_dict


def _build_list_item(
    run: Run,
    hypothesis: Hypothesis | None,
    pipeline: dict[str, Any],
) -> RunListItem:
    dossier = hypothesis.dossier if hypothesis is not None else None
    has_dossier = isinstance(dossier, dict) and dossier.get("schema_version") == "dossier-v1"
    pipeline_error = pipeline.get("error")
    error = run.error or (pipeline_error if isinstance(pipeline_error, str) else None)
    novelty_status = (
        hypothesis.novelty_status.value
        if hypothesis is not None and hypothesis.novelty_status is not None
        else None
    )
    snapshot = run.config_snapshot if isinstance(run.config_snapshot, Mapping) else {}
    raw_config = snapshot.get("config") if isinstance(snapshot, Mapping) else None
    config_data = raw_config if isinstance(raw_config, Mapping) else {}
    raw_mode = config_data.get("retrieval_mode")
    retrieval_mode = str(raw_mode) if isinstance(raw_mode, str) and raw_mode else "entity_pair"
    raw_domain = config_data.get("domain_profile")
    domain_profile = str(raw_domain) if isinstance(raw_domain, str) and raw_domain else "biomedical"
    seed_count = 0
    for key in ("seed_papers_a", "seed_papers_c"):
        seeds = config_data.get(key)
        if isinstance(seeds, list):
            seed_count += len(seeds)
    collection_scope: CollectionScopeSnapshot | None = None
    raw_scope = config_data.get("collection_scope")
    if isinstance(raw_scope, Mapping):
        try:
            collection_scope = collection_scope_from_mapping(raw_scope)
        except Exception:
            collection_scope = None
    return RunListItem(
        run_id=run.id,
        entity_a=run.entity_a_text,
        entity_c=run.entity_c_text,
        status=run.status.value,
        created_at=run.created_at.isoformat() if run.created_at is not None else None,
        confidence_score=hypothesis.confidence_score if hypothesis is not None else None,
        novelty_score=hypothesis.novelty_score if hypothesis is not None else None,
        novelty_status=novelty_status,
        has_dossier=has_dossier,
        error=error,
        retrieval_mode=retrieval_mode,
        seed_count=seed_count,
        domain_profile=domain_profile,
        collection_scope=collection_scope,
    )


def _stage_statuses(stages: dict[str, Any]) -> dict[str, str]:
    statuses: dict[str, str] = {}
    for stage in PIPELINE_STAGES:
        entry = stages.get(stage)
        if isinstance(entry, dict):
            statuses[stage] = str(entry.get("status", "pending"))
        else:
            statuses[stage] = "pending"
    return statuses


def _parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _duration_seconds(started_at: str | None, finished_at: str | None) -> float | None:
    start = _parse_timestamp(started_at)
    end = _parse_timestamp(finished_at)
    if start is None or end is None:
        return None
    return round(max(0.0, (end - start).total_seconds()), 2)


def _stage_progress_summary(
    stage: str,
    manifest: dict[str, Any],
) -> tuple[str | None, dict[str, Any]]:
    if stage == "retrieval":
        entity_a = manifest.get("entity_a")
        entity_c = manifest.get("entity_c")
        entity_a = entity_a if isinstance(entity_a, dict) else {}
        entity_c = entity_c if isinstance(entity_c, dict) else {}
        if not entity_a and not entity_c:
            return None, {}
        papers_a = len(entity_a.get("included_pmids") or [])
        papers_c = len(entity_c.get("included_pmids") or [])
        mode = str(manifest.get("retrieval_mode") or "entity_pair")
        raw_seeds = manifest.get("seeds")
        seed_map = raw_seeds if isinstance(raw_seeds, dict) else {}
        resolved_seeds = 0
        unresolved_seeds = 0
        for side in ("A", "C"):
            entries = seed_map.get(side)
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                if entry.get("resolved_pmid"):
                    resolved_seeds += 1
                else:
                    unresolved_seeds += 1
        raw_expansion = manifest.get("expansion")
        expansion_map = raw_expansion if isinstance(raw_expansion, dict) else {}
        expansion_candidates = 0
        for side in ("A", "C"):
            side_manifest = expansion_map.get(side)
            if isinstance(side_manifest, dict):
                expansion_candidates += int(side_manifest.get("candidate_count") or 0)
        raw_warnings = manifest.get("retrieval_warnings")
        warning_count = len(raw_warnings) if isinstance(raw_warnings, list) else 0
        parts = [f"{mode}: A {papers_a} papers", f"C {papers_c} papers"]
        if resolved_seeds or unresolved_seeds:
            parts.append(f"{resolved_seeds} seeds resolved")
        if unresolved_seeds:
            parts.append(f"{unresolved_seeds} unresolved")
        if warning_count:
            parts.append(f"{warning_count} warnings")
        details = {
            "mode": mode,
            "papers_a": papers_a,
            "papers_c": papers_c,
            "seeds_resolved": resolved_seeds,
            "seeds_unresolved": unresolved_seeds,
            "expansion_candidates": expansion_candidates,
            "warnings": warning_count,
        }
        return " · ".join(parts), details

    if stage == "entity_extraction":
        section = manifest.get("entity_extraction")
        if not isinstance(section, dict):
            return None, {}
        counts = section.get("counts")
        counts = counts if isinstance(counts, dict) else {}
        annotated = section.get("annotated_pmids")
        annotated_count = len(annotated) if isinstance(annotated, list) else 0
        entities = int(counts.get("entities_upserted") or 0)
        mentions = int(counts.get("mentions_upserted") or 0)
        pairs = int(counts.get("cooccurrence_pairs") or 0)
        summary = (
            f"{annotated_count} papers annotated · {entities} entities · "
            f"{mentions} mentions · {pairs} co-occurrence pairs"
        )
        details = dict(counts)
        details["annotated_papers"] = annotated_count
        return summary, details

    if stage == "claim_extraction":
        section = manifest.get("claim_extraction")
        if not isinstance(section, dict):
            return None, {}
        enabled = bool(section.get("enabled", False))
        counts = section.get("counts")
        counts = counts if isinstance(counts, dict) else {}
        if not enabled:
            return "disabled", {
                "enabled": False,
                "skip_reason": section.get("skip_reason"),
            }
        summary = (
            f"{int(counts.get('claims_extracted') or 0)} claims · "
            f"{int(counts.get('evidence_spans_extracted') or 0)} evidence spans · "
            f"{int(counts.get('rejected_items') or 0)} rejected"
        )
        details = dict(counts)
        details.update(
            {
                "enabled": True,
                "papers_cached": counts.get("papers_cached"),
                "rejected_counts": section.get("rejected_counts", {}),
            }
        )
        return summary, details

    if stage == "bridge_scoring":
        section = manifest.get("bridge_scoring")
        if not isinstance(section, dict):
            return None, {}
        counts = section.get("counts")
        counts = counts if isinstance(counts, dict) else {}
        corpus = section.get("corpus")
        corpus = corpus if isinstance(corpus, dict) else {}
        stored = int(counts.get("bridges_stored") or 0)
        scored = int(counts.get("candidates_scored") or 0)
        path_section = section.get("bridge_paths")
        path_section = path_section if isinstance(path_section, dict) else {}
        path_counts = path_section.get("counts")
        path_counts = path_counts if isinstance(path_counts, dict) else {}
        paths_stored = int(path_counts.get("paths_stored") or 0)
        summary = f"{stored} bridges stored from {scored} candidates · {paths_stored} bridge paths"
        details = dict(counts)
        details.update(
            {
                "paths_stored": paths_stored,
                "communities": path_counts.get("communities", 0),
                "paths_truncated": bool(path_section.get("truncated", False)),
                "papers_a": corpus.get("papers_a"),
                "papers_c": corpus.get("papers_c"),
                "background_papers": corpus.get("background_papers"),
            }
        )
        return summary, details

    if stage == "synthesis":
        section = manifest.get("synthesis")
        if not isinstance(section, dict):
            return None, {}
        attempts = section.get("attempts")
        attempts = attempts if isinstance(attempts, dict) else {}
        critic = section.get("critic")
        critic = critic if isinstance(critic, dict) else {}
        verdict = critic.get("verdict")
        llm = section.get("llm")
        llm = llm if isinstance(llm, dict) else {}
        summary = (
            f"{int(attempts.get('synthesis') or 0)} synthesis attempts · critic {verdict or 'n/a'}"
        )
        details = {
            "attempts": dict(attempts),
            "critic_verdict": verdict,
            "section_status": section.get("status"),
            "llm": dict(llm),
        }
        return summary, details

    if stage == "dossier":
        section = manifest.get("dossier")
        if not isinstance(section, dict):
            return None, {}
        confidence = section.get("confidence_score")
        novelty = section.get("novelty_score")
        novelty_status = section.get("novelty_status")
        if confidence is not None and novelty is not None:
            summary = (
                f"Confidence {float(confidence):.1f} · Novelty {float(novelty):.1f}"
                f" ({novelty_status or 'unknown'})"
            )
        else:
            summary = str(section.get("status") or "completed")
        return summary, {
            "confidence_score": confidence,
            "novelty_score": novelty,
            "novelty_status": novelty_status,
            "section_status": section.get("status"),
        }

    return None, {}


class DashboardService:
    """Read dossiers and launch runs for the dashboard."""

    def __init__(
        self,
        *,
        engine: Engine,
        settings: Settings,
        clients_factory: ClientsFactory | None = None,
    ) -> None:
        self._engine = engine
        self._settings = settings
        self._clients_factory = clients_factory
        self._runner: PipelineRunner | None = None

    def _get_runner(self) -> PipelineRunner:
        if self._runner is None:
            self._runner = PipelineRunner(
                engine=self._engine,
                settings=self._settings,
                clients_factory=self._clients_factory,
            )
        return self._runner

    def list_runs(self, limit: int = 50) -> list[RunListItem]:
        with session_scope(self._engine) as session:
            run_repo = RunRepository(session)
            hypothesis_repo = HypothesisRepository(session)
            items: list[RunListItem] = []
            for run in run_repo.list_runs(limit=limit):
                hypotheses = hypothesis_repo.list_for_run(run.id)
                hypothesis = hypotheses[-1] if hypotheses else None
                manifest = copy.deepcopy(dict(run.manifest or {}))
                pipeline, _ = _manifest_sections(manifest)
                items.append(_build_list_item(run, hypothesis, pipeline))
            return items

    def get_run(self, run_id: str) -> RunDetail:
        with session_scope(self._engine) as session:
            run = RunRepository(session).get(run_id)
            if run is None:
                raise LookupError(f"run not found: {run_id}")
            hypotheses = HypothesisRepository(session).list_for_run(run_id)
            hypothesis = hypotheses[-1] if hypotheses else None
            manifest = copy.deepcopy(dict(run.manifest or {}))
            pipeline, dossier_manifest = _manifest_sections(manifest)
            summary = _build_list_item(run, hypothesis, pipeline)
            stages = _stage_statuses(pipeline.get("stages", {}))

            dossier: Dossier | None = None
            dossier_error: str | None = None
            if hypothesis is None:
                dossier_error = "This run does not have a hypothesis or dossier yet."
            elif not isinstance(hypothesis.dossier, dict):
                dossier_error = "This run does not have a finalized dossier yet."
            else:
                try:
                    dossier = Dossier.model_validate(hypothesis.dossier)
                except Exception as exc:
                    dossier_error = f"Stored dossier could not be validated: {exc}"

            artifacts = dossier_manifest.get("artifacts")
            artifact_paths = artifacts if isinstance(artifacts, dict) else {}
            json_path = artifact_paths.get("json_path")
            markdown_path = artifact_paths.get("markdown_path")

            raw_mode = manifest.get("retrieval_mode")
            retrieval_mode = (
                str(raw_mode) if isinstance(raw_mode, str) and raw_mode else summary.retrieval_mode
            )
            raw_seeds = manifest.get("seeds")
            seed_map = raw_seeds if isinstance(raw_seeds, dict) else {}
            seeds: dict[str, list[SeedResolution]] = {}
            for side in ("A", "C"):
                entries = seed_map.get(side)
                if not isinstance(entries, list):
                    continue
                resolutions: list[SeedResolution] = []
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    input_value = entry.get("input")
                    status_value = entry.get("status")
                    resolved = entry.get("resolved_pmid")
                    if not isinstance(input_value, str) or not isinstance(status_value, str):
                        continue
                    resolutions.append(
                        SeedResolution(
                            input=input_value,
                            resolved_pmid=resolved if isinstance(resolved, str) else None,
                            status=status_value,
                        )
                    )
                seeds[side] = resolutions
            raw_expansion = manifest.get("expansion")
            expansion = copy.deepcopy(raw_expansion) if isinstance(raw_expansion, dict) else {}
            raw_citation_graph = manifest.get("citation_graph")
            citation_graph = (
                copy.deepcopy(raw_citation_graph) if isinstance(raw_citation_graph, dict) else {}
            )
            citation_path_models = CitationRepository(session).get_paths(run_id, limit=25)
            citation_paths = [
                CitationPathView(
                    path_kind=path.path_kind,
                    side=path.side,
                    root_pmid=path.root_pmid,
                    target_pmid=path.target_pmid,
                    depth=path.depth,
                    nodes=list(path.nodes),
                    directions=[step.direction for step in path.steps],
                    steps=[step.model_dump(mode="json") for step in path.steps],
                    path_hash=path.path_hash,
                )
                for path in citation_path_models
            ]
            raw_similar_work = manifest.get("similar_work")
            similar_work = (
                copy.deepcopy(raw_similar_work) if isinstance(raw_similar_work, dict) else {}
            )
            similar_candidate_models = SimilarWorkRepository(session).get_candidates(
                run_id, limit=100
            )
            similar_candidates = [
                SimilarWorkCandidateView(
                    side=candidate.side,
                    anchor_pmid=candidate.anchor_pmid,
                    candidate_pmid=candidate.candidate_pmid,
                    method=candidate.method,
                    score=candidate.score,
                    rank=candidate.rank,
                    shared_neighbor_count=candidate.shared_neighbor_count,
                    shared_neighbors=list(candidate.shared_neighbors),
                    component_scores=dict(candidate.component_scores),
                    status=candidate.status,
                    exclusion_reason=candidate.exclusion_reason,
                )
                for candidate in similar_candidate_models
            ]
            bridge_paths = BridgePathRepository(session).get_paths(run_id, limit=25)
            raw_bridge_scoring = manifest.get("bridge_scoring")
            bridge_paths_manifest: dict[str, Any] = {}
            if isinstance(raw_bridge_scoring, dict):
                raw_bridge_paths = raw_bridge_scoring.get("bridge_paths")
                if isinstance(raw_bridge_paths, dict):
                    bridge_paths_manifest = copy.deepcopy(raw_bridge_paths)
            scoring_provenance: dict[str, Any] = {}
            for key in (
                "validation_template",
                "scoring_profile_hash",
                "scoring_thresholds",
            ):
                if key in dossier_manifest:
                    scoring_provenance[key] = copy.deepcopy(dossier_manifest[key])
            if dossier is not None:
                scoring_provenance.setdefault(
                    "validation_template", dossier.provenance.validation_template
                )
                scoring_provenance.setdefault(
                    "scoring_profile_hash", dossier.provenance.scoring_profile_hash
                )
                scoring_provenance.setdefault(
                    "scoring_thresholds", dict(dossier.provenance.scoring_thresholds)
                )
            raw_warnings = manifest.get("retrieval_warnings")
            retrieval_warnings = (
                [str(item) for item in raw_warnings if isinstance(item, str)]
                if isinstance(raw_warnings, list)
                else []
            )
            raw_profile_version = pipeline.get("domain_profile_version")
            profile_version = (
                str(raw_profile_version)
                if isinstance(raw_profile_version, str) and raw_profile_version
                else "1"
            )
            return RunDetail(
                summary=summary,
                stages=stages,
                dossier=dossier,
                dossier_error=dossier_error,
                dossier_json_path=json_path if isinstance(json_path, str) else None,
                dossier_markdown_path=markdown_path if isinstance(markdown_path, str) else None,
                retrieval_mode=retrieval_mode,
                seeds=seeds,
                expansion=expansion,
                citation_graph=citation_graph,
                citation_paths=citation_paths,
                similar_work=similar_work,
                similar_candidates=similar_candidates,
                bridge_paths=bridge_paths,
                bridge_paths_manifest=bridge_paths_manifest,
                scoring_provenance=scoring_provenance,
                retrieval_warnings=retrieval_warnings,
                domain_profile=summary.domain_profile,
                domain_profile_version=profile_version,
            )

    def get_evidence_trail(
        self,
        run_id: str,
        *,
        query: EvidenceTrailQuery | None = None,
    ) -> EvidenceTrailView:
        """Return bounded claim→quote→document→graph evidence for a pipeline run."""
        return build_pipeline_evidence_trail(self._engine, run_id, query)

    def diff_runs(
        self,
        left_run_id: str,
        right_run_id: str,
        *,
        query: DiffQuery | None = None,
    ) -> DiffReport:
        """Return a deterministic diff and reproducibility assessment for two runs."""
        return build_pipeline_run_diff(self._engine, left_run_id, right_run_id, query)

    def get_citation_map(
        self,
        run_id: str,
        *,
        cluster_mode: ClusterMode = "citation",
        include_authors: bool = True,
        include_bridges: bool = True,
        year_from: int | None = None,
        year_to: int | None = None,
        top_bridges: int = 10,
    ) -> CitationMapView:
        if year_from is not None and year_to is not None and year_from > year_to:
            raise ValueError("year_from must be less than or equal to year_to")
        with session_scope(self._engine) as session:
            run_repo = RunRepository(session)
            if run_repo.get(run_id) is None:
                raise LookupError(f"run not found: {run_id}")
            run_papers = run_repo.get_papers(run_id)
            paper_repo = PaperRepository(session)
            paper_by_id = {
                paper.id: paper
                for paper in paper_repo.get_many([row.paper_id for row in run_papers])
            }
            papers: list[MapPaper] = []
            for run_paper in run_papers:
                paper = paper_by_id.get(run_paper.paper_id)
                if paper is None:
                    continue
                pmid = (paper.pmid or paper.source_id).strip()
                if not pmid:
                    continue
                papers.append(
                    MapPaper(
                        pmid=pmid,
                        title=paper.title,
                        authors=tuple(paper.authors or []),
                        journal=paper.journal,
                        pub_year=paper.pub_year,
                        doi=paper.doi,
                        side=run_paper.side.value,
                        in_corpus=True,
                    )
                )
            citation_edges = [
                MapCitationEdge(
                    citing_pmid=edge.citing_pmid,
                    cited_pmid=edge.cited_pmid,
                    discovered_via=edge.discovered_via,
                    first_hop=edge.first_hop,
                    first_root_pmid=edge.first_root_pmid,
                    record_metadata=dict(edge.record_metadata),
                )
                for edge in CitationRepository(session).get_edges(run_id)
            ]
            bridges: list[MapBridge] = []
            if include_bridges:
                entity_repo = EntityRepository(session)
                for row in BridgeRepository(session).list_ranked(run_id):
                    entity = entity_repo.get(row.entity_id)
                    details = dict(row.details or {})
                    raw_pmids_a = details.get("pmids_a")
                    raw_pmids_c = details.get("pmids_c")
                    pmids_a = (
                        tuple(str(value) for value in raw_pmids_a if value)
                        if isinstance(raw_pmids_a, list)
                        else ()
                    )
                    pmids_c = (
                        tuple(str(value) for value in raw_pmids_c if value)
                        if isinstance(raw_pmids_c, list)
                        else ()
                    )
                    entity_type = (
                        entity.entity_type.value
                        if entity is not None
                        else str(details.get("entity_type") or "OTHER")
                    )
                    bridges.append(
                        MapBridge(
                            entity_id=row.entity_id,
                            name=entity.name if entity is not None else row.entity_id,
                            entity_type=entity_type,
                            rank=int(row.rank),
                            score=float(row.score),
                            paper_count_a=int(row.paper_count_a),
                            paper_count_c=int(row.paper_count_c),
                            novelty_flag=bool(row.novelty_flag),
                            pmids_a=pmids_a,
                            pmids_c=pmids_c,
                        )
                    )
        return build_citation_map(
            run_id,
            papers=papers,
            citation_edges=citation_edges,
            bridges=bridges,
            cluster_mode=cluster_mode,
            include_authors=include_authors,
            include_bridges=include_bridges,
            year_from=year_from,
            year_to=year_to,
            top_bridges=top_bridges,
        )

    def get_latest_completed(self) -> RunDetail | None:
        for item in self.list_runs():
            if item.status == "completed":
                return self.get_run(item.run_id)
        return None

    def _require_dossier(self, run_id: str) -> tuple[RunDetail, Dossier]:
        detail = self.get_run(run_id)
        if detail.dossier is None:
            raise ValueError(detail.dossier_error or f"run {run_id} has no dossier")
        return detail, detail.dossier

    def get_dossier_json(self, run_id: str) -> str:
        detail, dossier = self._require_dossier(run_id)
        if detail.dossier_json_path is not None:
            path = Path(detail.dossier_json_path)
            try:
                if path.is_file():
                    return path.read_text(encoding="utf-8")
            except OSError:
                pass
        return dossier.model_dump_json(indent=2) + "\n"

    def get_dossier_markdown(self, run_id: str) -> str:
        detail, dossier = self._require_dossier(run_id)
        if detail.dossier_markdown_path is not None:
            path = Path(detail.dossier_markdown_path)
            try:
                if path.is_file():
                    return path.read_text(encoding="utf-8")
            except OSError:
                pass
        return render_dossier_markdown(dossier)

    def _build_config(self, request: RunRequest) -> RunConfig:
        retrieval = RetrievalConstraints(
            before_year=request.before_year,
            max_papers_per_side=request.max_papers_per_side,
        )
        seeds_a = parse_seed_lines(request.seed_a_text)
        seeds_c = parse_seed_lines(request.seed_c_text)
        expansion = SeedExpansionConstraints(
            directions=parse_seed_expansion_directions(request.seed_expansion),
            max_hops=request.citation_max_depth or request.seed_max_hops,
            max_results_per_seed=request.seed_results_per_seed,
            max_nodes_per_hop=request.citation_max_frontier,
            max_nodes_total=request.citation_max_nodes,
            max_edges_total=request.citation_max_edges,
            max_paths_total=request.citation_max_paths,
            max_paths_per_target=request.citation_max_paths_per_target,
            max_lookups_total=request.citation_max_lookups,
            chase_entity_roots=request.citation_chase_entity_roots,
        )
        similar = SimilarWorkConstraints(
            enabled=request.similar_work,
            methods=parse_similar_work_methods(request.similar_methods),
            max_anchors_per_side=request.similar_max_anchors,
            max_neighbors_per_anchor=request.similar_max_neighbors,
            max_two_hop_lookups_per_side=request.similar_max_lookups,
            max_candidates_per_side=request.similar_max_candidates,
            max_candidates_total=request.similar_max_candidates_total,
            min_shared_neighbors=request.similar_min_shared,
            min_similarity_score=request.similar_min_score,
            bibliographic_coupling_weight=request.similar_bibliographic_weight,
            co_citation_weight=request.similar_co_citation_weight,
            embedding_weight=request.similar_embedding_weight,
            include_query_hits_as_anchors=request.similar_include_query_anchors,
        )
        collection_scope: CollectionScopeSnapshot | None = None
        if request.collection_id is not None or request.project_id is not None:
            collection_scope = resolve_collection_scope(
                self._engine,
                collection_id=request.collection_id,
                project_id=request.project_id,
                purpose="pipeline",
            )
        return RunConfig(
            entity_a_text=request.entity_a,
            entity_c_text=request.entity_c,
            domain_profile=request.domain_profile,
            collection_scope=collection_scope,
            retrieval_mode=request.retrieval_mode,
            seed_papers_a=seeds_a,
            seed_papers_c=seeds_c,
            seed_expansion=expansion,
            similar_work=similar,
            claims=ClaimExtractionConstraints(
                enabled=request.claim_extraction,
                max_claims_per_document=request.max_claims_per_document,
                max_batches_per_document=request.claim_max_batches_per_document,
            ),
            retrieval=retrieval,
            llm=LLMRunOverrides(
                max_calls=request.max_llm_calls,
                max_cost_usd=request.max_cost_usd,
            ),
            output_dir=self._settings.report_dir,
        )

    def _safe_detail(self, run_id: str | None) -> RunDetail | None:
        if run_id is None:
            return None
        with contextlib.suppress(LookupError):
            return self.get_run(run_id)
        return None

    def _execute_config(
        self,
        config: RunConfig,
        cancel_token: CancellationToken | None,
        progress_callback: Callable[[PipelineProgressEvent], None] | None = None,
    ) -> RunLaunchResult:
        try:
            result = self._get_runner().run(
                config,
                cancel_token=cancel_token,
                progress_callback=progress_callback,
            )
            return RunLaunchResult(
                success=True,
                run_id=result.run_id,
                cached=result.cached,
                detail=self.get_run(result.run_id),
            )
        except PipelineCancelledError as exc:
            return RunLaunchResult(
                success=False,
                run_id=exc.run_id,
                cancelled=True,
                error=str(exc) or "cancelled by user",
                detail=self._safe_detail(exc.run_id),
            )
        except PipelineError as exc:
            return RunLaunchResult(
                success=False,
                run_id=exc.run_id,
                error=str(exc),
                detail=self._safe_detail(exc.run_id),
            )
        except (LookupError, ValueError) as exc:
            return RunLaunchResult(success=False, error=str(exc))

    def run_pipeline(self, request: RunRequest) -> RunLaunchResult:
        try:
            config = self._build_config(request)
        except (LookupError, ValueError) as exc:
            return RunLaunchResult(success=False, error=str(exc))
        return self._execute_config(config, None)

    def _find_run_id_for_job(self, snapshot: _JobSnapshot) -> str | None:
        if snapshot.run_id is not None:
            return snapshot.run_id
        if not snapshot.config_hash:
            return None
        with session_scope(self._engine) as session:
            matches = RunRepository(session).find_by_config_hash(snapshot.config_hash)
            for run in matches:
                if run.status.value in {"pending", "running"}:
                    return run.id
            if matches:
                return matches[0].id
        return None

    def _build_run_progress(
        self,
        run_id: str,
        snapshot: _JobSnapshot,
    ) -> RunProgress | None:
        with session_scope(self._engine) as session:
            run = RunRepository(session).get(run_id)
            if run is None:
                return None
            manifest = copy.deepcopy(dict(run.manifest or {}))
            llm_calls = LLMCallRepository(session).list_for_run(run_id)
            run_status = run.status.value
            started_at = run.started_at or run.created_at
            finished_at = run.finished_at
            run_created_at = run.created_at.isoformat() if run.created_at is not None else None
            run_started_iso = run.started_at.isoformat() if run.started_at is not None else None
            run_finished_iso = run.finished_at.isoformat() if run.finished_at is not None else None
            raw_config = (
                run.config_snapshot.get("config")
                if isinstance(run.config_snapshot, Mapping)
                else None
            )
            config_data = raw_config if isinstance(raw_config, Mapping) else {}
            configured_mode = config_data.get("retrieval_mode")

        pipeline = manifest.get("pipeline")
        pipeline = pipeline if isinstance(pipeline, dict) else {}
        raw_stages = pipeline.get("stages")
        raw_stages = raw_stages if isinstance(raw_stages, dict) else {}
        current_stage = pipeline.get("current_stage")
        current_stage = current_stage if isinstance(current_stage, str) else None

        stages: list[StageProgress] = []
        for stage in PIPELINE_STAGES:
            entry = raw_stages.get(stage)
            stage_data = entry if isinstance(entry, dict) else {}
            status = str(stage_data.get("status") or "pending")
            attempts = int(stage_data.get("attempts") or 0)
            stage_started = stage_data.get("started_at")
            stage_started = stage_started if isinstance(stage_started, str) else None
            stage_finished = stage_data.get("finished_at")
            stage_finished = stage_finished if isinstance(stage_finished, str) else None
            stage_error = stage_data.get("error")
            stage_error = stage_error if isinstance(stage_error, str) else None
            summary, details = _stage_progress_summary(stage, manifest)
            stages.append(
                StageProgress(
                    name=stage,
                    label=STAGE_LABELS.get(stage, stage),
                    status=status,
                    attempts=attempts,
                    started_at=stage_started,
                    finished_at=stage_finished,
                    duration_seconds=_duration_seconds(stage_started, stage_finished),
                    error=stage_error,
                    summary=summary,
                    details=details,
                )
            )

        completed_stages = sum(1 for stage in stages if stage.status == "completed")
        total_stages = len(stages)
        progress_ratio = round(completed_stages / total_stages, 3) if total_stages else 0.0
        elapsed_seconds: float | None = None
        if started_at is not None:
            end_time = finished_at
            if end_time is None and run_status == "running":
                end_time = utcnow()
            if end_time is not None:
                elapsed_seconds = round(max(0.0, (end_time - started_at).total_seconds()), 1)

        retrieval_mode = manifest.get("retrieval_mode")
        if not isinstance(retrieval_mode, str) or not retrieval_mode:
            retrieval_mode = (
                str(configured_mode)
                if isinstance(configured_mode, str) and configured_mode
                else "entity_pair"
            )
        raw_warnings = manifest.get("retrieval_warnings")
        warnings = (
            [str(item) for item in raw_warnings if isinstance(item, str)]
            if isinstance(raw_warnings, list)
            else []
        )

        run_config = pipeline.get("run_config")
        run_config = run_config if isinstance(run_config, dict) else {}
        llm_overrides = run_config.get("llm")
        llm_overrides = llm_overrides if isinstance(llm_overrides, dict) else {}
        budget_calls = llm_overrides.get("max_calls")
        budget_cost = llm_overrides.get("max_cost_usd")
        llm_budget_calls = (
            int(budget_calls)
            if isinstance(budget_calls, int) and not isinstance(budget_calls, bool)
            else self._settings.llm.max_calls
        )
        llm_budget_cost_usd = (
            float(budget_cost)
            if isinstance(budget_cost, int | float) and not isinstance(budget_cost, bool)
            else self._settings.llm.max_cost_usd
        )

        return RunProgress(
            run_id=run_id,
            status=run_status,
            retrieval_mode=retrieval_mode,
            current_stage=current_stage,
            started_at=run_started_iso or run_created_at,
            finished_at=run_finished_iso,
            elapsed_seconds=elapsed_seconds,
            completed_stages=completed_stages,
            total_stages=total_stages,
            progress_ratio=progress_ratio,
            stages=stages,
            events=list(snapshot.events),
            warnings=warnings,
            llm_calls=len(llm_calls),
            llm_input_tokens=sum(int(call.input_tokens or 0) for call in llm_calls),
            llm_output_tokens=sum(int(call.output_tokens or 0) for call in llm_calls),
            llm_cost_usd=round(sum(float(call.cost_usd or 0.0) for call in llm_calls), 6),
            llm_budget_calls=llm_budget_calls,
            llm_budget_cost_usd=llm_budget_cost_usd,
        )

    def _status_from_snapshot(self, snapshot: _JobSnapshot) -> RunJobStatus:
        result = snapshot.result
        run_id = self._find_run_id_for_job(snapshot)
        progress = self._build_run_progress(run_id, snapshot) if run_id is not None else None
        return RunJobStatus(
            job_id=snapshot.job_id,
            state=snapshot.state,
            cancel_requested=snapshot.cancel_requested,
            run_id=run_id,
            cached=result.cached if result is not None else False,
            error=result.error if result is not None else None,
            detail=result.detail if result is not None else None,
            progress=progress,
        )

    def _run_job(self, job: _BackgroundJob, config: RunConfig) -> None:
        def on_progress(event: PipelineProgressEvent) -> None:
            with _JOBS_LOCK:
                if event.run_id is not None and job.run_id is None:
                    job.run_id = event.run_id
                job.events.append(
                    RunEvent(
                        timestamp=event.timestamp,
                        kind=event.kind,
                        message=event.message,
                        stage=event.stage,
                    )
                )
                if len(job.events) > 200:
                    job.events = job.events[-200:]

        outcome = self._execute_config(config, job.token, on_progress)
        if outcome.cancelled:
            state: JobState = "cancelled"
        elif outcome.success:
            state = "completed"
        else:
            state = "failed"
        with _JOBS_LOCK:
            job.result = outcome
            if outcome.run_id is not None:
                job.run_id = outcome.run_id
            job.state = state
            job.done.set()

    def start_run(self, request: RunRequest) -> RunJobStatus:
        try:
            config = self._build_config(request)
        except (LookupError, ValueError) as exc:
            return RunJobStatus(job_id="", state="failed", error=str(exc))
        job_id = str(uuid4())
        job = _BackgroundJob(
            job_id=job_id,
            token=CancellationToken(),
            config_hash=config.fingerprint(),
        )
        with _JOBS_LOCK:
            _prune_terminal_jobs_locked()
            _JOBS[job_id] = job
        thread = threading.Thread(
            target=self._run_job,
            args=(job, config),
            name=f"synapse-run-{job_id[:8]}",
            daemon=True,
        )
        thread.start()
        status = self.get_job(job_id)
        if status is not None:
            return status
        return RunJobStatus(job_id=job_id, state="running")

    def get_job(self, job_id: str) -> RunJobStatus | None:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            if job is None:
                return None
            snapshot = _snapshot_job_locked(job)
        return self._status_from_snapshot(snapshot)

    def cancel_job(self, job_id: str) -> RunJobStatus | None:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            if job is None:
                return None
            if job.state == "running":
                job.token.cancel()
            snapshot = _snapshot_job_locked(job)
        return self._status_from_snapshot(snapshot)

    def wait_for_job(self, job_id: str, timeout: float | None = None) -> RunJobStatus | None:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
        if job is None:
            return None
        job.done.wait(timeout)
        return self.get_job(job_id)


def create_dashboard_service(settings: Settings | None = None) -> DashboardService:
    """Build a dashboard service backed by the configured database."""
    resolved = settings or get_settings()
    configure_logging(resolved.log_level)
    ensure_runtime_dirs(resolved)
    run_migrations(resolved.db.url)
    engine = create_db_engine(resolved.db.url)
    return DashboardService(engine=engine, settings=resolved)
