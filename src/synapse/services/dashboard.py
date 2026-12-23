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
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy.engine import Engine

from synapse.cancellation import CancellationToken, PipelineCancelledError
from synapse.config import Settings, ensure_runtime_dirs, get_settings
from synapse.core.dossier import Dossier, render_dossier_markdown
from synapse.core.queries import RetrievalConstraints
from synapse.core.seeds import (
    RetrievalMode,
    SeedExpansionConstraints,
    parse_seed_expansion_directions,
    parse_seed_lines,
)
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import Hypothesis, Run
from synapse.db.repositories import HypothesisRepository, RunRepository
from synapse.pipeline.clients import PipelineClients
from synapse.pipeline.config import LLMRunOverrides, RunConfig
from synapse.pipeline.runner import PIPELINE_STAGES, PipelineError, PipelineRunner

ClientsFactory = Callable[[Settings, Engine, RunConfig], PipelineClients]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunRequest(_StrictModel):
    """User-supplied inputs for launching a pipeline run."""

    entity_a: str = ""
    entity_c: str = ""
    retrieval_mode: RetrievalMode = RetrievalMode.ENTITY_PAIR
    seed_a_text: str = ""
    seed_c_text: str = ""
    seed_expansion: Literal["both", "references", "citations", "none"] = "both"
    seed_max_hops: int = Field(default=1, ge=1, le=3)
    seed_results_per_seed: int = Field(default=25, ge=1, le=500)
    before_year: int | None = None
    max_papers_per_side: int = Field(default=200, ge=1)
    max_llm_calls: int = Field(default=8, ge=1)
    max_cost_usd: float = Field(default=1.0, ge=0.0)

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


class SeedResolution(_StrictModel):
    """Resolved seed-paper entry exposed to the dashboard."""

    input: str
    resolved_pmid: str | None = None
    status: str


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
    retrieval_warnings: list[str] = Field(default_factory=list)


class RunLaunchResult(_StrictModel):
    """Outcome of a dashboard-triggered pipeline launch."""

    success: bool
    run_id: str | None = None
    cached: bool = False
    cancelled: bool = False
    error: str | None = None
    detail: RunDetail | None = None


JobState = Literal["running", "completed", "failed", "cancelled"]


class RunJobStatus(_StrictModel):
    """Snapshot of a background dashboard pipeline job."""

    job_id: str
    state: JobState
    cancel_requested: bool = False
    run_id: str | None = None
    cached: bool = False
    error: str | None = None
    detail: RunDetail | None = None


@dataclass
class _BackgroundJob:
    job_id: str
    token: CancellationToken
    done: threading.Event = field(default_factory=threading.Event)
    state: JobState = "running"
    result: RunLaunchResult | None = None


_JOBS: dict[str, _BackgroundJob] = {}
_JOBS_LOCK = threading.Lock()


def _job_status_locked(job: _BackgroundJob) -> RunJobStatus:
    result = job.result
    return RunJobStatus(
        job_id=job.job_id,
        state=job.state,
        cancel_requested=job.token.is_cancelled,
        run_id=result.run_id if result is not None else None,
        cached=result.cached if result is not None else False,
        error=result.error if result is not None else None,
        detail=result.detail if result is not None else None,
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
    seed_count = 0
    for key in ("seed_papers_a", "seed_papers_c"):
        seeds = config_data.get(key)
        if isinstance(seeds, list):
            seed_count += len(seeds)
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
            raw_warnings = manifest.get("retrieval_warnings")
            retrieval_warnings = (
                [str(item) for item in raw_warnings if isinstance(item, str)]
                if isinstance(raw_warnings, list)
                else []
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
                retrieval_warnings=retrieval_warnings,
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
            max_hops=request.seed_max_hops,
            max_results_per_seed=request.seed_results_per_seed,
        )
        return RunConfig(
            entity_a_text=request.entity_a,
            entity_c_text=request.entity_c,
            retrieval_mode=request.retrieval_mode,
            seed_papers_a=seeds_a,
            seed_papers_c=seeds_c,
            seed_expansion=expansion,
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
    ) -> RunLaunchResult:
        try:
            result = self._get_runner().run(config, cancel_token=cancel_token)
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

    def _run_job(self, job: _BackgroundJob, config: RunConfig) -> None:
        outcome = self._execute_config(config, job.token)
        if outcome.cancelled:
            state: JobState = "cancelled"
        elif outcome.success:
            state = "completed"
        else:
            state = "failed"
        with _JOBS_LOCK:
            job.result = outcome
            job.state = state
            job.done.set()

    def start_run(self, request: RunRequest) -> RunJobStatus:
        try:
            config = self._build_config(request)
        except (LookupError, ValueError) as exc:
            return RunJobStatus(job_id="", state="failed", error=str(exc))
        job_id = str(uuid4())
        job = _BackgroundJob(job_id=job_id, token=CancellationToken())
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
        with _JOBS_LOCK:
            return _job_status_locked(job)

    def get_job(self, job_id: str) -> RunJobStatus | None:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            if job is None:
                return None
            return _job_status_locked(job)

    def cancel_job(self, job_id: str) -> RunJobStatus | None:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            if job is None:
                return None
            if job.state == "running":
                job.token.cancel()
            return _job_status_locked(job)

    def wait_for_job(self, job_id: str, timeout: float | None = None) -> RunJobStatus | None:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
        if job is None:
            return None
        job.done.wait(timeout)
        with _JOBS_LOCK:
            return _job_status_locked(job)


def create_dashboard_service(settings: Settings | None = None) -> DashboardService:
    """Build a dashboard service backed by the configured database."""
    resolved = settings or get_settings()
    ensure_runtime_dirs(resolved)
    run_migrations(resolved.db.url)
    engine = create_db_engine(resolved.db.url)
    return DashboardService(engine=engine, settings=resolved)
