"""Evaluation runner over the full Synapse pipeline."""

from __future__ import annotations

import copy
import re
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from synapse import __version__
from synapse.config import Settings
from synapse.core.bridges import BridgeConstraints
from synapse.core.dossier import Dossier
from synapse.core.queries import RetrievalConstraints
from synapse.db.base import RunPaperSide, utcnow
from synapse.db.engine import session_scope
from synapse.db.models import (
    Entity,
    EntityAlias,
    LLMCall,
    Mention,
    Paper,
    RunPaper,
)
from synapse.db.repositories import (
    BridgeRepository,
    HypothesisRepository,
    LLMCallRepository,
    PaperRepository,
    RunRepository,
)
from synapse.eval.cases import GoldenCase, select_cases
from synapse.eval.metrics import (
    EVAL_METHODOLOGY_VERSION,
    EVAL_SCHEMA_VERSION,
    BridgeEntry,
    EvalCaseResult,
    EvaluationMetrics,
    EvaluationReport,
    aggregate_metrics,
    collect_emitted_pmids,
    compute_reproducibility_hash,
    covered_golden_concepts,
    evaluate_citations,
    is_novelty_false_positive,
    match_golden_concepts,
)
from synapse.eval.report import write_evaluation_report
from synapse.pipeline.config import (
    PIPELINE_VERSION,
    LLMRunOverrides,
    RunConfig,
    code_versions,
)
from synapse.pipeline.runner import PipelineError, PipelineResult, PipelineRunner


class EvaluationBudget(BaseModel):
    max_llm_calls: int | None = Field(default=None, ge=1)
    max_llm_tokens: int | None = Field(default=None, ge=1)
    max_cost_usd: float | None = Field(default=None, ge=0)
    model: str | None = None
    critic_model: str | None = None


def build_case_run_config(
    case: GoldenCase,
    *,
    output_dir: Path,
    budget: EvaluationBudget | None = None,
) -> RunConfig:
    retrieval = RetrievalConstraints(
        before_year=case.before_year,
        after_year=case.after_year,
        max_papers_per_side=case.max_papers_per_side,
        max_search_ids=case.max_search_ids,
        max_direct_ids=case.max_direct_ids,
        citation_check_limit=case.citation_check_limit,
    )
    bridges = BridgeConstraints(top_k=case.bridge_top_k)
    max_calls = case.llm_max_calls
    max_cost = case.llm_max_cost_usd
    model = None
    critic_model = None
    max_tokens = None
    if budget is not None:
        if budget.max_llm_calls is not None:
            max_calls = budget.max_llm_calls
        if budget.max_llm_tokens is not None:
            max_tokens = budget.max_llm_tokens
        if budget.max_cost_usd is not None:
            max_cost = budget.max_cost_usd
        model = budget.model
        critic_model = budget.critic_model
    return RunConfig(
        entity_a_text=case.entity_a_text,
        entity_c_text=case.entity_c_text,
        a_synonyms=case.a_synonyms,
        c_synonyms=case.c_synonyms,
        retrieval=retrieval,
        bridges=bridges,
        llm=LLMRunOverrides(
            model=model,
            critic_model=critic_model,
            max_calls=max_calls,
            max_tokens=max_tokens,
            max_cost_usd=max_cost,
        ),
        output_dir=output_dir / "runs",
    )


_GIT_HASH_RE = re.compile(r"^[0-9a-fA-F]{40,64}$")


def _resolve_git_dir(repo_root: Path) -> Path | None:
    dot_git = repo_root / ".git"
    try:
        if dot_git.is_dir():
            return dot_git
        if dot_git.is_file():
            content = dot_git.read_text(encoding="utf-8").strip()
            if not content.startswith("gitdir:"):
                return None
            raw_path = content.split(":", 1)[1].strip()
            if not raw_path:
                return None
            git_dir = Path(raw_path)
            return git_dir if git_dir.is_absolute() else (repo_root / git_dir).resolve()
    except OSError:
        return None
    return None


def _read_git_ref(git_dir: Path, common_dir: Path, ref: str) -> str | None:
    candidates = [git_dir / ref, common_dir / ref]
    for path in candidates:
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if value:
            return value
    packed_refs = common_dir / "packed-refs"
    try:
        lines = packed_refs.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "^")):
            continue
        parts = stripped.split()
        if len(parts) == 2 and parts[1] == ref:
            return parts[0]
    return None


def _git_commit(repo_root: Path | None = None) -> str | None:
    root = repo_root or Path(__file__).resolve().parents[3]
    git_dir = _resolve_git_dir(root)
    if git_dir is None:
        return None
    common_dir = git_dir
    commondir_file = git_dir / "commondir"
    try:
        if commondir_file.is_file():
            raw_common = commondir_file.read_text(encoding="utf-8").strip()
            if raw_common:
                common_dir = (git_dir / raw_common).resolve()
    except OSError:
        return None
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if head.startswith("ref:"):
        ref = head.split(":", 1)[1].strip()
        commit = _read_git_ref(git_dir, common_dir, ref)
    else:
        commit = head
    if commit is None or not _GIT_HASH_RE.fullmatch(commit):
        return None
    return commit


class EvaluationRunner:
    def __init__(
        self,
        *,
        engine: Engine,
        settings: Settings,
        output_dir: Path,
        k: int = 10,
        clients_factory: Any | None = None,
    ) -> None:
        if k < 1:
            raise ValueError("k must be positive")
        self._engine = engine
        self._settings = settings
        self._output_dir = Path(output_dir)
        self._k = k
        self._clients_factory = clients_factory

    def _pipeline_runner(self) -> PipelineRunner:
        kwargs: dict[str, Any] = {"engine": self._engine, "settings": self._settings}
        if self._clients_factory is not None:
            kwargs["clients_factory"] = self._clients_factory
        return PipelineRunner(**kwargs)

    def _llm_totals(self) -> tuple[int, float]:
        with session_scope(self._engine) as session:
            count = session.scalar(select(func.count()).select_from(LLMCall))
            cost = session.scalar(select(func.coalesce(func.sum(LLMCall.cost_usd), 0.0)))
        return int(count or 0), float(cost or 0.0)

    def _run_usage(self, run_id: str | None) -> tuple[int, int, int, float]:
        if run_id is None:
            return 0, 0, 0, 0.0
        with session_scope(self._engine) as session:
            calls = LLMCallRepository(session).list_for_run(run_id)
        return (
            len(calls),
            sum(int(call.input_tokens or 0) for call in calls),
            sum(int(call.output_tokens or 0) for call in calls),
            float(sum(float(call.cost_usd or 0.0) for call in calls)),
        )

    def _collect_case_evidence(
        self, *, run_id: str, result: PipelineResult, case: GoldenCase
    ) -> EvalCaseResult:
        with session_scope(self._engine) as session:
            run = RunRepository(session).get(run_id)
            manifest = copy.deepcopy(dict(run.manifest or {})) if run is not None else {}
            hypotheses = HypothesisRepository(session).list_for_run(run_id)
            hypothesis = hypotheses[-1] if hypotheses else None
            dossier = (
                Dossier.model_validate(hypothesis.dossier)
                if hypothesis is not None and isinstance(hypothesis.dossier, dict)
                else None
            )
            bridge_rows = BridgeRepository(session).list_ranked(run_id)
            entity_ids = [row.entity_id for row in bridge_rows]
            entities = (
                {
                    entity.entity_id: entity
                    for entity in session.scalars(
                        select(Entity).where(Entity.entity_id.in_(entity_ids))
                    )
                }
                if entity_ids
                else {}
            )
            aliases: dict[str, list[str]] = {}
            if entity_ids:
                alias_rows = session.execute(
                    select(EntityAlias.entity_id, EntityAlias.alias).where(
                        EntityAlias.entity_id.in_(entity_ids)
                    )
                ).all()
                for entity_id, alias in alias_rows:
                    aliases.setdefault(str(entity_id), []).append(str(alias))

            paper_ids_a = RunRepository(session).get_paper_ids(run_id, RunPaperSide.A)
            paper_ids_c = RunRepository(session).get_paper_ids(run_id, RunPaperSide.C)
            corpus_ids = sorted(set(paper_ids_a) | set(paper_ids_c))
            corpus_papers = PaperRepository(session).get_many(corpus_ids)
            corpus_pmids: set[str] = set()
            for paper in corpus_papers:
                pmid = (paper.pmid or paper.source_id).strip()
                if pmid:
                    corpus_pmids.add(pmid)
            known_rows = session.execute(select(Paper.pmid, Paper.source_id)).all()
            known_pmids: set[str] = set()
            for pmid_row, source_id in known_rows:
                if pmid_row:
                    known_pmids.add(str(pmid_row))
                if source_id:
                    known_pmids.add(str(source_id))

            mentioned_rows: list[tuple[str, str]] = []
            if corpus_ids:
                raw_mentioned_rows = session.execute(
                    select(Entity.entity_id, Entity.name)
                    .join(Mention, Mention.entity_id == Entity.entity_id)
                    .join(RunPaper, RunPaper.paper_id == Mention.paper_id)
                    .where(
                        RunPaper.run_id == run_id,
                        RunPaper.side.in_([RunPaperSide.A, RunPaperSide.C]),
                    )
                    .distinct()
                ).all()
                mentioned_rows = [(str(row[0]), str(row[1])) for row in raw_mentioned_rows]
            mentioned_ids = [entity_id for entity_id, _ in mentioned_rows]
            vocab_aliases: dict[str, list[str]] = {}
            if mentioned_ids:
                vocab_alias_rows = session.execute(
                    select(EntityAlias.entity_id, EntityAlias.alias).where(
                        EntityAlias.entity_id.in_(mentioned_ids)
                    )
                ).all()
                for entity_id, alias in vocab_alias_rows:
                    vocab_aliases.setdefault(str(entity_id), []).append(str(alias))
            vocabulary = [
                (str(entity_id), str(name), tuple(vocab_aliases.get(str(entity_id), [])))
                for entity_id, name in mentioned_rows
            ]

        bridge_entries = [
            BridgeEntry(
                rank=int(row.rank),
                entity_id=row.entity_id,
                name=entities[row.entity_id].name if row.entity_id in entities else row.entity_id,
                score=float(row.score),
                paper_count_a=int(row.paper_count_a),
                paper_count_c=int(row.paper_count_c),
                aliases=tuple(aliases.get(row.entity_id, [])),
            )
            for row in bridge_rows
        ]
        match_summary = match_golden_concepts(bridge_entries, case, k=self._k)
        covered = covered_golden_concepts(vocabulary, case.golden_concepts)
        unmatched = sorted({concept.id for concept in case.golden_concepts} - set(covered))

        if dossier is not None:
            emitted = collect_emitted_pmids(dossier)
            dossier_citations = {citation.pmid for citation in dossier.citations}
            citation_eval = evaluate_citations(
                emitted_pmids=emitted,
                corpus_pmids=corpus_pmids,
                known_pmids=known_pmids,
                dossier_citation_pmids=dossier_citations,
            )
            verification = {
                "synthesis_passed": dossier.provenance.verification.synthesis.passed,
                "critic_verdict": dossier.provenance.critic.verdict,
                "protocol_passed": dossier.provenance.verification.protocol.passed,
            }
        else:
            citation_eval = evaluate_citations(
                emitted_pmids=[],
                corpus_pmids=corpus_pmids,
                known_pmids=known_pmids,
                dossier_citation_pmids=set(),
            )
            verification = {}

        novelty_status = (
            hypothesis.novelty_status.value
            if hypothesis is not None and hypothesis.novelty_status is not None
            else None
        )
        disjointness_raw = manifest.get("disjointness")
        disjointness_raw = disjointness_raw if isinstance(disjointness_raw, dict) else {}
        citation_raw = disjointness_raw.get("citation")
        citation_raw = citation_raw if isinstance(citation_raw, dict) else {}
        disjointness = {
            "direct_cooccurrence_count": int(
                disjointness_raw.get("direct_cooccurrence_count") or 0
            ),
            "direct_ratio": float(disjointness_raw.get("direct_ratio") or 0.0),
            "overlap_count": int(disjointness_raw.get("overlap_count") or 0),
            "status": str(disjointness_raw.get("status") or "unknown"),
            "citation_cross_link_count": int(citation_raw.get("cross_link_count") or 0),
            "citation_error": citation_raw.get("error"),
        }
        llm_calls, input_tokens, output_tokens, run_cost = self._run_usage(run_id)
        return EvalCaseResult(
            case_id=case.id,
            entity_a=case.entity_a_text,
            entity_c=case.entity_c_text,
            before_year=case.before_year,
            positive=case.positive,
            expected_novel=case.expected_novel,
            status="completed",
            run_id=run_id,
            config_hash=result.config_hash,
            cached=result.cached,
            resumed=result.resumed,
            recovery_at_k=match_summary.recovery_at_k,
            first_hit_rank=match_summary.first_hit_rank,
            concept_recall_at_k=match_summary.concept_recall_at_k,
            golden_concepts_in_corpus=covered,
            unmatched_golden_concepts=unmatched,
            top_bridges=match_summary.top_bridges,
            novelty_status=novelty_status,
            novelty_score=hypothesis.novelty_score if hypothesis is not None else None,
            confidence_score=(hypothesis.confidence_score if hypothesis is not None else None),
            novelty_false_positive=is_novelty_false_positive(case, novelty_status),
            disjointness=disjointness,
            citations_checked=citation_eval.checked_pmids,
            citation_valid_count=citation_eval.valid_pmids,
            citation_validity=citation_eval.citation_validity,
            citations_traceable=citation_eval.citations_traceable,
            traceability_rate=citation_eval.traceability_rate,
            traceable_count=citation_eval.traceable_count,
            invalid_pmids=citation_eval.invalid_pmids,
            verification=verification,
            llm_calls=llm_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            run_cost_usd=run_cost,
            wall_time_seconds=None,
            hypothesis=result.hypothesis,
            dossier_json_path=str(result.json_path) if result.json_path is not None else None,
            dossier_markdown_path=(
                str(result.markdown_path) if result.markdown_path is not None else None
            ),
        )

    def run(
        self,
        *,
        case_ids: list[str] | tuple[str, ...] | None = None,
        fresh: bool = False,
        budget: EvaluationBudget | None = None,
    ) -> EvaluationReport:
        cases = select_cases(case_ids)
        runner = self._pipeline_runner()
        results: list[EvalCaseResult] = []
        for case in cases:
            config = build_case_run_config(
                case,
                output_dir=self._output_dir,
                budget=budget,
            )
            _, cost_before = self._llm_totals()
            started = time.monotonic()
            try:
                result = runner.run(config, force=fresh)
                elapsed = time.monotonic() - started
                case_result = self._collect_case_evidence(
                    run_id=result.run_id, result=result, case=case
                )
                case_result = case_result.model_copy(
                    update={
                        "wall_time_seconds": elapsed,
                        "incremental_cost_usd": max(0.0, self._llm_totals()[1] - cost_before),
                    }
                )
            except Exception as exc:
                elapsed = time.monotonic() - started
                run_id = exc.run_id if isinstance(exc, PipelineError) else None
                llm_calls, input_tokens, output_tokens, run_cost = self._run_usage(run_id)
                _, cost_after = self._llm_totals()
                case_result = EvalCaseResult(
                    case_id=case.id,
                    entity_a=case.entity_a_text,
                    entity_c=case.entity_c_text,
                    before_year=case.before_year,
                    positive=case.positive,
                    expected_novel=case.expected_novel,
                    status="failed",
                    error=str(exc),
                    run_id=run_id,
                    config_hash=config.fingerprint(),
                    cached=False,
                    resumed=False,
                    novelty_false_positive=None if case.positive else False,
                    llm_calls=llm_calls,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    run_cost_usd=run_cost,
                    incremental_cost_usd=max(0.0, cost_after - cost_before),
                    wall_time_seconds=elapsed,
                )
            results.append(case_result)

        ordered_results = sorted(results, key=lambda item: item.case_id)
        metrics: EvaluationMetrics = aggregate_metrics(ordered_results, k=self._k)
        case_definitions = {case.id: case for case in cases}
        provenance: dict[str, Any] = {
            "package_version": __version__,
            "pipeline_version": PIPELINE_VERSION,
            "evaluation_schema_version": EVAL_SCHEMA_VERSION,
            "methodology_version": EVAL_METHODOLOGY_VERSION,
            "code_versions": code_versions(),
            "base_llm_model": self._settings.llm.model,
            "base_critic_model": self._settings.llm.critic_model,
        }
        reproducibility_hash = compute_reproducibility_hash(
            cases=ordered_results,
            metrics=metrics,
            case_definitions=case_definitions,
            k=self._k,
            provenance=provenance,
        )
        report = EvaluationReport(
            generated_at=utcnow().isoformat(),
            package_version=__version__,
            git_commit=_git_commit(),
            k=self._k,
            metrics=metrics,
            cases=ordered_results,
            case_definitions=case_definitions,
            provenance=provenance,
            reproducibility_hash=reproducibility_hash,
        )
        report = EvaluationReport.model_validate(report.model_dump(mode="json"))
        write_evaluation_report(report, self._output_dir)
        return report
