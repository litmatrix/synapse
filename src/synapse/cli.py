"""Command-line interface for Synapse."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer
from pydantic import ValidationError
from rich.console import Console

from synapse import __version__
from synapse.config import get_settings
from synapse.core.bridges import BridgeConstraints
from synapse.core.dossier import DossierConstraints
from synapse.core.queries import RetrievalConstraints
from synapse.core.seeds import (
    RetrievalMode,
    SeedExpansionConstraints,
    SeedPaper,
    parse_seed_expansion_directions,
)
from synapse.core.synthesis import SynthesisConstraints
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.repositories import RunRepository
from synapse.eval.metrics import EvaluationReport
from synapse.eval.runner import EvaluationBudget, EvaluationRunner
from synapse.pipeline.config import LLMRunOverrides, RunConfig
from synapse.pipeline.logging import configure_logging
from synapse.pipeline.runner import PipelineError, PipelineResult, PipelineRunner

console = Console()
summary_console = Console(highlight=False, soft_wrap=True)

app = typer.Typer(
    name="synapse",
    help="Autonomous literature-based discovery agent.",
    add_completion=False,
)


@app.callback(invoke_without_command=True)
def _callback(
    ctx: typer.Context,
    version: bool = typer.Option(
        False,
        "--version",
        help="Show the version and exit.",
        is_eager=True,
    ),
) -> None:
    if version:
        typer.echo(f"synapse {__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()


@app.command()
def config() -> None:
    """Print the resolved configuration with secrets redacted."""
    settings = get_settings()
    console.print_json(data=settings.model_dump(mode="json"))


def _optional_updates(**values: Any) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


def _resolve_retrieval_mode(
    value: str | None,
    *,
    entity_a: str | None,
    entity_c: str | None,
    seed_a: list[str] | None,
    seed_c: list[str] | None,
) -> RetrievalMode:
    if value is not None:
        return RetrievalMode(value.strip().casefold().replace("-", "_"))
    has_seeds = bool(seed_a or seed_c)
    has_entities = bool(entity_a and entity_c)
    if has_seeds:
        return RetrievalMode.HYBRID if has_entities else RetrievalMode.SEED_PAPERS
    return RetrievalMode.ENTITY_PAIR


def _build_run_config(
    *,
    entity_a: str | None,
    entity_c: str | None,
    domain_profile: str | None,
    retrieval_mode: str | None,
    seed_a: list[str] | None,
    seed_c: list[str] | None,
    seed_expansion: str | None,
    seed_max_hops: int | None,
    seed_results_per_seed: int | None,
    a_synonyms: list[str] | None,
    c_synonyms: list[str] | None,
    before_year: int | None,
    after_year: int | None,
    max_papers: int | None,
    max_search_ids: int | None,
    max_direct_ids: int | None,
    include_mesh: bool,
    citation_check_limit: int | None,
    max_direct_overlap_ratio: float | None,
    bridge_top_k: int | None,
    bridge_max_candidates: int | None,
    synthesis_max_evidence: int | None,
    synthesis_max_repairs: int | None,
    max_chain_steps: int | None,
    protocol_max_repairs: int | None,
    novel_threshold: float | None,
    semi_novel_threshold: float | None,
    model: str | None,
    critic_model: str | None,
    max_llm_calls: int | None,
    max_llm_tokens: int | None,
    max_cost_usd: float | None,
    output_dir: Path | None,
) -> RunConfig:
    resolved_mode = _resolve_retrieval_mode(
        retrieval_mode,
        entity_a=entity_a,
        entity_c=entity_c,
        seed_a=seed_a,
        seed_c=seed_c,
    )
    expansion_updates: dict[str, Any] = {}
    if seed_expansion is not None:
        expansion_updates["directions"] = parse_seed_expansion_directions(seed_expansion)
    if seed_max_hops is not None:
        expansion_updates["max_hops"] = seed_max_hops
    if seed_results_per_seed is not None:
        expansion_updates["max_results_per_seed"] = seed_results_per_seed
    seed_expansion_constraints = SeedExpansionConstraints(**expansion_updates)
    retrieval = RetrievalConstraints(
        **_optional_updates(
            before_year=before_year,
            after_year=after_year,
            max_papers_per_side=max_papers,
            max_search_ids=max_search_ids,
            max_direct_ids=max_direct_ids,
            citation_check_limit=citation_check_limit,
            max_direct_overlap_ratio=max_direct_overlap_ratio,
        )
        | ({"include_mesh": True} if include_mesh else {})
    )
    bridges = BridgeConstraints(
        **_optional_updates(
            top_k=bridge_top_k,
            max_candidates=bridge_max_candidates,
        )
    )
    synthesis = SynthesisConstraints(
        **_optional_updates(
            max_evidence_per_side=synthesis_max_evidence,
            max_repair_attempts=synthesis_max_repairs,
            max_chain_steps=max_chain_steps,
        )
    )
    dossier = DossierConstraints(
        **_optional_updates(
            max_protocol_repair_attempts=protocol_max_repairs,
            novel_threshold=novel_threshold,
            semi_novel_threshold=semi_novel_threshold,
            max_evidence_per_side=synthesis_max_evidence,
        )
    )
    return RunConfig(
        entity_a_text=entity_a or "",
        entity_c_text=entity_c or "",
        domain_profile=domain_profile or "biomedical",
        retrieval_mode=resolved_mode,
        seed_papers_a=tuple(SeedPaper.from_text(item) for item in (seed_a or ())),
        seed_papers_c=tuple(SeedPaper.from_text(item) for item in (seed_c or ())),
        seed_expansion=seed_expansion_constraints,
        a_synonyms=tuple(a_synonyms or ()),
        c_synonyms=tuple(c_synonyms or ()),
        retrieval=retrieval,
        bridges=bridges,
        synthesis=synthesis,
        dossier=dossier,
        llm=LLMRunOverrides(
            model=model,
            critic_model=critic_model,
            max_calls=max_llm_calls,
            max_tokens=max_llm_tokens,
            max_cost_usd=max_cost_usd,
        ),
        output_dir=output_dir,
    )


def _load_resume_config(
    engine: Any,
    run_id: str,
    *,
    output_dir: Path | None,
    max_llm_calls: int | None,
    max_llm_tokens: int | None,
    max_cost_usd: float | None,
) -> RunConfig:
    with session_scope(engine) as session:
        run = RunRepository(session).get(run_id)
        if run is None:
            raise LookupError(f"run not found: {run_id}")
        snapshot = run.config_snapshot
    if not isinstance(snapshot, dict):
        raise ValueError(f"run {run_id} has no stored RunConfig snapshot")
    raw_config = snapshot.get("config")
    if not isinstance(raw_config, dict):
        raise ValueError(f"run {run_id} has no stored RunConfig")
    stored = RunConfig.model_validate(raw_config)
    updates: dict[str, Any] = {}
    if output_dir is not None:
        updates["output_dir"] = output_dir
    llm_values = stored.llm.model_dump()
    llm_updates = _optional_updates(
        max_calls=max_llm_calls,
        max_tokens=max_llm_tokens,
        max_cost_usd=max_cost_usd,
    )
    if llm_updates:
        llm_values.update(llm_updates)
        updates["llm"] = LLMRunOverrides(**llm_values)
    return stored.model_copy(update=updates) if updates else stored


def _copy_artifact(source: Path | None, destination: Path) -> Path | None:
    if source is None or not source.exists():
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(source.read_bytes())
    return destination


def _print_result(result: PipelineResult) -> None:
    status = (
        "reused cached"
        if result.cached
        else ("completed (resumed)" if result.resumed else "completed")
    )
    summary_console.print(f"Run {result.run_id}: {status}")
    summary_console.print(f"Config hash: {result.config_hash}")
    summary_console.print(f"Stages: {', '.join(f'{k}={v}' for k, v in result.stages.items())}")
    if result.hypothesis_id is not None:
        summary_console.print(f"Hypothesis ID: {result.hypothesis_id}")
    if result.hypothesis is not None:
        summary_console.print(f"Hypothesis: {result.hypothesis}")
    if result.confidence_score is not None:
        summary_console.print(
            f"Confidence: {result.confidence_score:.1f}/100 | "
            f"Novelty: {result.novelty_score:.1f}/100 "
            f"({result.novelty_status or 'unknown'})"
        )
    if result.top_bridge is not None:
        summary_console.print(
            f"Top bridge: {result.top_bridge['entity_id']} "
            f"(rank {result.top_bridge['rank']}, score {result.top_bridge['score']:.4g})"
        )
    if result.json_path is not None:
        summary_console.print(f"JSON dossier: {result.json_path}")
    if result.markdown_path is not None:
        summary_console.print(f"Markdown dossier: {result.markdown_path}")


@app.command()
def run(
    a: str | None = typer.Option(None, "--a", help="Source entity A (intervention)."),
    c: str | None = typer.Option(None, "--c", help="Target entity C (endpoint/disease)."),
    domain_profile: str | None = typer.Option(
        None, "--domain-profile", help="Domain profile id (default: biomedical)."
    ),
    retrieval_mode: str | None = typer.Option(
        None,
        "--retrieval-mode",
        help="Retrieval mode: entity-pair, seed-papers, or hybrid.",
    ),
    seed_a: list[str] | None = typer.Option(  # noqa: B008
        None, "--seed-a", help="Seed paper for side A (PMID or DOI, repeatable)."
    ),
    seed_c: list[str] | None = typer.Option(  # noqa: B008
        None, "--seed-c", help="Seed paper for side C (PMID or DOI, repeatable)."
    ),
    seed_expansion: str | None = typer.Option(
        None,
        "--seed-expansion",
        help="Seed expansion direction: both, references, citations, or none.",
    ),
    seed_max_hops: int | None = typer.Option(None, "--seed-max-hops"),
    seed_results_per_seed: int | None = typer.Option(None, "--seed-results-per-seed"),
    before_year: int | None = typer.Option(
        None, "--before-year", help="Exclusive publication year cutoff."
    ),
    after_year: int | None = typer.Option(
        None, "--after-year", help="Inclusive starting publication year."
    ),
    a_synonym: list[str] | None = typer.Option(  # noqa: B008
        None, "--a-synonym", help="Optional synonym for entity A."
    ),
    c_synonym: list[str] | None = typer.Option(  # noqa: B008
        None, "--c-synonym", help="Optional synonym for entity C."
    ),
    max_papers: int | None = typer.Option(None, "--max-papers"),
    max_search_ids: int | None = typer.Option(None, "--max-search-ids"),
    max_direct_ids: int | None = typer.Option(None, "--max-direct-ids"),
    include_mesh: bool = typer.Option(False, "--include-mesh"),
    citation_check_limit: int | None = typer.Option(None, "--citation-check-limit"),
    max_direct_overlap_ratio: float | None = typer.Option(None, "--max-direct-overlap-ratio"),
    bridge_top_k: int | None = typer.Option(None, "--bridge-top-k"),
    bridge_max_candidates: int | None = typer.Option(None, "--bridge-max-candidates"),
    synthesis_max_evidence: int | None = typer.Option(None, "--synthesis-max-evidence"),
    synthesis_max_repairs: int | None = typer.Option(None, "--synthesis-max-repairs"),
    max_chain_steps: int | None = typer.Option(None, "--max-chain-steps"),
    protocol_max_repairs: int | None = typer.Option(None, "--protocol-max-repairs"),
    novel_threshold: float | None = typer.Option(None, "--novel-threshold"),
    semi_novel_threshold: float | None = typer.Option(None, "--semi-novel-threshold"),
    model: str | None = typer.Option(None, "--model"),
    critic_model: str | None = typer.Option(None, "--critic-model"),
    max_llm_calls: int | None = typer.Option(None, "--max-llm-calls"),
    max_llm_tokens: int | None = typer.Option(None, "--max-llm-tokens"),
    max_cost_usd: float | None = typer.Option(None, "--max-cost-usd"),
    output_dir: Path | None = typer.Option(None, "--output-dir"),  # noqa: B008
    json_out: Path | None = typer.Option(None, "--json-out"),  # noqa: B008
    markdown_out: Path | None = typer.Option(None, "--markdown-out"),  # noqa: B008
    resume: str | None = typer.Option(None, "--resume", help="Resume an existing run ID."),
    force: bool = typer.Option(
        False, "--force", help="Create a new run even if a cached run matches."
    ),
    verbose: bool = typer.Option(False, "--verbose", help="Enable debug logging."),
) -> None:
    """Run the full literature-based discovery pipeline."""
    settings = get_settings()
    configure_logging("DEBUG" if verbose else settings.log_level)
    engine = None
    try:
        engine = create_db_engine(settings.db.url)
        run_migrations(settings.db.url)
        if resume is not None and force:
            raise ValueError("--resume and --force cannot be combined")
        if resume is not None:
            has_new_config = any(
                value is not None
                for value in (a, c, domain_profile, retrieval_mode, seed_a, seed_c)
            )
            if has_new_config:
                has_seed_or_mode = any(
                    value is not None for value in (retrieval_mode, seed_a, seed_c)
                )
                if not has_seed_or_mode and (a is None or c is None):
                    raise ValueError(
                        "--resume with new scientific config requires both --a and --c"
                    )
                run_config = _build_run_config(
                    entity_a=a,
                    entity_c=c,
                    domain_profile=domain_profile,
                    retrieval_mode=retrieval_mode,
                    seed_a=seed_a,
                    seed_c=seed_c,
                    seed_expansion=seed_expansion,
                    seed_max_hops=seed_max_hops,
                    seed_results_per_seed=seed_results_per_seed,
                    a_synonyms=a_synonym,
                    c_synonyms=c_synonym,
                    before_year=before_year,
                    after_year=after_year,
                    max_papers=max_papers,
                    max_search_ids=max_search_ids,
                    max_direct_ids=max_direct_ids,
                    include_mesh=include_mesh,
                    citation_check_limit=citation_check_limit,
                    max_direct_overlap_ratio=max_direct_overlap_ratio,
                    bridge_top_k=bridge_top_k,
                    bridge_max_candidates=bridge_max_candidates,
                    synthesis_max_evidence=synthesis_max_evidence,
                    synthesis_max_repairs=synthesis_max_repairs,
                    max_chain_steps=max_chain_steps,
                    protocol_max_repairs=protocol_max_repairs,
                    novel_threshold=novel_threshold,
                    semi_novel_threshold=semi_novel_threshold,
                    model=model,
                    critic_model=critic_model,
                    max_llm_calls=max_llm_calls,
                    max_llm_tokens=max_llm_tokens,
                    max_cost_usd=max_cost_usd,
                    output_dir=output_dir,
                )
            else:
                run_config = _load_resume_config(
                    engine,
                    resume,
                    output_dir=output_dir,
                    max_llm_calls=max_llm_calls,
                    max_llm_tokens=max_llm_tokens,
                    max_cost_usd=max_cost_usd,
                )
        else:
            has_seeds = bool(seed_a or seed_c)
            if not has_seeds and (a is None or c is None):
                raise ValueError(
                    "--a and --c are required unless --resume or seed options are used"
                )
            run_config = _build_run_config(
                entity_a=a,
                entity_c=c,
                domain_profile=domain_profile,
                retrieval_mode=retrieval_mode,
                seed_a=seed_a,
                seed_c=seed_c,
                seed_expansion=seed_expansion,
                seed_max_hops=seed_max_hops,
                seed_results_per_seed=seed_results_per_seed,
                a_synonyms=a_synonym,
                c_synonyms=c_synonym,
                before_year=before_year,
                after_year=after_year,
                max_papers=max_papers,
                max_search_ids=max_search_ids,
                max_direct_ids=max_direct_ids,
                include_mesh=include_mesh,
                citation_check_limit=citation_check_limit,
                max_direct_overlap_ratio=max_direct_overlap_ratio,
                bridge_top_k=bridge_top_k,
                bridge_max_candidates=bridge_max_candidates,
                synthesis_max_evidence=synthesis_max_evidence,
                synthesis_max_repairs=synthesis_max_repairs,
                max_chain_steps=max_chain_steps,
                protocol_max_repairs=protocol_max_repairs,
                novel_threshold=novel_threshold,
                semi_novel_threshold=semi_novel_threshold,
                model=model,
                critic_model=critic_model,
                max_llm_calls=max_llm_calls,
                max_llm_tokens=max_llm_tokens,
                max_cost_usd=max_cost_usd,
                output_dir=output_dir,
            )

        runner = PipelineRunner(engine=engine, settings=settings)
        result = runner.run(run_config, resume_run_id=resume, force=force)
        json_copy = _copy_artifact(result.json_path, json_out) if json_out else None
        markdown_copy = _copy_artifact(result.markdown_path, markdown_out) if markdown_out else None
        _print_result(result)
        if json_copy is not None:
            summary_console.print(f"JSON output: {json_copy}")
        if markdown_copy is not None:
            summary_console.print(f"Markdown output: {markdown_copy}")
    except PipelineError as exc:
        summary_console.print(f"Pipeline failed at stage {exc.stage} (run {exc.run_id}): {exc}")
        summary_console.print(f"Resume with: synapse run --resume {exc.run_id}")
        raise typer.Exit(code=1) from exc
    except (LookupError, ValueError, ValidationError) as exc:
        summary_console.print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        if engine is not None:
            engine.dispose()


def _print_evaluation_result(
    report: EvaluationReport, json_path: Path, markdown_path: Path
) -> None:
    metrics = report.metrics
    summary_console.print(
        f"Evaluation: {metrics.completed_cases}/{metrics.total_cases} cases completed "
        f"({metrics.failed_cases} failed, {sum(1 for c in report.cases if c.cached)} cached)"
    )
    summary_console.print(
        f"Recovery@{report.k}: {metrics.recovery_at_k} | "
        f"Concept recall@{report.k}: {metrics.mean_concept_recall_at_k} | "
        f"First hit rank: {metrics.mean_first_hit_rank}"
    )
    summary_console.print(
        f"Citation validity: {metrics.citation_validity} "
        f"({metrics.citation_valid_count}/{metrics.citations_checked}) | "
        f"Traceability: {metrics.traceability_rate}"
    )
    summary_console.print(
        f"Novelty FP rate: {metrics.novelty_false_positive_rate} | "
        f"Total cost USD: {metrics.total_cost_usd:.6f} | "
        f"Incremental cost USD: {metrics.evaluation_incremental_cost_usd:.6f}"
    )
    for case in report.cases:
        summary_console.print(
            f"  {case.case_id}: {case.status} recovery={case.recovery_at_k} "
            f"novelty={case.novelty_status} fp={case.novelty_false_positive} "
            f"cached={case.cached}"
        )
    summary_console.print(f"Evaluation JSON: {json_path}")
    summary_console.print(f"Evaluation Markdown: {markdown_path}")


@app.command("eval")
def evaluate(
    output_dir: Path | None = typer.Option(None, "--output-dir"),  # noqa: B008
    k: int = typer.Option(10, "--k", min=1),
    case: list[str] | None = typer.Option(  # noqa: B008
        None, "--case", help="Evaluate only this case id (repeatable)."
    ),
    fresh: bool = typer.Option(False, "--fresh", help="Force fresh runs for every case."),
    max_llm_calls: int | None = typer.Option(None, "--max-llm-calls"),
    max_llm_tokens: int | None = typer.Option(None, "--max-llm-tokens"),
    max_cost_usd: float | None = typer.Option(None, "--max-cost-usd"),
    model: str | None = typer.Option(None, "--model"),
    critic_model: str | None = typer.Option(None, "--critic-model"),
    verbose: bool = typer.Option(False, "--verbose", help="Enable debug logging."),
) -> None:
    """Run the Swanson benchmark evaluation and write JSON/Markdown reports."""
    settings = get_settings()
    configure_logging("DEBUG" if verbose else settings.log_level)
    engine = None
    try:
        engine = create_db_engine(settings.db.url)
        run_migrations(settings.db.url)
        destination = output_dir if output_dir is not None else settings.report_dir / "evaluation"
        budget = EvaluationBudget(
            max_llm_calls=max_llm_calls,
            max_llm_tokens=max_llm_tokens,
            max_cost_usd=max_cost_usd,
            model=model,
            critic_model=critic_model,
        )
        runner = EvaluationRunner(
            engine=engine,
            settings=settings,
            output_dir=destination,
            k=k,
        )
        report = runner.run(case_ids=case, fresh=fresh, budget=budget)
        json_path = destination / "evaluation_report.json"
        markdown_path = destination / "evaluation_report.md"
        _print_evaluation_result(report, json_path, markdown_path)
        if report.metrics.failed_cases > 0:
            raise typer.Exit(code=1)
    except (LookupError, ValueError, ValidationError) as exc:
        summary_console.print(f"Error: {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        if engine is not None:
            engine.dispose()


def main() -> None:
    """Entry point for the ``synapse`` console script."""
    app()
