"""Command-line interface for Synapse."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import typer
from pydantic import ValidationError
from rich.console import Console

from synapse import __version__
from synapse.agent import (
    AgentError,
    McpStdioServer,
    build_openapi_schema,
    create_agent_runtime,
    create_http_server,
)
from synapse.config import ensure_runtime_dirs, get_settings
from synapse.contracts import (
    ClaimHistoryViewV1,
    ClaimMutationViewV1,
    ClaimReconcileViewV1,
    ClaimSyncViewV1,
    CliEnvelope,
    CliError,
    CliInputError,
    build_alert_baseline_contract,
    build_alert_baseline_list_contract,
    build_alert_comparison_contract,
    build_alert_list_contract,
    build_alert_mutation_contract,
    build_alert_record_contract,
    build_audit_export_contract,
    build_audit_verification_contract,
    build_claim_detail_contract,
    build_claim_list_contract,
    build_collection_detail_contract,
    build_collection_list_contract,
    build_conflict_severity_list_contract,
    build_corpus_list,
    build_evidence_calibration_contract,
    build_evidence_quality_contract,
    build_falsification_summary_contract,
    build_ingestion_jobs,
    build_library_export_contract,
    build_library_import_contract,
    build_library_import_job_contract,
    build_library_import_list_contract,
    build_library_mutation_contract,
    build_local_run_contract,
    build_note_list_contract,
    build_ontology_catalog_contract,
    build_ontology_mapping_list_contract,
    build_ontology_resolution_contract,
    build_ontology_validation_contract,
    build_run_summary,
    build_saved_paper_list_contract,
    build_study_metadata_contract,
    build_study_metadata_extraction_contract,
    build_study_metadata_list_contract,
    build_tag_list_contract,
    error_from_exception,
    make_cli_error,
    make_failure_envelope,
    make_success_envelope,
    render_contract_json,
)
from synapse.core.audit import (
    AuditBundleError,
    AuditVerificationReport,
    verify_audit_bundle_file,
)
from synapse.core.bridge_paths import BridgePathConstraints
from synapse.core.bridges import BridgeConstraints
from synapse.core.claims import ClaimExtractionConstraints
from synapse.core.dossier import DossierConstraints
from synapse.core.ingestion import IngestionError
from synapse.core.queries import RetrievalConstraints
from synapse.core.seeds import (
    RetrievalMode,
    SeedExpansionConstraints,
    SeedPaper,
    parse_seed_expansion_directions,
)
from synapse.core.similar_work import SimilarWorkConstraints, parse_similar_work_methods
from synapse.core.synthesis import SynthesisConstraints
from synapse.db.base import CollectionKind
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.repositories import RunRepository
from synapse.eval.metrics import EvaluationReport
from synapse.eval.pattern_cases import (
    PatternBenchmarkReport,
    run_pattern_benchmark,
    write_pattern_benchmark_report,
)
from synapse.eval.runner import EvaluationBudget, EvaluationRunner
from synapse.pipeline.config import LLMRunOverrides, RunConfig
from synapse.pipeline.logging import configure_logging
from synapse.pipeline.runner import PipelineError, PipelineResult, PipelineRunner
from synapse.services import (
    AlertError,
    CalibrationError,
    CalibrationService,
    ClaimLedgerError,
    ClaimLedgerService,
    CollectionCreate,
    CollectionScopeSnapshot,
    CollectionUpdate,
    DeletionError,
    DiffError,
    DiffQuery,
    DiffReport,
    ExportError,
    IngestionJobSummary,
    LibraryConnectorError,
    LocalCorpusError,
    LocalCorpusService,
    LocalRunDetail,
    NoteCreate,
    NoteUpdate,
    OntologyMappingError,
    StudyMetadataError,
    TagCreate,
    build_local_run_diff,
    build_pipeline_run_diff,
    create_alert_service,
    create_audit_service,
    create_calibration_service,
    create_claim_ledger_service,
    create_library_connector_service,
    create_library_service,
    create_local_corpus_service,
    create_ontology_service,
    create_study_metadata_service,
    execute_delete,
    export_library,
    export_run,
    export_workspace,
    import_export,
    prepare_delete,
    resolve_collection_scope,
)
from synapse.services.backup import (
    BackupError,
    create_backup,
    restore_backup,
    verify_backup,
)

console = Console()
summary_console = Console(highlight=False, soft_wrap=True)

app = typer.Typer(
    name="synapse",
    help="Autonomous literature-based discovery agent.",
    add_completion=False,
)
corpus_app = typer.Typer(
    name="corpus",
    help="Upload local documents and run PubMed-free local corpus discovery.",
    no_args_is_help=True,
)
app.add_typer(corpus_app, name="corpus")
library_app = typer.Typer(
    name="collections",
    help="Manage collections, saved papers, tags, notes, and run links.",
    no_args_is_help=True,
)
app.add_typer(library_app, name="collections")
audit_app = typer.Typer(
    name="audit",
    help="Export and verify canonical checksummed audit bundles.",
    no_args_is_help=True,
)
app.add_typer(audit_app, name="audit")
export_app = typer.Typer(
    name="export",
    help="Create safe redacted workspace, library, and run export archives.",
    no_args_is_help=True,
)
app.add_typer(export_app, name="export")
backup_app = typer.Typer(
    name="backup",
    help="Create, verify, and safely restore SQLite database backups.",
    no_args_is_help=True,
)
app.add_typer(backup_app, name="backup")
mcp_app = typer.Typer(
    name="mcp",
    help="Run the bounded local MCP stdio server or inspect its tool catalog.",
    no_args_is_help=True,
)
app.add_typer(mcp_app, name="mcp")
api_app = typer.Typer(
    name="api",
    help="Run the optional local HTTP agent API and export its OpenAPI schema.",
    no_args_is_help=True,
)
app.add_typer(api_app, name="api")
claims_app = typer.Typer(
    name="claims",
    help="Manage project/collection claim ledger, evidence links, and review statuses.",
    no_args_is_help=True,
)
app.add_typer(claims_app, name="claims")
alerts_app = typer.Typer(
    name="alerts",
    help="Capture deterministic baselines and review new-evidence alerts.",
    no_args_is_help=True,
)
alerts_baseline_app = typer.Typer(
    name="baseline",
    help="Create and list deterministic alert baselines.",
    no_args_is_help=True,
)
alerts_app.add_typer(alerts_baseline_app, name="baseline")
app.add_typer(alerts_app, name="alerts")
library_connectors_app = typer.Typer(
    name="library",
    help="Import/export BibTeX, RIS, Zotero, and PDF-folder libraries.",
    no_args_is_help=True,
)
app.add_typer(library_connectors_app, name="library")
study_metadata_app = typer.Typer(
    name="study-metadata",
    help="Inspect and extract grounded study design/quality metadata.",
    no_args_is_help=True,
)
app.add_typer(study_metadata_app, name="study-metadata")
calibration_app = typer.Typer(
    name="calibration",
    help="Inspect evidence quality, conflict severity, and falsification signals.",
    no_args_is_help=True,
)
app.add_typer(calibration_app, name="calibration")
ontology_app = typer.Typer(
    name="ontology",
    help="Resolve ontology aliases, inspect catalogs, and map concepts/claims.",
    no_args_is_help=True,
)
app.add_typer(ontology_app, name="ontology")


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


def _merge_mapping(
    base: Mapping[str, Any],
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[key] = _merge_mapping(existing, value)
        else:
            merged[key] = value
    return merged


def _parse_profile_overrides(values: Sequence[str] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for raw in values or ():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CliInputError(
                "profile_override_invalid",
                f"invalid --domain-profile-override JSON: {exc}",
            ) from exc
        if not isinstance(parsed, dict):
            raise CliInputError(
                "profile_override_invalid",
                "--domain-profile-override must be a JSON object",
            )
        merged = _merge_mapping(merged, parsed)
    return merged


def _emit_json_envelope(envelope: CliEnvelope) -> None:
    typer.echo(render_contract_json(envelope), nl=False)


def _emit_json_success(command: str, data: Any) -> None:
    _emit_json_envelope(make_success_envelope(command, data))


def _emit_json_failure(
    command: str,
    error: CliError,
    *,
    data: Any | None = None,
) -> None:
    _emit_json_envelope(
        make_failure_envelope(
            command,
            error,
            data=data,
        )
    )


def _exit_domain_error(
    exc: Exception,
    *,
    command: str,
    json_output: bool,
    not_found_code: str = "not_found",
    fallback_code: str = "unexpected_error",
    human_message: str | None = None,
    details: Mapping[str, Any] | None = None,
) -> None:
    if json_output:
        _emit_json_failure(
            command,
            error_from_exception(
                exc,
                not_found_code=not_found_code,
                fallback_code=fallback_code,
                details=details,
            ),
        )
    else:
        summary_console.print(human_message if human_message is not None else f"Error: {exc}")
    raise typer.Exit(code=1)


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
    domain_profile_file: Path | None,
    domain_profile_overrides: dict[str, Any],
    retrieval_mode: str | None,
    seed_a: list[str] | None,
    seed_c: list[str] | None,
    seed_expansion: str | None,
    seed_max_hops: int | None,
    seed_results_per_seed: int | None,
    citation_max_depth: int | None,
    citation_max_frontier: int | None,
    citation_max_nodes: int | None,
    citation_max_edges: int | None,
    citation_max_paths: int | None,
    citation_max_paths_per_target: int | None,
    citation_max_lookups: int | None,
    citation_chase_entity_roots: bool,
    similar_work: bool | None,
    similar_methods: str | None,
    similar_max_anchors: int | None,
    similar_max_neighbors: int | None,
    similar_max_lookups: int | None,
    similar_max_candidates: int | None,
    similar_max_candidates_total: int | None,
    similar_min_shared: int | None,
    similar_min_score: float | None,
    similar_bibliographic_weight: float | None,
    similar_co_citation_weight: float | None,
    similar_embedding_weight: float | None,
    similar_include_query_anchors: bool | None,
    claim_extraction: bool | None,
    max_claims_per_document: int | None,
    claim_max_batches_per_document: int | None,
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
    bridge_path_max_hops: int | None,
    bridge_path_max_paths: int | None,
    bridge_path_max_paths_per_source: int | None,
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
    if citation_max_depth is not None:
        expansion_updates["max_hops"] = citation_max_depth
    if citation_max_frontier is not None:
        expansion_updates["max_nodes_per_hop"] = citation_max_frontier
    if citation_max_nodes is not None:
        expansion_updates["max_nodes_total"] = citation_max_nodes
    if citation_max_edges is not None:
        expansion_updates["max_edges_total"] = citation_max_edges
    if citation_max_paths is not None:
        expansion_updates["max_paths_total"] = citation_max_paths
    if citation_max_paths_per_target is not None:
        expansion_updates["max_paths_per_target"] = citation_max_paths_per_target
    if citation_max_lookups is not None:
        expansion_updates["max_lookups_total"] = citation_max_lookups
    if citation_chase_entity_roots:
        expansion_updates["chase_entity_roots"] = True
    seed_expansion_constraints = SeedExpansionConstraints(**expansion_updates)
    similar_updates: dict[str, Any] = {}
    if similar_work is not None:
        similar_updates["enabled"] = similar_work
    if similar_methods is not None:
        similar_updates["methods"] = parse_similar_work_methods(similar_methods)
    if similar_max_anchors is not None:
        similar_updates["max_anchors_per_side"] = similar_max_anchors
    if similar_max_neighbors is not None:
        similar_updates["max_neighbors_per_anchor"] = similar_max_neighbors
    if similar_max_lookups is not None:
        similar_updates["max_two_hop_lookups_per_side"] = similar_max_lookups
    if similar_max_candidates is not None:
        similar_updates["max_candidates_per_side"] = similar_max_candidates
    if similar_max_candidates_total is not None:
        similar_updates["max_candidates_total"] = similar_max_candidates_total
    if similar_min_shared is not None:
        similar_updates["min_shared_neighbors"] = similar_min_shared
    if similar_min_score is not None:
        similar_updates["min_similarity_score"] = similar_min_score
    if similar_bibliographic_weight is not None:
        similar_updates["bibliographic_coupling_weight"] = similar_bibliographic_weight
    if similar_co_citation_weight is not None:
        similar_updates["co_citation_weight"] = similar_co_citation_weight
    if similar_embedding_weight is not None:
        similar_updates["embedding_weight"] = similar_embedding_weight
    if similar_include_query_anchors is not None:
        similar_updates["include_query_hits_as_anchors"] = similar_include_query_anchors
    similar_work_constraints = SimilarWorkConstraints(**similar_updates)
    claim_updates: dict[str, Any] = {}
    if claim_extraction is not None:
        claim_updates["enabled"] = claim_extraction
    if max_claims_per_document is not None:
        claim_updates["max_claims_per_document"] = max_claims_per_document
    if claim_max_batches_per_document is not None:
        claim_updates["max_batches_per_document"] = claim_max_batches_per_document
    claim_constraints = ClaimExtractionConstraints(**claim_updates)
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
    bridge_paths = BridgePathConstraints(
        **_optional_updates(
            max_hops=bridge_path_max_hops,
            max_paths=bridge_path_max_paths,
            max_paths_per_source=bridge_path_max_paths_per_source,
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
        domain_profile_file=domain_profile_file,
        domain_profile_overrides=domain_profile_overrides,
        retrieval_mode=resolved_mode,
        seed_papers_a=tuple(SeedPaper.from_text(item) for item in (seed_a or ())),
        seed_papers_c=tuple(SeedPaper.from_text(item) for item in (seed_c or ())),
        seed_expansion=seed_expansion_constraints,
        similar_work=similar_work_constraints,
        claims=claim_constraints,
        a_synonyms=tuple(a_synonyms or ()),
        c_synonyms=tuple(c_synonyms or ()),
        retrieval=retrieval,
        bridges=bridges,
        bridge_paths=bridge_paths,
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


def _print_result(
    result: PipelineResult,
    *,
    collection_scope: CollectionScopeSnapshot | None = None,
) -> None:
    status = (
        "reused cached"
        if result.cached
        else ("completed (resumed)" if result.resumed else "completed")
    )
    summary_console.print(f"Run {result.run_id}: {status}")
    summary_console.print(f"Config hash: {result.config_hash}")
    scope = collection_scope or result.collection_scope
    if scope is not None:
        summary_console.print(
            f"Scope: {scope.collection_kind} {scope.collection_id} ({scope.collection_name}) | "
            f"members={scope.member_count} | eligible_pmids={len(scope.eligible_pmids)}"
        )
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
    domain_profile_file: Path | None = typer.Option(  # noqa: B008
        None,
        "--domain-profile-file",
        help="Load a domain profile JSON/TOML file instead of the registry profile.",
    ),
    domain_profile_override: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--domain-profile-override",
        help="JSON object deep-merged into the domain profile (repeatable).",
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
    collection_id: str | None = typer.Option(
        None,
        "--collection-id",
        help="Opt-in corpus scope restricted to saved papers in this collection.",
    ),
    project_id: str | None = typer.Option(
        None,
        "--project-id",
        help="Opt-in corpus scope restricted to saved papers in this project.",
    ),
    seed_expansion: str | None = typer.Option(
        None,
        "--seed-expansion",
        help="Seed expansion direction: both, references, citations, or none.",
    ),
    seed_max_hops: int | None = typer.Option(None, "--seed-max-hops"),
    seed_results_per_seed: int | None = typer.Option(None, "--seed-results-per-seed"),
    citation_max_depth: int | None = typer.Option(
        None, "--citation-max-depth", help="Citation chase depth in hops (1-3)."
    ),
    citation_max_frontier: int | None = typer.Option(
        None, "--citation-max-frontier", help="Max papers expanded per citation chase hop."
    ),
    citation_max_nodes: int | None = typer.Option(
        None, "--citation-max-nodes", help="Max discovered citation-chase papers per side."
    ),
    citation_max_edges: int | None = typer.Option(
        None, "--citation-max-edges", help="Max persisted citation edges per chase."
    ),
    citation_max_paths: int | None = typer.Option(
        None, "--citation-max-paths", help="Max stored discovery paths per side."
    ),
    citation_max_paths_per_target: int | None = typer.Option(
        None,
        "--citation-max-paths-per-target",
        help="Max stored discovery paths per target paper.",
    ),
    citation_max_lookups: int | None = typer.Option(
        None, "--citation-max-lookups", help="Max Europe PMC citation lookup calls per side."
    ),
    citation_chase_entity_roots: bool = typer.Option(
        False,
        "--citation-chase-entity-roots",
        help="Also chase citations from top entity-query roots in entity_pair mode.",
    ),
    similar_work: bool = typer.Option(
        False, "--similar-work", help="Enable Similar Work candidates."
    ),
    no_similar_work: bool = typer.Option(
        False, "--no-similar-work", help="Disable Similar Work candidates."
    ),
    similar_methods: str | None = typer.Option(
        None,
        "--similar-methods",
        help="Similar Work methods: both, none, all, or comma-separated "
        "bibliographic-coupling, co-citation, embedding.",
    ),
    similar_max_anchors: int | None = typer.Option(None, "--similar-max-anchors"),
    similar_max_neighbors: int | None = typer.Option(None, "--similar-max-neighbors"),
    similar_max_lookups: int | None = typer.Option(None, "--similar-max-lookups"),
    similar_max_candidates: int | None = typer.Option(None, "--similar-max-candidates"),
    similar_max_candidates_total: int | None = typer.Option(None, "--similar-max-candidates-total"),
    similar_min_shared: int | None = typer.Option(None, "--similar-min-shared"),
    similar_min_score: float | None = typer.Option(None, "--similar-min-score"),
    similar_bibliographic_weight: float | None = typer.Option(
        None, "--similar-bibliographic-weight"
    ),
    similar_co_citation_weight: float | None = typer.Option(None, "--similar-co-citation-weight"),
    similar_embedding_weight: float | None = typer.Option(None, "--similar-embedding-weight"),
    similar_include_query_anchors: bool = typer.Option(False, "--similar-include-query-anchors"),
    no_similar_include_query_anchors: bool = typer.Option(
        False, "--no-similar-include-query-anchors"
    ),
    claim_extraction: bool = typer.Option(
        False,
        "--claim-extraction",
        help="Extract span-verified claims from biomedical abstracts with the LLM.",
    ),
    no_claim_extraction: bool = typer.Option(
        False,
        "--no-claim-extraction",
        help="Disable biomedical claim extraction (default).",
    ),
    max_claims_per_document: int | None = typer.Option(
        None,
        "--max-claims-per-document",
        help="Maximum extracted claims per biomedical document (default: 20).",
    ),
    claim_max_batches_per_document: int | None = typer.Option(
        None,
        "--claim-max-batches-per-document",
        help="Maximum claim-extraction LLM batch calls per biomedical document (default: 4).",
    ),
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
    bridge_path_max_hops: int | None = typer.Option(None, "--bridge-path-max-hops"),
    bridge_path_max_paths: int | None = typer.Option(None, "--bridge-path-max-paths"),
    bridge_path_max_paths_per_source: int | None = typer.Option(
        None, "--bridge-path-max-paths-per-source"
    ),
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
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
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
        if similar_work and no_similar_work:
            raise ValueError("--similar-work and --no-similar-work cannot be combined")
        resolved_similar_work = True if similar_work else (False if no_similar_work else None)
        if similar_include_query_anchors and no_similar_include_query_anchors:
            raise ValueError(
                "--similar-include-query-anchors and --no-similar-include-query-anchors "
                "cannot be combined"
            )
        resolved_similar_include = (
            True
            if similar_include_query_anchors
            else (False if no_similar_include_query_anchors else None)
        )
        if claim_extraction and no_claim_extraction:
            raise ValueError("--claim-extraction and --no-claim-extraction cannot be combined")
        resolved_claim_extraction = (
            True if claim_extraction else (False if no_claim_extraction else None)
        )
        profile_overrides = _parse_profile_overrides(domain_profile_override)
        if collection_id is not None and project_id is not None:
            raise ValueError("--collection-id and --project-id are mutually exclusive")
        if resume is not None:
            has_new_config = (
                any(
                    value is not None
                    for value in (
                        a,
                        c,
                        domain_profile,
                        domain_profile_file,
                        domain_profile_override,
                        collection_id,
                        project_id,
                        retrieval_mode,
                        seed_a,
                        seed_c,
                        seed_expansion,
                        seed_max_hops,
                        seed_results_per_seed,
                        citation_max_depth,
                        citation_max_frontier,
                        citation_max_nodes,
                        citation_max_edges,
                        citation_max_paths,
                        citation_max_paths_per_target,
                        citation_max_lookups,
                        similar_methods,
                        similar_max_anchors,
                        similar_max_neighbors,
                        similar_max_lookups,
                        similar_max_candidates,
                        similar_max_candidates_total,
                        similar_min_shared,
                        similar_min_score,
                        similar_bibliographic_weight,
                        similar_co_citation_weight,
                        similar_embedding_weight,
                        max_claims_per_document,
                        claim_max_batches_per_document,
                        bridge_top_k,
                        bridge_max_candidates,
                        bridge_path_max_hops,
                        bridge_path_max_paths,
                        bridge_path_max_paths_per_source,
                    )
                )
                or citation_chase_entity_roots
                or resolved_similar_work is not None
                or resolved_similar_include is not None
                or resolved_claim_extraction is not None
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
                    domain_profile_file=domain_profile_file,
                    domain_profile_overrides=profile_overrides,
                    retrieval_mode=retrieval_mode,
                    seed_a=seed_a,
                    seed_c=seed_c,
                    seed_expansion=seed_expansion,
                    seed_max_hops=seed_max_hops,
                    seed_results_per_seed=seed_results_per_seed,
                    citation_max_depth=citation_max_depth,
                    citation_max_frontier=citation_max_frontier,
                    citation_max_nodes=citation_max_nodes,
                    citation_max_edges=citation_max_edges,
                    citation_max_paths=citation_max_paths,
                    citation_max_paths_per_target=citation_max_paths_per_target,
                    citation_max_lookups=citation_max_lookups,
                    citation_chase_entity_roots=citation_chase_entity_roots,
                    similar_work=resolved_similar_work,
                    similar_methods=similar_methods,
                    similar_max_anchors=similar_max_anchors,
                    similar_max_neighbors=similar_max_neighbors,
                    similar_max_lookups=similar_max_lookups,
                    similar_max_candidates=similar_max_candidates,
                    similar_max_candidates_total=similar_max_candidates_total,
                    similar_min_shared=similar_min_shared,
                    similar_min_score=similar_min_score,
                    similar_bibliographic_weight=similar_bibliographic_weight,
                    similar_co_citation_weight=similar_co_citation_weight,
                    similar_embedding_weight=similar_embedding_weight,
                    similar_include_query_anchors=resolved_similar_include,
                    claim_extraction=resolved_claim_extraction,
                    max_claims_per_document=max_claims_per_document,
                    claim_max_batches_per_document=claim_max_batches_per_document,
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
                    bridge_path_max_hops=bridge_path_max_hops,
                    bridge_path_max_paths=bridge_path_max_paths,
                    bridge_path_max_paths_per_source=bridge_path_max_paths_per_source,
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
                domain_profile_file=domain_profile_file,
                domain_profile_overrides=profile_overrides,
                retrieval_mode=retrieval_mode,
                seed_a=seed_a,
                seed_c=seed_c,
                seed_expansion=seed_expansion,
                seed_max_hops=seed_max_hops,
                seed_results_per_seed=seed_results_per_seed,
                citation_max_depth=citation_max_depth,
                citation_max_frontier=citation_max_frontier,
                citation_max_nodes=citation_max_nodes,
                citation_max_edges=citation_max_edges,
                citation_max_paths=citation_max_paths,
                citation_max_paths_per_target=citation_max_paths_per_target,
                citation_max_lookups=citation_max_lookups,
                citation_chase_entity_roots=citation_chase_entity_roots,
                similar_work=resolved_similar_work,
                similar_methods=similar_methods,
                similar_max_anchors=similar_max_anchors,
                similar_max_neighbors=similar_max_neighbors,
                similar_max_lookups=similar_max_lookups,
                similar_max_candidates=similar_max_candidates,
                similar_max_candidates_total=similar_max_candidates_total,
                similar_min_shared=similar_min_shared,
                similar_min_score=similar_min_score,
                similar_bibliographic_weight=similar_bibliographic_weight,
                similar_co_citation_weight=similar_co_citation_weight,
                similar_embedding_weight=similar_embedding_weight,
                similar_include_query_anchors=resolved_similar_include,
                claim_extraction=resolved_claim_extraction,
                max_claims_per_document=max_claims_per_document,
                claim_max_batches_per_document=claim_max_batches_per_document,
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
                bridge_path_max_hops=bridge_path_max_hops,
                bridge_path_max_paths=bridge_path_max_paths,
                bridge_path_max_paths_per_source=bridge_path_max_paths_per_source,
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

        if collection_id is not None or project_id is not None:
            scope = resolve_collection_scope(
                engine,
                collection_id=collection_id,
                project_id=project_id,
                purpose="pipeline",
            )
            run_config = run_config.model_copy(update={"collection_scope": scope})
        runner = PipelineRunner(engine=engine, settings=settings)
        result = runner.run(run_config, resume_run_id=resume, force=force)
        json_copy = _copy_artifact(result.json_path, json_out) if json_out else None
        markdown_copy = _copy_artifact(result.markdown_path, markdown_out) if markdown_out else None
        if json_output:
            _emit_json_success("run", build_run_summary(result))
        else:
            _print_result(result, collection_scope=run_config.collection_scope)
            if json_copy is not None:
                summary_console.print(f"JSON output: {json_copy}")
            if markdown_copy is not None:
                summary_console.print(f"Markdown output: {markdown_copy}")
    except PipelineError as exc:
        if json_output:
            _emit_json_failure("run", error_from_exception(exc))
            raise typer.Exit(code=1) from exc
        summary_console.print(f"Pipeline failed at stage {exc.stage} (run {exc.run_id}): {exc}")
        summary_console.print(f"Resume with: synapse run --resume {exc.run_id}")
        raise typer.Exit(code=1) from exc
    except (LookupError, ValueError, ValidationError) as exc:
        _exit_domain_error(
            exc,
            command="run",
            json_output=json_output,
            fallback_code="invalid_argument",
            human_message=f"Error: {exc}",
        )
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


def _print_pattern_evaluation_result(
    report: PatternBenchmarkReport,
    json_path: Path,
    markdown_path: Path,
) -> None:
    metrics = report.metrics
    summary_console.print(
        f"Pattern evaluation: {metrics.passed_cases}/{metrics.total_cases} cases passed "
        f"({metrics.failed_cases} failed)"
    )
    summary_console.print(
        f"Patterns matched: {metrics.matched_total}/{metrics.expected_total} | "
        f"actual: {metrics.actual_total} | unexpected: {metrics.unexpected_total}"
    )
    summary_console.print(
        f"Recall: {metrics.recall} | Precision: {metrics.precision} | "
        f"Evidence coverage: {metrics.evidence_coverage}"
    )
    for case in report.cases:
        summary_console.print(
            f"  {case.case_id}: {case.status} matched={len(case.matched_patterns)} "
            f"missing={len(case.missing_patterns)} unexpected={len(case.unexpected_patterns)}"
        )
    summary_console.print(f"Pattern evaluation JSON: {json_path}")
    summary_console.print(f"Pattern evaluation Markdown: {markdown_path}")


@app.command("eval")
def evaluate(
    output_dir: Path | None = typer.Option(None, "--output-dir"),  # noqa: B008
    k: int = typer.Option(10, "--k", min=1),
    case: list[str] | None = typer.Option(  # noqa: B008
        None, "--case", help="Evaluate only this case id (repeatable)."
    ),
    patterns: bool = typer.Option(
        False,
        "--patterns",
        help="Run offline local pattern-detector benchmark cases instead of Swanson cases.",
    ),
    fresh: bool = typer.Option(False, "--fresh", help="Force fresh runs for every case."),
    max_llm_calls: int | None = typer.Option(None, "--max-llm-calls"),
    max_llm_tokens: int | None = typer.Option(None, "--max-llm-tokens"),
    max_cost_usd: float | None = typer.Option(None, "--max-cost-usd"),
    model: str | None = typer.Option(None, "--model"),
    critic_model: str | None = typer.Option(None, "--critic-model"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
    verbose: bool = typer.Option(False, "--verbose", help="Enable debug logging."),
) -> None:
    """Run the Swanson benchmark evaluation and write JSON/Markdown reports."""
    settings = get_settings()
    configure_logging("DEBUG" if verbose else settings.log_level)
    engine = None
    try:
        destination = output_dir if output_dir is not None else settings.report_dir / "evaluation"
        if patterns:
            pattern_report = run_pattern_benchmark(case_ids=case)
            pattern_json, pattern_markdown = write_pattern_benchmark_report(
                pattern_report,
                destination,
            )
            failed = (
                pattern_report.metrics.failed_cases > 0
                or pattern_report.metrics.matched_total < pattern_report.metrics.expected_total
            )
            if json_output:
                if failed:
                    _emit_json_failure(
                        "eval",
                        make_cli_error(
                            "pattern_evaluation_failed",
                            "pattern evaluation did not meet expected patterns",
                            details={
                                "failed_cases": pattern_report.metrics.failed_cases,
                                "matched_total": pattern_report.metrics.matched_total,
                                "expected_total": pattern_report.metrics.expected_total,
                            },
                        ),
                        data=pattern_report,
                    )
                else:
                    _emit_json_success("eval", pattern_report)
            else:
                _print_pattern_evaluation_result(
                    pattern_report,
                    pattern_json,
                    pattern_markdown,
                )
            if failed:
                raise typer.Exit(code=1)
            return
        engine = create_db_engine(settings.db.url)
        run_migrations(settings.db.url)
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
        failed = report.metrics.failed_cases > 0
        if json_output:
            if failed:
                _emit_json_failure(
                    "eval",
                    make_cli_error(
                        "evaluation_failed",
                        "evaluation completed with failed cases",
                        details={"failed_cases": report.metrics.failed_cases},
                    ),
                    data=report,
                )
            else:
                _emit_json_success("eval", report)
        else:
            _print_evaluation_result(report, json_path, markdown_path)
        if failed:
            raise typer.Exit(code=1)
    except (LookupError, ValueError, ValidationError) as exc:
        _exit_domain_error(
            exc,
            command="eval",
            json_output=json_output,
            fallback_code="invalid_argument",
            human_message=f"Error: {exc}",
        )
    finally:
        if engine is not None:
            engine.dispose()


def _print_corpus_job(job: IngestionJobSummary) -> None:
    label = "Deduplicated" if job.deduplicated else job.status.title()
    location = f" -> document {job.document_id}" if job.document_id is not None else ""
    summary_console.print(
        f"{label} {job.filename} ({job.job_id}): {job.media_type}, {job.byte_size} bytes{location}"
    )
    if job.status == "failed" and job.error:
        summary_console.print(f"  Error: {job.error}")
    for warning in job.warnings:
        summary_console.print(f"  Warning: {warning}")


def _print_corpus_run(detail: LocalRunDetail) -> None:
    summary_console.print(f"Local run {detail.run_id}: {detail.status}")
    summary_console.print(f"Query: {detail.query}")
    summary_console.print(
        f"Domain profile: {detail.domain_profile} | "
        f"Documents: {', '.join(str(doc_id) for doc_id in detail.document_ids) or '-'}"
    )
    if detail.collection_scope is not None:
        scope = detail.collection_scope
        summary_console.print(
            f"Scope: {scope.collection_kind} {scope.collection_id} ({scope.collection_name}) | "
            f"local_documents={len(scope.local_document_ids)} | "
            f"fingerprint={scope.scope_fingerprint}"
        )
    if detail.error:
        summary_console.print(f"Error: {detail.error}")
    report = detail.report
    if report is not None:
        summary_console.print(f"Summary: {report.summary}")
        for index, hypothesis in enumerate(report.hypotheses, start=1):
            summary_console.print(
                f"Hypothesis {index} (confidence {hypothesis.confidence:.2f}): "
                f"{hypothesis.statement}"
            )
            summary_console.print("  Chain: " + " -> ".join(hypothesis.mechanism_chain))
            summary_console.print(f"  Evidence: {len(hypothesis.evidence)} grounded chunk(s)")
        if report.bridges:
            top = ", ".join(
                f"{bridge.concept} ({bridge.score:.3f})" for bridge in report.bridges[:5]
            )
            summary_console.print(f"Top bridges: {top}")
        summary_console.print(
            f"Graph: {report.graph.graph_nodes} nodes, "
            f"{report.graph.graph_edges} edges, {report.graph.concept_count} concepts, "
            f"{report.graph.claim_count} claims"
        )
    for warning in detail.warnings:
        summary_console.print(f"Warning: {warning}")
    if detail.report_json_path:
        summary_console.print(f"JSON report: {detail.report_json_path}")
    if detail.report_markdown_path:
        summary_console.print(f"Markdown report: {detail.report_markdown_path}")


@corpus_app.command("add")
def corpus_add(
    files: list[Path] = typer.Argument(  # noqa: B008
        ...,
        exists=True,
        dir_okay=False,
        readable=True,
        help="PDF, DOCX, Markdown, or text files to upload.",
    ),
    media_type: str | None = typer.Option(
        None, "--media-type", help="Optional MIME type or format hint for extensionless files."
    ),
    process: bool = typer.Option(
        True, "--process/--no-process", help="Parse newly queued files immediately."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
    verbose: bool = typer.Option(False, "--verbose", help="Enable debug logging."),
) -> None:
    """Upload local documents into the ingestion queue."""
    settings = get_settings()
    configure_logging("DEBUG" if verbose else settings.log_level)
    service: LocalCorpusService | None = None
    try:
        service = create_local_corpus_service(settings)
        jobs_by_id: dict[str, Any] = {}
        for path in files:
            job = service.enqueue_upload(path.name, path.read_bytes(), media_type=media_type)
            jobs_by_id[job.job_id] = job
            if not json_output:
                _print_corpus_job(job)
        failed = False
        if process:
            results = service.process_pending_jobs()
            for result in results:
                jobs_by_id[result.job_id] = result
            failed = any(result.status == "failed" for result in results)
            if not json_output:
                if not results:
                    summary_console.print("No pending ingestion jobs.")
                for result in results:
                    _print_corpus_job(result)
        if json_output:
            data = build_ingestion_jobs(list(jobs_by_id.values()))
            if failed:
                _emit_json_failure(
                    "corpus add",
                    make_cli_error(
                        "ingestion_failed",
                        "one or more ingestion jobs failed",
                        details={"failed_count": data.failed_count},
                    ),
                    data=data,
                )
            else:
                _emit_json_success("corpus add", data)
        if failed:
            raise typer.Exit(code=1)
    except (OSError, IngestionError, LocalCorpusError, LookupError, ValueError) as exc:
        _exit_domain_error(
            exc,
            command="corpus add",
            json_output=json_output,
            not_found_code="ingestion_job_not_found",
            fallback_code="local_corpus_error",
            human_message=f"Error: {exc}",
        )
    finally:
        if service is not None:
            service.close()


@corpus_app.command("process")
def corpus_process(
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
    verbose: bool = typer.Option(False, "--verbose", help="Enable debug logging."),
) -> None:
    """Process all pending ingestion jobs in the queue."""
    settings = get_settings()
    configure_logging("DEBUG" if verbose else settings.log_level)
    service: LocalCorpusService | None = None
    try:
        service = create_local_corpus_service(settings)
        results = service.process_pending_jobs()
        failed = any(result.status == "failed" for result in results)
        if json_output:
            data = build_ingestion_jobs(results)
            if failed:
                _emit_json_failure(
                    "corpus process",
                    make_cli_error(
                        "ingestion_failed",
                        "one or more ingestion jobs failed",
                        details={"failed_count": data.failed_count},
                    ),
                    data=data,
                )
            else:
                _emit_json_success("corpus process", data)
        else:
            if not results:
                summary_console.print("No pending ingestion jobs.")
            for result in results:
                _print_corpus_job(result)
        if failed:
            raise typer.Exit(code=1)
    except (OSError, IngestionError, LocalCorpusError, LookupError, ValueError) as exc:
        _exit_domain_error(
            exc,
            command="corpus process",
            json_output=json_output,
            not_found_code="ingestion_job_not_found",
            fallback_code="local_corpus_error",
            human_message=f"Error: {exc}",
        )
    finally:
        if service is not None:
            service.close()


@corpus_app.command("list")
def corpus_list(
    include_jobs: bool = typer.Option(False, "--jobs", help="Also list ingestion queue jobs."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """List uploaded local documents and optionally queue jobs."""
    settings = get_settings()
    configure_logging(settings.log_level)
    service: LocalCorpusService | None = None
    try:
        service = create_local_corpus_service(settings)
        documents = service.list_documents()
        jobs = service.list_jobs() if include_jobs else []
        if json_output:
            _emit_json_success("corpus list", build_corpus_list(documents, jobs))
            return
        if documents:
            for document in documents:
                summary_console.print(
                    f"Document {document.document_id}: {document.title} "
                    f"({document.media_type}) job={document.job_id} "
                    f"sections={document.section_count} chunks={document.chunk_count} "
                    f"refs={document.reference_count} concepts={document.concept_count} "
                    f"claims={document.claim_count}"
                )
        else:
            summary_console.print("No uploaded documents.")
        if include_jobs:
            if jobs:
                for job in jobs:
                    _print_corpus_job(job)
            else:
                summary_console.print("No ingestion jobs.")
    except (IngestionError, LocalCorpusError, LookupError, ValueError) as exc:
        _exit_domain_error(
            exc,
            command="corpus list",
            json_output=json_output,
            not_found_code="document_not_found",
            fallback_code="local_corpus_error",
            human_message=f"Error: {exc}",
        )
    finally:
        if service is not None:
            service.close()


@corpus_app.command("run")
def corpus_run(
    query: str = typer.Argument(..., help="Research question or discovery query."),
    document_id: list[int] | None = typer.Option(  # noqa: B008
        None, "--document-id", help="Document id to include (repeatable)."
    ),
    collection_id: str | None = typer.Option(
        None,
        "--collection-id",
        help="Opt-in corpus scope restricted to uploaded documents in this collection.",
    ),
    project_id: str | None = typer.Option(
        None,
        "--project-id",
        help="Opt-in corpus scope restricted to uploaded documents in this project.",
    ),
    domain_profile: str = typer.Option(
        "engineering", "--domain-profile", help="Domain profile id for local corpus discovery."
    ),
    domain_profile_file: Path | None = typer.Option(  # noqa: B008
        None,
        "--domain-profile-file",
        help="Load a domain profile JSON/TOML file for local discovery.",
    ),
    domain_profile_override: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--domain-profile-override",
        help="JSON object deep-merged into the domain profile (repeatable).",
    ),
    force_extract: bool = typer.Option(
        False, "--force-extract", help="Re-extract concepts and claims before discovery."
    ),
    json_out: Path | None = typer.Option(None, "--json-out"),  # noqa: B008
    markdown_out: Path | None = typer.Option(None, "--markdown-out"),  # noqa: B008
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
    verbose: bool = typer.Option(False, "--verbose", help="Enable debug logging."),
) -> None:
    """Run grounded discovery across uploaded documents without PubMed."""
    settings = get_settings()
    configure_logging("DEBUG" if verbose else settings.log_level)
    service: LocalCorpusService | None = None
    try:
        if collection_id is not None and project_id is not None:
            raise ValueError("--collection-id and --project-id are mutually exclusive")
        service = create_local_corpus_service(settings)
        detail = service.run_discovery(
            query,
            document_ids=list(document_id) if document_id else None,
            domain_profile=domain_profile,
            domain_profile_file=domain_profile_file,
            domain_profile_overrides=_parse_profile_overrides(domain_profile_override),
            force_extract=force_extract,
            collection_id=collection_id,
            project_id=project_id,
        )
        json_copy = (
            _copy_artifact(Path(detail.report_json_path), json_out)
            if json_out and detail.report_json_path
            else None
        )
        markdown_copy = (
            _copy_artifact(Path(detail.report_markdown_path), markdown_out)
            if markdown_out and detail.report_markdown_path
            else None
        )
        if json_output:
            _emit_json_success("corpus run", build_local_run_contract(detail))
        else:
            _print_corpus_run(detail)
            if json_copy is not None:
                summary_console.print(f"JSON output: {json_copy}")
            if markdown_copy is not None:
                summary_console.print(f"Markdown output: {markdown_copy}")
    except (IngestionError, LocalCorpusError, LookupError, ValueError, ValidationError) as exc:
        _exit_domain_error(
            exc,
            command="corpus run",
            json_output=json_output,
            not_found_code="document_not_found",
            fallback_code="local_corpus_error",
            human_message=f"Error: {exc}",
        )
    finally:
        if service is not None:
            service.close()


def _collection_kind(value: str) -> CollectionKind:
    try:
        return CollectionKind(value.strip().casefold())
    except ValueError as exc:
        allowed = ", ".join(kind.value for kind in CollectionKind)
        raise CliInputError(
            "invalid_argument",
            f"invalid collection kind {value!r}; choose from: {allowed}",
        ) from exc


def _library_command_error(
    exc: Exception,
    command: str,
    json_output: bool,
    not_found_code: str,
) -> None:
    _exit_domain_error(
        exc,
        command=command,
        json_output=json_output,
        not_found_code=not_found_code,
        fallback_code="invalid_argument",
        human_message=f"Error: {exc}",
    )


def _with_library_service(action: Any) -> Any:
    settings = get_settings()
    configure_logging(settings.log_level)
    service = create_library_service(settings)
    try:
        return action(service)
    finally:
        service.close()


def _with_database_engine(action: Any) -> Any:
    settings = get_settings()
    configure_logging(settings.log_level)
    ensure_runtime_dirs(settings)
    run_migrations(settings.db.url)
    engine = create_db_engine(settings.db.url)
    try:
        return action(engine)
    finally:
        engine.dispose()


def _print_deletion_manifest(manifest: Any) -> None:
    target = manifest.target
    summary_console.print(f"Deletion dry-run for {target.kind} {target.id}: {target.label}")
    summary_console.print(
        f"Affected rows: {manifest.affected_total} | retained rows: {manifest.retained_total}"
    )
    for impact in manifest.affected:
        preview = ", ".join(impact.row_ids[:5])
        suffix = f": {preview}" if preview else ""
        summary_console.print(f"  remove {impact.table} ({impact.count}){suffix}")
    for impact in manifest.retained:
        summary_console.print(f"  retain {impact.table} ({impact.count})")
    for warning in manifest.warnings:
        summary_console.print(f"Warning: {warning}")
    summary_console.print(f"State fingerprint: {manifest.state_fingerprint}")
    summary_console.print(f"Confirmation token: {manifest.confirmation_token}")


def _print_deletion_audit(audit: Any) -> None:
    target = audit.target
    summary_console.print(
        f"Deleted {target.kind} {target.id}: {target.label} ({audit.affected_total} rows removed)."
    )
    for impact in audit.removed:
        summary_console.print(f"  removed {impact.table}: {impact.count}")
    for impact in audit.retained:
        summary_console.print(f"  retained {impact.table}: {impact.count}")
    if audit.artifacts_removed:
        summary_console.print("Removed artifacts: " + ", ".join(audit.artifacts_removed))


def _print_export_result(result: Any) -> None:
    manifest = result.manifest
    summary_console.print(f"Exported {result.export_kind} archive: {result.output_path}")
    summary_console.print(
        f"Rows: {sum(manifest.counts.values())} across {len(manifest.counts)} tables | "
        f"files: {len(manifest.files)} | payload sha256: {manifest.payload_sha256}"
    )
    summary_console.print(
        f"Redaction: secrets={manifest.redaction.secret_values_redacted} "
        f"raw_llm_calls_excluded={manifest.redaction.raw_llm_calls_excluded} "
        f"raw_http_cache_included={manifest.redaction.raw_http_cache_included}"
    )
    for warning in manifest.warnings:
        summary_console.print(f"Warning: {warning}")


@library_app.command("create")
def library_create(
    name: str = typer.Argument(..., help="Collection, project, or reading-list name."),
    kind: str = typer.Option("collection", "--kind", help="project, collection, or reading_list."),
    description: str = typer.Option("", "--description"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Create a collection, project, or reading list."""
    try:
        payload = CollectionCreate(
            name=name,
            kind=_collection_kind(kind),
            description=description,
        )
        summary = _with_library_service(lambda service: service.create_collection(payload))
        if json_output:
            _emit_json_success(
                "collections create",
                build_library_mutation_contract(
                    command="collections create",
                    action="create",
                    resource_kind="collection",
                    resource_id=summary.id,
                    collection=summary,
                ),
            )
        else:
            summary_console.print(f"Created {summary.kind.value} {summary.id}: {summary.name}")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections create", json_output, "collection_not_found")


@library_app.command("list")
def library_list(
    include_archived: bool = typer.Option(False, "--include-archived"),
    kind: str | None = typer.Option(None, "--kind"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """List collections."""
    try:
        resolved_kind = _collection_kind(kind) if kind is not None else None
        collections = _with_library_service(
            lambda service: service.list_collections(
                include_archived=include_archived,
                kind=resolved_kind,
            )
        )
        if json_output:
            _emit_json_success(
                "collections list",
                build_collection_list_contract(collections),
            )
            return
        if not collections:
            summary_console.print("No collections.")
            return
        for item in collections:
            state = "archived" if item.archived else "active"
            summary_console.print(
                f"{item.id} | {item.kind.value} | {state} | "
                f"{item.paper_count} papers | {item.tag_count} tags | "
                f"{item.note_count} notes | {item.pipeline_run_count + item.local_run_count} runs | "
                f"{item.name}"
            )
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections list", json_output, "collection_not_found")


@library_app.command("show")
def library_show(
    collection_id: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Show a collection with its saved papers, tags, notes, and linked runs."""
    try:
        detail = _with_library_service(lambda service: service.get_collection(collection_id))
        if json_output:
            _emit_json_success(
                "collections show",
                build_collection_detail_contract(detail),
            )
            return
        collection = detail.collection
        summary_console.print(f"{collection.id}: {collection.name} ({collection.kind.value})")
        shortcut = "archived" if collection.archived else "active"
        summary_console.print(
            f"State: {shortcut} | Papers: {collection.paper_count} | "
            f"Tags: {collection.tag_count} | Notes: {collection.note_count} | "
            f"Runs: {collection.pipeline_run_count + collection.local_run_count}"
        )
        if collection.description:
            summary_console.print(f"Description: {collection.description}")
        for paper in detail.papers:
            paper_tags = ", ".join(tag.name for tag in paper.tags) or "-"
            summary_console.print(
                f"  Paper {paper.paper_id} (saved {paper.saved_paper_id}) pos={paper.position}: "
                f"{paper.title} | tags={paper_tags} | notes={paper.note_count}"
            )
        for tag in detail.tags:
            summary_console.print(f"  Tag {tag.id}: {tag.name}")
        for note in detail.notes:
            summary_console.print(f"  Note {note.id}: {note.title or '-'} | {note.body[:120]}")
        for run in detail.runs:
            summary_console.print(f"  {run.run_kind} run {run.run_id} ({run.status}): {run.label}")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections show", json_output, "collection_not_found")


@library_app.command("update")
def library_update(
    collection_id: str = typer.Argument(...),
    name: str | None = typer.Option(None, "--name"),
    kind: str | None = typer.Option(None, "--kind"),
    description: str | None = typer.Option(None, "--description"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Update collection metadata."""
    try:
        payload = CollectionUpdate(
            name=name,
            kind=_collection_kind(kind) if kind is not None else None,
            description=description,
        )
        summary = _with_library_service(
            lambda service: service.update_collection(collection_id, payload)
        )
        if json_output:
            _emit_json_success(
                "collections update",
                build_library_mutation_contract(
                    command="collections update",
                    action="update",
                    resource_kind="collection",
                    resource_id=summary.id,
                    collection=summary,
                ),
            )
        else:
            summary_console.print(f"Updated {summary.id}: {summary.name}")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections update", json_output, "collection_not_found")


@library_app.command("archive")
def library_archive(
    collection_id: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Archive a collection (default non-destructive action)."""
    try:
        summary = _with_library_service(lambda service: service.archive_collection(collection_id))
        if json_output:
            _emit_json_success(
                "collections archive",
                build_library_mutation_contract(
                    command="collections archive",
                    action="archive",
                    resource_kind="collection",
                    resource_id=summary.id,
                    collection=summary,
                ),
            )
        else:
            summary_console.print(f"Archived {summary.id}: {summary.name}")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections archive", json_output, "collection_not_found")


@library_app.command("unarchive")
def library_unarchive(
    collection_id: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Restore an archived collection."""
    try:
        summary = _with_library_service(lambda service: service.unarchive_collection(collection_id))
        if json_output:
            _emit_json_success(
                "collections unarchive",
                build_library_mutation_contract(
                    command="collections unarchive",
                    action="unarchive",
                    resource_kind="collection",
                    resource_id=summary.id,
                    collection=summary,
                ),
            )
        else:
            summary_console.print(f"Unarchived {summary.id}: {summary.name}")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections unarchive", json_output, "collection_not_found")


@library_app.command("delete")
def library_delete(
    collection_id: str = typer.Argument(...),
    hard: bool = typer.Option(False, "--hard", help="Permanently delete instead of archiving."),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="With --hard, print the deletion manifest and confirmation token only.",
    ),
    confirm_token: str | None = typer.Option(
        None,
        "--confirm-token",
        help="State-bound token from --hard --dry-run required to execute hard delete.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Archive a collection by default, or safely hard-delete it using a dry-run token."""
    try:
        if hard:
            if dry_run:
                manifest = _with_database_engine(
                    lambda engine: prepare_delete(engine, "collection", collection_id)
                )
                if json_output:
                    _emit_json_success("collections delete", manifest)
                else:
                    _print_deletion_manifest(manifest)
                return
            audit = _with_database_engine(
                lambda engine: execute_delete(engine, "collection", collection_id, confirm_token)
            )
            if json_output:
                _emit_json_success("collections delete", audit)
            else:
                _print_deletion_audit(audit)
            return
        if dry_run or confirm_token is not None:
            raise CliInputError(
                "invalid_argument",
                "--dry-run and --confirm-token require --hard for collection deletion",
            )
        _with_library_service(lambda service: service.delete_collection(collection_id, hard=False))
        if json_output:
            _emit_json_success(
                "collections delete",
                build_library_mutation_contract(
                    command="collections delete",
                    action="archive",
                    resource_kind="collection",
                    resource_id=collection_id,
                ),
            )
        else:
            summary_console.print(f"Archived {collection_id}.")
    except DeletionError as exc:
        _exit_domain_error(
            exc,
            command="collections delete",
            json_output=json_output,
            not_found_code="collection_not_found",
            fallback_code="invalid_argument",
            human_message=f"Error ({exc.code}): {exc}",
            details={"kind": "collection", "id": collection_id},
        )
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections delete", json_output, "collection_not_found")


@library_app.command("save-paper")
def library_save_paper(
    paper_id: int = typer.Argument(..., min=1),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Save a paper (PubMed paper or uploaded document) to the library."""
    try:
        saved = _with_library_service(lambda service: service.save_paper(paper_id))
        if json_output:
            _emit_json_success(
                "collections save-paper",
                build_library_mutation_contract(
                    command="collections save-paper",
                    action="save",
                    resource_kind="saved_paper",
                    resource_id=saved.id,
                    saved_paper=saved,
                ),
            )
        else:
            summary_console.print(f"Saved paper {saved.paper_id} as {saved.id}: {saved.title}")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections save-paper", json_output, "paper_not_found")


@library_app.command("saved")
def library_saved(
    limit: int = typer.Option(100, "--limit", min=1),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """List globally saved papers."""
    try:
        saved_papers = _with_library_service(lambda service: service.list_saved_papers(limit=limit))
        if json_output:
            _emit_json_success(
                "collections saved",
                build_saved_paper_list_contract(saved_papers),
            )
            return
        if not saved_papers:
            summary_console.print("No saved papers.")
            return
        for saved in saved_papers:
            tags = ", ".join(tag.name for tag in saved.tags)
            summary_console.print(
                f"{saved.id} | paper={saved.paper_id} | {saved.title} | tags={tags or '-'}"
            )
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections saved", json_output, "saved_paper_not_found")


@library_app.command("unsave-paper")
def library_unsave_paper(
    saved_paper_id: str = typer.Argument(...),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show deletion manifest only."),
    confirm_token: str | None = typer.Option(
        None, "--confirm-token", help="State-bound token for audited hard delete."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Remove a saved paper and its memberships, tags, and notes."""
    try:
        if dry_run or confirm_token is not None:
            if dry_run:
                result: Any = _with_database_engine(
                    lambda engine: prepare_delete(engine, "saved_paper", saved_paper_id)
                )
            else:
                result = _with_database_engine(
                    lambda engine: execute_delete(
                        engine, "saved_paper", saved_paper_id, confirm_token
                    )
                )
            if json_output:
                _emit_json_success("collections unsave-paper", result)
            elif dry_run:
                _print_deletion_manifest(result)
            else:
                _print_deletion_audit(result)
            return
        _with_library_service(lambda service: service.unsave_paper(saved_paper_id))
        if json_output:
            _emit_json_success(
                "collections unsave-paper",
                build_library_mutation_contract(
                    command="collections unsave-paper",
                    action="unsave",
                    resource_kind="saved_paper",
                    resource_id=saved_paper_id,
                ),
            )
        else:
            summary_console.print(f"Unsaved {saved_paper_id}.")
    except DeletionError as exc:
        _exit_domain_error(
            exc,
            command="collections unsave-paper",
            json_output=json_output,
            not_found_code="saved_paper_not_found",
            fallback_code="invalid_argument",
            human_message=f"Error ({exc.code}): {exc}",
        )
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(
            exc, "collections unsave-paper", json_output, "saved_paper_not_found"
        )


@library_app.command("add-paper")
def library_add_paper(
    collection_id: str = typer.Argument(...),
    paper_id: int = typer.Argument(..., min=1),
    position: int | None = typer.Option(None, "--position", min=0),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Add a paper to a collection, auto-saving it if needed."""
    try:
        paper = _with_library_service(
            lambda service: service.add_paper_to_collection(
                collection_id,
                paper_id,
                position=position,
            )
        )
        if json_output:
            _emit_json_success(
                "collections add-paper",
                build_library_mutation_contract(
                    command="collections add-paper",
                    action="add",
                    resource_kind="collection_paper",
                    resource_id=paper.saved_paper_id,
                    collection_paper=paper,
                ),
            )
        else:
            summary_console.print(
                f"Added paper {paper.paper_id} to {collection_id} as {paper.saved_paper_id} "
                f"at position {paper.position}: {paper.title}"
            )
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections add-paper", json_output, "collection_not_found")


@library_app.command("remove-paper")
def library_remove_paper(
    collection_id: str = typer.Argument(...),
    paper_id: int = typer.Argument(..., min=1),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Remove a paper from a collection without unsaving it globally."""
    try:
        _with_library_service(
            lambda service: service.remove_paper_from_collection(collection_id, paper_id)
        )
        if json_output:
            _emit_json_success(
                "collections remove-paper",
                build_library_mutation_contract(
                    command="collections remove-paper",
                    action="remove",
                    resource_kind="collection",
                    resource_id=collection_id,
                ),
            )
        else:
            summary_console.print(f"Removed paper {paper_id} from {collection_id}.")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections remove-paper", json_output, "collection_not_found")


@library_app.command("tags")
def library_tags(
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """List all tags."""
    try:
        tags = _with_library_service(lambda service: service.list_tags())
        if json_output:
            _emit_json_success("collections tags", build_tag_list_contract(tags))
            return
        if not tags:
            summary_console.print("No tags.")
            return
        for tag in tags:
            summary_console.print(f"{tag.id} | {tag.name} | color={tag.color or '-'}")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections tags", json_output, "tag_not_found")


@library_app.command("create-tag")
def library_create_tag(
    name: str = typer.Argument(...),
    color: str | None = typer.Option(None, "--color"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Create or reuse a tag."""
    try:
        payload = TagCreate(name=name, color=color)
        tag = _with_library_service(lambda service: service.create_tag(payload))
        if json_output:
            _emit_json_success(
                "collections create-tag",
                build_library_mutation_contract(
                    command="collections create-tag",
                    action="create",
                    resource_kind="tag",
                    resource_id=tag.id,
                    tag=tag,
                ),
            )
        else:
            summary_console.print(f"Tag {tag.id}: {tag.name}")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections create-tag", json_output, "tag_not_found")


@library_app.command("tag-paper")
def library_tag_paper(
    saved_paper_id: str = typer.Argument(...),
    tag_name: str = typer.Argument(...),
    color: str | None = typer.Option(None, "--color"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Attach a tag to a saved paper."""
    try:
        tag = _with_library_service(
            lambda service: service.add_tag_to_saved_paper(saved_paper_id, tag_name, color=color)
        )
        if json_output:
            _emit_json_success(
                "collections tag-paper",
                build_library_mutation_contract(
                    command="collections tag-paper",
                    action="tag",
                    resource_kind="saved_paper",
                    resource_id=saved_paper_id,
                    tag=tag,
                ),
            )
        else:
            summary_console.print(f"Tagged saved paper {saved_paper_id} with {tag.name}.")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections tag-paper", json_output, "saved_paper_not_found")


@library_app.command("untag-paper")
def library_untag_paper(
    saved_paper_id: str = typer.Argument(...),
    tag: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Detach a tag from a saved paper by id or name."""
    try:
        _with_library_service(
            lambda service: service.remove_tag_from_saved_paper(saved_paper_id, tag)
        )
        if json_output:
            _emit_json_success(
                "collections untag-paper",
                build_library_mutation_contract(
                    command="collections untag-paper",
                    action="untag",
                    resource_kind="saved_paper",
                    resource_id=saved_paper_id,
                ),
            )
        else:
            summary_console.print(f"Removed tag {tag} from saved paper {saved_paper_id}.")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections untag-paper", json_output, "saved_paper_not_found")


@library_app.command("tag-collection")
def library_tag_collection(
    collection_id: str = typer.Argument(...),
    tag_name: str = typer.Argument(...),
    color: str | None = typer.Option(None, "--color"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Attach a tag to a collection."""
    try:
        tag = _with_library_service(
            lambda service: service.add_tag_to_collection(collection_id, tag_name, color=color)
        )
        if json_output:
            _emit_json_success(
                "collections tag-collection",
                build_library_mutation_contract(
                    command="collections tag-collection",
                    action="tag",
                    resource_kind="collection",
                    resource_id=collection_id,
                    tag=tag,
                ),
            )
        else:
            summary_console.print(f"Tagged collection {collection_id} with {tag.name}.")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(
            exc, "collections tag-collection", json_output, "collection_not_found"
        )


@library_app.command("untag-collection")
def library_untag_collection(
    collection_id: str = typer.Argument(...),
    tag: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Detach a tag from a collection by id or name."""
    try:
        _with_library_service(
            lambda service: service.remove_tag_from_collection(collection_id, tag)
        )
        if json_output:
            _emit_json_success(
                "collections untag-collection",
                build_library_mutation_contract(
                    command="collections untag-collection",
                    action="untag",
                    resource_kind="collection",
                    resource_id=collection_id,
                ),
            )
        else:
            summary_console.print(f"Removed tag {tag} from collection {collection_id}.")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(
            exc, "collections untag-collection", json_output, "collection_not_found"
        )


@library_app.command("delete-tag")
def library_delete_tag(
    tag_id: str = typer.Argument(...),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show deletion manifest only."),
    confirm_token: str | None = typer.Option(
        None, "--confirm-token", help="State-bound token for audited hard delete."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Delete a tag and detach it from all targets."""
    try:
        if dry_run or confirm_token is not None:
            if dry_run:
                result: Any = _with_database_engine(
                    lambda engine: prepare_delete(engine, "tag", tag_id)
                )
            else:
                result = _with_database_engine(
                    lambda engine: execute_delete(engine, "tag", tag_id, confirm_token)
                )
            if json_output:
                _emit_json_success("collections delete-tag", result)
            elif dry_run:
                _print_deletion_manifest(result)
            else:
                _print_deletion_audit(result)
            return
        _with_library_service(lambda service: service.delete_tag(tag_id))
        if json_output:
            _emit_json_success(
                "collections delete-tag",
                build_library_mutation_contract(
                    command="collections delete-tag",
                    action="delete",
                    resource_kind="tag",
                    resource_id=tag_id,
                ),
            )
        else:
            summary_console.print(f"Deleted tag {tag_id}.")
    except DeletionError as exc:
        _exit_domain_error(
            exc,
            command="collections delete-tag",
            json_output=json_output,
            not_found_code="tag_not_found",
            fallback_code="invalid_argument",
            human_message=f"Error ({exc.code}): {exc}",
        )
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections delete-tag", json_output, "tag_not_found")


@library_app.command("note")
def library_note(
    body: str = typer.Option(..., "--body"),
    title: str | None = typer.Option(None, "--title"),
    collection_id: str | None = typer.Option(None, "--collection-id"),
    saved_paper_id: str | None = typer.Option(None, "--saved-paper-id"),
    run_id: str | None = typer.Option(None, "--run-id"),
    local_run_id: str | None = typer.Option(None, "--local-run-id"),
    claim_id: str | None = typer.Option(None, "--claim-id"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Create a note attached to exactly one collection, saved paper, run, or claim."""
    try:
        payload = NoteCreate(
            body=body,
            title=title,
            collection_id=collection_id,
            saved_paper_id=saved_paper_id,
            run_id=run_id,
            local_run_id=local_run_id,
            ledger_claim_id=claim_id,
        )
        note = _with_library_service(lambda service: service.create_note(payload))
        if json_output:
            _emit_json_success(
                "collections note",
                build_library_mutation_contract(
                    command="collections note",
                    action="create",
                    resource_kind="note",
                    resource_id=note.id,
                    note=note,
                ),
            )
        else:
            summary_console.print(
                f"Created note {note.id} on {note.target_kind} {note.target_id}: {note.body[:120]}"
            )
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections note", json_output, "not_found")


@library_app.command("notes")
def library_notes(
    collection_id: str | None = typer.Option(None, "--collection-id"),
    saved_paper_id: str | None = typer.Option(None, "--saved-paper-id"),
    run_id: str | None = typer.Option(None, "--run-id"),
    local_run_id: str | None = typer.Option(None, "--local-run-id"),
    claim_id: str | None = typer.Option(None, "--claim-id"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """List notes for one target."""
    try:
        notes = _with_library_service(
            lambda service: service.list_notes(
                collection_id=collection_id,
                saved_paper_id=saved_paper_id,
                run_id=run_id,
                local_run_id=local_run_id,
                ledger_claim_id=claim_id,
            )
        )
        if json_output:
            _emit_json_success("collections notes", build_note_list_contract(notes))
            return
        if not notes:
            summary_console.print("No notes.")
            return
        for note in notes:
            summary_console.print(
                f"{note.id} | {note.target_kind}={note.target_id} | "
                f"{note.title or '-'} | {note.body[:120]}"
            )
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections notes", json_output, "note_not_found")


@library_app.command("update-note")
def library_update_note(
    note_id: str = typer.Argument(...),
    title: str | None = typer.Option(None, "--title"),
    body: str | None = typer.Option(None, "--body"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Update a note's title and/or body."""
    try:
        payload = NoteUpdate(
            title=title,
            body=body,
        )
        if title is None and body is None:
            raise ValueError("provide --title and/or --body")
        note = _with_library_service(lambda service: service.update_note(note_id, payload))
        if json_output:
            _emit_json_success(
                "collections update-note",
                build_library_mutation_contract(
                    command="collections update-note",
                    action="update",
                    resource_kind="note",
                    resource_id=note.id,
                    note=note,
                ),
            )
        else:
            summary_console.print(f"Updated note {note.id}.")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections update-note", json_output, "note_not_found")


@library_app.command("delete-note")
def library_delete_note(
    note_id: str = typer.Argument(...),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show deletion manifest only."),
    confirm_token: str | None = typer.Option(
        None, "--confirm-token", help="State-bound token for audited hard delete."
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Delete a note."""
    try:
        if dry_run or confirm_token is not None:
            if dry_run:
                result: Any = _with_database_engine(
                    lambda engine: prepare_delete(engine, "note", note_id)
                )
            else:
                result = _with_database_engine(
                    lambda engine: execute_delete(engine, "note", note_id, confirm_token)
                )
            if json_output:
                _emit_json_success("collections delete-note", result)
            elif dry_run:
                _print_deletion_manifest(result)
            else:
                _print_deletion_audit(result)
            return
        _with_library_service(lambda service: service.delete_note(note_id))
        if json_output:
            _emit_json_success(
                "collections delete-note",
                build_library_mutation_contract(
                    command="collections delete-note",
                    action="delete",
                    resource_kind="note",
                    resource_id=note_id,
                ),
            )
        else:
            summary_console.print(f"Deleted note {note_id}.")
    except DeletionError as exc:
        _exit_domain_error(
            exc,
            command="collections delete-note",
            json_output=json_output,
            not_found_code="note_not_found",
            fallback_code="invalid_argument",
            human_message=f"Error ({exc.code}): {exc}",
        )
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections delete-note", json_output, "note_not_found")


@library_app.command("link-run")
def library_link_run(
    collection_id: str = typer.Argument(...),
    run_id: str = typer.Argument(...),
    local: bool = typer.Option(False, "--local", help="Link a local corpus run instead."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Link a pipeline or local run to a collection."""
    try:
        linked = _with_library_service(
            lambda service: (
                service.link_local_run(collection_id, run_id)
                if local
                else service.link_run(collection_id, run_id)
            )
        )
        if json_output:
            _emit_json_success(
                "collections link-run",
                build_library_mutation_contract(
                    command="collections link-run",
                    action="link",
                    resource_kind="run",
                    resource_id=linked.run_id,
                    run=linked,
                ),
            )
        else:
            summary_console.print(
                f"Linked {linked.run_kind} run {linked.run_id} to {collection_id}."
            )
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections link-run", json_output, "run_not_found")


@library_app.command("unlink-run")
def library_unlink_run(
    collection_id: str = typer.Argument(...),
    run_id: str = typer.Argument(...),
    local: bool = typer.Option(False, "--local", help="Unlink a local corpus run instead."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Unlink a pipeline or local run from a collection."""
    try:
        _with_library_service(
            lambda service: (
                service.unlink_local_run(collection_id, run_id)
                if local
                else service.unlink_run(collection_id, run_id)
            )
        )
        if json_output:
            _emit_json_success(
                "collections unlink-run",
                build_library_mutation_contract(
                    command="collections unlink-run",
                    action="unlink",
                    resource_kind="run",
                    resource_id=run_id,
                ),
            )
        else:
            summary_console.print(f"Unlinked run {run_id} from {collection_id}.")
    except (LookupError, ValueError, ValidationError) as exc:
        _library_command_error(exc, "collections unlink-run", json_output, "run_not_found")


def _format_diff_value(value: Any) -> str:
    if isinstance(value, str):
        rendered = repr(value)
    else:
        rendered = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return rendered if len(rendered) <= 240 else rendered[:240] + "..."


def _print_diff_changes(report: DiffReport) -> None:
    left = report.left
    right = report.right
    assessment = report.reproducibility
    summary_console.print(f"Diff {left.kind}: {left.id} -> {right.id}")
    if left.label or right.label:
        summary_console.print(f"Subjects: {left.label or left.id} -> {right.label or right.id}")
    repro_text = (
        f"{assessment.status} · expected={assessment.expected_differences} · "
        f"deterministic_reproducible={assessment.deterministically_reproducible}"
    )
    summary_console.print(f"Reproducibility: {repro_text}")
    summary_console.print(
        "Digests: "
        f"config {report.hashes.left.config_fingerprint} -> "
        f"{report.hashes.right.config_fingerprint} · "
        f"corpus {report.hashes.left.corpus_hash} -> {report.hashes.right.corpus_hash} · "
        f"evidence {report.hashes.left.evidence_digest[:12]} -> "
        f"{report.hashes.right.evidence_digest[:12]} · "
        f"deterministic {report.hashes.left.deterministic_output_digest[:12]} -> "
        f"{report.hashes.right.deterministic_output_digest[:12]} · "
        f"model {report.hashes.left.model_output_digest[:12]} -> "
        f"{report.hashes.right.model_output_digest[:12]}"
    )
    summary_console.print(
        f"Changes: total={report.counts.total} available={report.counts.available} "
        f"config={report.counts.config} evidence={report.counts.evidence} "
        f"model_output={report.counts.model_output} artifacts={report.counts.artifacts}"
    )
    for label, changes in (
        ("Config changes", report.config_changes),
        ("Evidence changes", report.evidence_changes),
        ("Model output changes", report.model_output_changes),
    ):
        summary_console.print(label)
        if not changes:
            summary_console.print("- (none)")
            continue
        for entry in changes:
            before = _format_diff_value(entry.before)
            after = _format_diff_value(entry.after)
            suffix = ""
            if entry.before_truncated or entry.after_truncated:
                suffix = f" (truncated before={entry.before_sha256} after={entry.after_sha256})"
            summary_console.print(
                f"- {entry.change} {entry.path} "
                f"(deterministic={entry.deterministic}): {before} -> {after}{suffix}"
            )
    if report.artifact_changes:
        summary_console.print("Informational artifact changes")
        for artifact in report.artifact_changes:
            summary_console.print(
                f"- {artifact.change} {artifact.role}: "
                f"{(artifact.left_sha256 or '-')[:12]} -> "
                f"{(artifact.right_sha256 or '-')[:12]}"
            )
    if report.truncated:
        summary_console.print("Warning: diff truncated: " + ", ".join(report.truncation_reasons))
    for note in assessment.notes:
        summary_console.print(f"Note: {note}")
    for warning in report.warnings:
        summary_console.print(f"Warning: {warning}")


@app.command("diff")
def diff_runs(
    left_run_id: str = typer.Argument(..., help="Left pipeline or local run id."),
    right_run_id: str = typer.Argument(..., help="Right pipeline or local run id."),
    local: bool = typer.Option(False, "--local", help="Compare local corpus runs instead."),
    max_entries: int = typer.Option(500, "--max-entries", min=1, max=2000),
    max_value_chars: int = typer.Option(500, "--max-value-chars", min=50, max=5000),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Compare two completed runs with deterministic reproducibility checks."""
    settings = get_settings()
    configure_logging(settings.log_level)
    ensure_runtime_dirs(settings)
    run_migrations(settings.db.url)
    engine = create_db_engine(settings.db.url)
    try:
        query = DiffQuery(max_entries=max_entries, max_value_chars=max_value_chars)
        report = (
            build_local_run_diff(engine, left_run_id, right_run_id, query)
            if local
            else build_pipeline_run_diff(engine, left_run_id, right_run_id, query)
        )
        if json_output:
            _emit_json_success("diff", report)
        else:
            _print_diff_changes(report)
    except DiffError as exc:
        _exit_domain_error(
            exc,
            command="diff",
            json_output=json_output,
            not_found_code="run_not_found",
            fallback_code="diff_failed",
            human_message=f"Error ({exc.code}): {exc}",
            details={"local": local},
        )
    except (LookupError, OSError, ValueError, ValidationError) as exc:
        _exit_domain_error(
            exc,
            command="diff",
            json_output=json_output,
            not_found_code="run_not_found",
            fallback_code="diff_failed",
            human_message=f"Error: {exc}",
            details={"local": local},
        )
    finally:
        engine.dispose()


def _print_audit_verification(
    report: AuditVerificationReport,
    *,
    subject_label: str | None = None,
) -> None:
    label = f" for {subject_label}" if subject_label else ""
    if report.verified:
        summary_console.print(f"Audit bundle verified{label}.")
        if report.bundle_hash:
            summary_console.print(f"Bundle hash: {report.bundle_hash}")
        if report.checks:
            summary_console.print("Checks: " + ", ".join(report.checks))
        return
    summary_console.print(f"Audit verification failed{label}.")
    for error in report.errors:
        location = f" ({error.location})" if error.location else ""
        summary_console.print(f"- {error.code}{location}: {error.message}")


def _audit_failure_error(report: AuditVerificationReport) -> CliError:
    if report.error_codes == ["run_not_found"]:
        return make_cli_error(
            "run_not_found",
            "audit subject run was not found",
            details={"error_codes": report.error_codes},
        )
    if any(
        code.startswith("bundle_file_")
        or code in {"unsupported_schema_version", "bundle_schema_invalid"}
        for code in report.error_codes
    ):
        return make_cli_error(
            "invalid_audit_bundle",
            "audit bundle is missing or malformed",
            details={"error_codes": report.error_codes},
        )
    return make_cli_error(
        "audit_verification_failed",
        "audit bundle verification failed",
        details={"error_codes": report.error_codes},
    )


@audit_app.command("export")
def audit_export(
    run_id: str = typer.Argument(..., help="Completed pipeline or local run id."),
    local: bool = typer.Option(False, "--local", help="Export a local corpus run instead."),
    output: Path | None = typer.Option(  # noqa: B008
        None,
        "--output",
        help="Optional bundle output path (defaults to audit_bundle.json beside artifacts).",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Build and write a canonical audit bundle for a completed run."""
    settings = get_settings()
    configure_logging(settings.log_level)
    service = None
    try:
        service = create_audit_service(settings)
        result = (
            service.export_local_bundle(run_id, output_path=output)
            if local
            else service.export_pipeline_bundle(run_id, output_path=output)
        )
        if json_output:
            _emit_json_success("audit export", build_audit_export_contract(result))
        else:
            summary_console.print(
                f"Exported {result.subject_kind} audit bundle: {result.bundle_path}"
            )
            summary_console.print(f"Bundle hash: {result.bundle_hash}")
    except AuditBundleError as exc:
        _exit_domain_error(
            exc,
            command="audit export",
            json_output=json_output,
            not_found_code="run_not_found",
            fallback_code="invalid_audit_bundle",
            human_message=f"Error [{exc.code}]: {exc}",
            details={"local": local},
        )
    except (LookupError, OSError, ValueError) as exc:
        _exit_domain_error(
            exc,
            command="audit export",
            json_output=json_output,
            not_found_code="run_not_found",
            fallback_code="invalid_audit_bundle",
            human_message=f"Error: {exc}",
            details={"local": local},
        )
    finally:
        if service is not None:
            service.close()


@audit_app.command("verify")
def audit_verify(
    run_id: str = typer.Argument(..., help="Completed pipeline or local run id."),
    local: bool = typer.Option(False, "--local", help="Verify a local corpus run instead."),
    expected_bundle_hash: str | None = typer.Option(
        None,
        "--expected-bundle-hash",
        help="Optional externally anchored expected bundle SHA-256 hex digest.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Verify a persisted run audit bundle and its artifacts."""
    settings = get_settings()
    configure_logging(settings.log_level)
    service = None
    try:
        service = create_audit_service(settings)
        report = (
            service.verify_local_run(run_id, expected_bundle_hash=expected_bundle_hash)
            if local
            else service.verify_pipeline_run(
                run_id,
                expected_bundle_hash=expected_bundle_hash,
            )
        )
        if json_output:
            contract = build_audit_verification_contract(report)
            if report.verified:
                _emit_json_success("audit verify", contract)
            else:
                _emit_json_failure(
                    "audit verify",
                    _audit_failure_error(report),
                    data=contract,
                )
        else:
            _print_audit_verification(report, subject_label=run_id)
        if not report.verified:
            raise typer.Exit(code=1)
    except (LookupError, OSError, ValueError) as exc:
        _exit_domain_error(
            exc,
            command="audit verify",
            json_output=json_output,
            not_found_code="run_not_found",
            fallback_code="invalid_audit_bundle",
            human_message=f"Error: {exc}",
            details={"local": local},
        )
    finally:
        if service is not None:
            service.close()


@audit_app.command("verify-bundle")
def audit_verify_bundle(
    bundle_path: Path = typer.Argument(  # noqa: B008
        ..., help="Path to an audit_bundle.json file."
    ),
    artifact_root: Path | None = typer.Option(  # noqa: B008
        None,
        "--artifact-root",
        help="Directory containing referenced artifacts (defaults to bundle directory).",
    ),
    expected_bundle_hash: str | None = typer.Option(
        None,
        "--expected-bundle-hash",
        help="Optional externally anchored expected bundle SHA-256 hex digest.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Verify a standalone audit bundle and its artifacts without database access."""
    try:
        report = verify_audit_bundle_file(
            bundle_path,
            artifact_root=artifact_root,
            expected_bundle_hash=expected_bundle_hash,
        )
        if json_output:
            contract = build_audit_verification_contract(report)
            if report.verified:
                _emit_json_success("audit verify-bundle", contract)
            else:
                _emit_json_failure(
                    "audit verify-bundle",
                    _audit_failure_error(report),
                    data=contract,
                )
        else:
            _print_audit_verification(report)
        if not report.verified:
            raise typer.Exit(code=1)
    except (LookupError, OSError, ValueError) as exc:
        _exit_domain_error(
            exc,
            command="audit verify-bundle",
            json_output=json_output,
            fallback_code="invalid_audit_bundle",
            human_message=f"Error: {exc}",
        )


def _normalize_sqlite_arg(value: str | None, default_url: str) -> str:
    if value is None:
        return default_url
    if value.startswith("sqlite:"):
        return value
    return f"sqlite:///{Path(value)}"


def _data_command_error(
    exc: Exception,
    *,
    command: str,
    json_output: bool,
    not_found_code: str = "not_found",
    fallback_code: str = "export_invalid",
) -> None:
    code = getattr(exc, "code", None)
    human = f"Error [{code}]: {exc}" if isinstance(code, str) else f"Error: {exc}"
    _exit_domain_error(
        exc,
        command=command,
        json_output=json_output,
        not_found_code=not_found_code,
        fallback_code=fallback_code,
        human_message=human,
    )


@export_app.command("workspace")
def export_workspace_command(
    output: Path = typer.Option(  # noqa: B008
        ...,
        "--output",
        "-o",
        help="Output .zip archive path.",
    ),
    include_run_metadata: bool = typer.Option(
        False,
        "--include-run-metadata",
        help="Include full referenced run child tables/dossiers.",
    ),
    include_artifacts: bool = typer.Option(
        False,
        "--include-artifacts",
        help="Include referenced run report/audit artifacts.",
    ),
    include_raw_cache: bool = typer.Option(
        False,
        "--include-raw-cache",
        help="Include redacted HTTP cache rows (raw LLM calls remain excluded).",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Export workspace library data plus referenced papers and runs."""
    try:
        result = _with_database_engine(
            lambda engine: export_workspace(
                engine,
                output,
                include_run_metadata=include_run_metadata,
                include_artifacts=include_artifacts,
                include_raw_cache=include_raw_cache,
            )
        )
        if json_output:
            _emit_json_success("export workspace", result)
        else:
            _print_export_result(result)
    except (ExportError, LookupError, ValueError, OSError, ValidationError) as exc:
        _data_command_error(
            exc, command="export workspace", json_output=json_output, fallback_code="export_invalid"
        )


@export_app.command("library")
def export_library_command(
    output: Path = typer.Option(  # noqa: B008
        ...,
        "--output",
        "-o",
        help="Output .zip archive path.",
    ),
    include_run_metadata: bool = typer.Option(
        False,
        "--include-run-metadata",
        help="Include full referenced run child tables/dossiers.",
    ),
    include_artifacts: bool = typer.Option(
        False,
        "--include-artifacts",
        help="Include referenced run report/audit artifacts.",
    ),
    include_raw_cache: bool = typer.Option(
        False,
        "--include-raw-cache",
        help="Include redacted HTTP cache rows (raw LLM calls remain excluded).",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Export library collections, saved papers, tags, notes, and run links."""
    try:
        result = _with_database_engine(
            lambda engine: export_library(
                engine,
                output,
                include_run_metadata=include_run_metadata,
                include_artifacts=include_artifacts,
                include_raw_cache=include_raw_cache,
            )
        )
        if json_output:
            _emit_json_success("export library", result)
        else:
            _print_export_result(result)
    except (ExportError, LookupError, ValueError, OSError, ValidationError) as exc:
        _data_command_error(
            exc, command="export library", json_output=json_output, fallback_code="export_invalid"
        )


@export_app.command("run")
def export_run_command(
    run_id: str = typer.Argument(..., help="Pipeline or local corpus run id."),
    output: Path = typer.Option(  # noqa: B008
        ...,
        "--output",
        "-o",
        help="Output .zip archive path.",
    ),
    kind: str = typer.Option(
        "auto",
        "--kind",
        help="Run kind: auto, pipeline, or local.",
    ),
    local: bool = typer.Option(False, "--local", help="Export a local corpus run."),
    include_artifacts: bool = typer.Option(
        True,
        "--include-artifacts/--no-include-artifacts",
        help="Include referenced run report/audit artifacts.",
    ),
    include_raw_cache: bool = typer.Option(
        False,
        "--include-raw-cache",
        help="Include redacted HTTP cache rows (raw LLM calls remain excluded).",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Export one pipeline or local run with report and provenance metadata."""
    try:
        resolved_kind = "local" if local else kind.strip().casefold()
        if resolved_kind not in {"auto", "pipeline", "local"}:
            raise CliInputError(
                "invalid_argument", "run kind must be one of: auto, pipeline, local"
            )
        run_kind: Any = resolved_kind
        result = _with_database_engine(
            lambda engine: export_run(
                engine,
                run_id,
                output,
                run_kind=run_kind,
                include_artifacts=include_artifacts,
                include_raw_cache=include_raw_cache,
            )
        )
        if json_output:
            _emit_json_success("export run", result)
        else:
            _print_export_result(result)
    except (ExportError, LookupError, ValueError, OSError, ValidationError) as exc:
        _data_command_error(
            exc,
            command="export run",
            json_output=json_output,
            not_found_code="run_not_found",
            fallback_code="export_invalid",
        )


@app.command("import")
def import_export_command(
    archive_path: Path = typer.Argument(  # noqa: B008
        ..., help="Path to a synapse-export-v1 .zip archive."
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Validate the archive and check conflicts without writing data.",
    ),
    extract_artifacts: Path | None = typer.Option(  # noqa: B008
        None,
        "--extract-artifacts",
        help="Optional directory to extract validated export artifacts into.",
    ),
    overwrite_artifacts: bool = typer.Option(
        False,
        "--overwrite-artifacts",
        help="Allow replacing existing extracted artifact files.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Validate and transactionally import a Synapse export archive."""
    try:
        result = _with_database_engine(
            lambda engine: import_export(
                engine,
                archive_path,
                dry_run=dry_run,
                extract_artifacts=extract_artifacts,
                overwrite_artifacts=overwrite_artifacts,
            )
        )
        if json_output:
            _emit_json_success("import", result)
        else:
            action = "Validated" if result.dry_run else "Imported"
            summary_console.print(
                f"{action} {result.export_kind} export {result.source_path}: "
                f"{result.total_rows} rows across {len(result.imported_counts)} tables."
            )
            for table, count in sorted(result.imported_counts.items()):
                summary_console.print(f"  {table}: {count}")
            if result.artifacts:
                summary_console.print("Extracted artifacts: " + ", ".join(result.artifacts))
    except (ExportError, LookupError, ValueError, OSError, ValidationError) as exc:
        _data_command_error(
            exc,
            command="import",
            json_output=json_output,
            not_found_code="export_invalid",
            fallback_code="export_invalid",
        )


@app.command("delete")
def delete_target_command(
    target_kind: str = typer.Argument(
        ..., help="Target kind: collection, saved_paper, tag, note, run, or local_run."
    ),
    target_id: str = typer.Argument(..., help="Target record id."),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Show exact affected/retained rows and a confirmation token without deleting.",
    ),
    confirm_token: str | None = typer.Option(
        None,
        "--confirm-token",
        help="State-bound token from --dry-run required to execute the hard delete.",
    ),
    delete_artifacts: bool = typer.Option(
        False,
        "--delete-artifacts",
        help="Also delete run/local-run report and audit artifact files.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Preview or execute an audited hard delete."""
    try:
        if dry_run:
            manifest = _with_database_engine(
                lambda engine: prepare_delete(engine, target_kind, target_id)
            )
            if json_output:
                _emit_json_success("delete", manifest)
            else:
                _print_deletion_manifest(manifest)
            return
        audit = _with_database_engine(
            lambda engine: execute_delete(
                engine,
                target_kind,
                target_id,
                confirm_token,
                delete_artifacts=delete_artifacts,
            )
        )
        if json_output:
            _emit_json_success("delete", audit)
        else:
            _print_deletion_audit(audit)
    except DeletionError as exc:
        _exit_domain_error(
            exc,
            command="delete",
            json_output=json_output,
            not_found_code="delete_target_not_found",
            fallback_code="invalid_argument",
            human_message=f"Error ({exc.code}): {exc}",
            details={"kind": target_kind, "id": target_id},
        )
    except (LookupError, ValueError, OSError, ValidationError) as exc:
        _data_command_error(
            exc,
            command="delete",
            json_output=json_output,
            not_found_code="delete_target_not_found",
            fallback_code="invalid_argument",
        )


@backup_app.command("create")
def backup_create_command(
    output: Path = typer.Option(  # noqa: B008
        ...,
        "--output",
        "-o",
        help="Backup database file output path.",
    ),
    manifest: Path | None = typer.Option(  # noqa: B008
        None,
        "--manifest",
        help="Optional companion manifest path.",
    ),
    db_url: str | None = typer.Option(
        None,
        "--db-url",
        help="SQLite URL or path to back up (defaults to configured database).",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Create a consistent SQLite online backup with a checksummed manifest."""
    try:
        source = _normalize_sqlite_arg(db_url, get_settings().db.url)
        result = create_backup(source, output, manifest_path=manifest)
        if json_output:
            _emit_json_success("backup create", result)
        else:
            summary_console.print(f"Created backup: {result.backup_path}")
            summary_console.print(f"Manifest: {result.manifest_path}")
            summary_console.print(
                f"Revision: {result.manifest.db_schema_revision} | "
                f"bytes: {result.manifest.bytes} | "
                f"sha256: {result.manifest.backup_sha256}"
            )
    except (BackupError, LookupError, ValueError, OSError, ValidationError) as exc:
        _data_command_error(
            exc, command="backup create", json_output=json_output, fallback_code="backup_invalid"
        )


def _backup_verification_error_code(report: Any) -> str:
    codes = set(report.error_codes)
    if "schema_too_new" in codes:
        return "backup_schema_too_new"
    if "checksum_mismatch" in codes or "size_mismatch" in codes:
        return "backup_checksum_mismatch"
    return "backup_invalid"


@backup_app.command("verify")
def backup_verify_command(
    backup_path: Path = typer.Argument(  # noqa: B008
        ..., help="Path to a SQLite backup file."
    ),
    manifest: Path | None = typer.Option(  # noqa: B008
        None, "--manifest", help="Optional companion manifest path."
    ),
    expected_sha256: str | None = typer.Option(
        None,
        "--expected-sha256",
        help="Optional externally anchored expected backup SHA-256.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Verify backup checksum, manifest, SQLite integrity, FKs, and schema revision."""
    try:
        report = verify_backup(
            backup_path,
            manifest_path=manifest,
            expected_sha256=expected_sha256,
        )
        if json_output:
            if report.verified:
                _emit_json_success("backup verify", report)
            else:
                _emit_json_failure(
                    "backup verify",
                    make_cli_error(
                        _backup_verification_error_code(report),
                        "backup verification failed: " + ", ".join(report.error_codes),
                        details={"error_codes": report.error_codes},
                    ),
                    data=report,
                )
        else:
            if report.verified:
                summary_console.print(f"Backup verified: {report.backup_path}")
                summary_console.print(
                    f"Revision: {report.db_schema_revision} | bytes: {report.bytes} | "
                    f"sha256: {report.backup_sha256}"
                )
            else:
                summary_console.print(f"Backup verification failed: {report.backup_path}")
                for error in report.errors:
                    summary_console.print(f"- {error.code}: {error.message}")
        if not report.verified:
            raise typer.Exit(code=1)
    except typer.Exit:
        raise
    except (BackupError, LookupError, ValueError, OSError, ValidationError) as exc:
        _data_command_error(
            exc, command="backup verify", json_output=json_output, fallback_code="backup_invalid"
        )


@backup_app.command("restore")
def backup_restore_command(
    backup_path: Path = typer.Argument(  # noqa: B008
        ..., help="Path to a SQLite backup file."
    ),
    target: str | None = typer.Option(
        None,
        "--target",
        help="Target SQLite URL or path (defaults to configured database).",
    ),
    manifest: Path | None = typer.Option(  # noqa: B008
        None, "--manifest", help="Optional companion manifest path."
    ),
    replace: bool = typer.Option(
        False,
        "--replace",
        help="Explicitly allow atomically replacing an existing target database.",
    ),
    expected_sha256: str | None = typer.Option(
        None,
        "--expected-sha256",
        help="Optional externally anchored expected backup SHA-256.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Validate, migrate if needed, and atomically restore a SQLite backup."""
    try:
        settings = get_settings()
        target_arg = _normalize_sqlite_arg(target, settings.db.url)
        result = restore_backup(
            backup_path,
            target_arg,
            manifest_path=manifest,
            replace=replace,
            expected_sha256=expected_sha256,
        )
        if json_output:
            _emit_json_success("backup restore", result)
        else:
            summary_console.print(f"Restored backup to: {result.target_path}")
            summary_console.print(
                f"Schema: {result.source_schema_revision} -> {result.final_schema_revision} "
                f"(migrated={result.migrated}) | replaced={result.replaced}"
            )
            summary_console.print(f"SHA-256: {result.target_sha256}")
    except (BackupError, LookupError, ValueError, OSError, ValidationError) as exc:
        _data_command_error(
            exc, command="backup restore", json_output=json_output, fallback_code="restore_failed"
        )


def _with_agent_runtime(action: Any) -> Any:
    settings = get_settings()
    runtime = create_agent_runtime(settings)
    try:
        return action(runtime)
    finally:
        runtime.close()


@mcp_app.command("tools")
def mcp_tools(
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """List bounded MCP tool names, scopes, and schemas."""
    try:
        catalog = _with_agent_runtime(lambda runtime: runtime.catalog())
        if json_output:
            _emit_json_success("mcp tools", catalog)
            return
        for tool in catalog.tools:
            mode = "read-only" if tool.read_only else "mutation"
            summary_console.print(
                f"{tool.name} | scope={tool.required_scope} | {mode} | {tool.description}"
            )
    except (AgentError, ValueError, OSError) as exc:
        _data_command_error(
            exc,
            command="mcp tools",
            json_output=json_output,
            fallback_code="validation_error",
        )


@mcp_app.command("serve")
def mcp_serve() -> None:
    """Serve MCP JSON-RPC over stdio (stdout is protocol-only; logs go to stderr)."""
    settings = get_settings()
    runtime = create_agent_runtime(settings)
    try:
        server = McpStdioServer(runtime)
        server.serve()
    except AgentError as exc:
        typer.echo(f"Error [{exc.code}]: {exc.message}", err=True)
        raise typer.Exit(code=1) from exc
    except KeyboardInterrupt:
        pass
    finally:
        runtime.close()


@api_app.command("serve")
def api_serve(
    host: str | None = typer.Option(
        None,
        "--host",
        help="Bind host (defaults to configured loopback host).",
    ),
    port: int | None = typer.Option(
        None,
        "--port",
        min=0,
        max=65535,
        help="Bind port (defaults to configured agent API port).",
    ),
    allow_remote: bool = typer.Option(
        False,
        "--allow-remote",
        help="Explicitly allow binding to a non-loopback address.",
    ),
) -> None:
    """Serve the optional token-authenticated local HTTP agent API."""
    settings = get_settings()
    runtime = create_agent_runtime(settings)
    try:
        runtime.authorizer.configured_token()
        server = create_http_server(
            runtime,
            host=host,
            port=port,
            allow_remote=allow_remote,
        )
        raw_host, bound_port = server.server_address[:2]
        bound_host = raw_host.decode("utf-8") if isinstance(raw_host, bytes) else str(raw_host)
        summary_console.print(
            f"Serving Synapse local agent API on http://{bound_host}:{bound_port}"
        )
        try:
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    except AgentError as exc:
        typer.echo(f"Error [{exc.code}]: {exc.message}", err=True)
        raise typer.Exit(code=1) from exc
    finally:
        runtime.close()


@api_app.command("schema")
def api_schema(
    output: Path | None = typer.Option(  # noqa: B008
        None,
        "--output",
        "-o",
        help="Optional output path for the OpenAPI 3.1 JSON document.",
    ),
) -> None:
    """Print or write the OpenAPI 3.1 schema generated from the agent tool catalog."""
    try:
        runtime = create_agent_runtime(get_settings())
        try:
            schema = build_openapi_schema(runtime)
        finally:
            runtime.close()
        rendered = json.dumps(schema, indent=2, sort_keys=True) + "\n"
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
            summary_console.print(f"Wrote OpenAPI schema: {output}")
        else:
            typer.echo(rendered, nl=False)
    except (AgentError, ValueError, OSError) as exc:
        _data_command_error(
            exc,
            command="api schema",
            json_output=False,
            fallback_code="validation_error",
        )


def _with_claim_ledger_service(action: Any) -> Any:
    settings = get_settings()
    service = create_claim_ledger_service(settings)
    try:
        return action(service)
    finally:
        service.close()


def _print_claim_detail(detail: Any) -> None:
    claim = detail.claim
    summary_console.print(
        f"{claim.id} | {claim.status} | {claim.subject} {claim.predicate} {claim.object} | "
        f"polarity={claim.polarity} | key={claim.claim_key}"
    )
    summary_console.print(
        f"Evidence: supporting={claim.supporting_count} opposing={claim.opposing_count} "
        f"context={claim.context_count} notes={claim.note_count} links={claim.link_count} | "
        f"history_verified={detail.history_verified}"
    )
    for item in detail.evidence:
        summary_console.print(
            f"  evidence {item.id} [{item.stance}] doc_claim={item.document_claim_id} "
            f"document={item.document_id}: {item.quote[:160]}"
        )
    for link in detail.links:
        summary_console.print(f"  link {link.id} [{link.role}] {link.target_kind}={link.target_id}")
    for note in detail.notes:
        summary_console.print(f"  note {note.id}: {note.title or '-'} | {note.body[:160]}")
    for event in detail.status_history:
        summary_console.print(
            f"  history #{event.sequence}: {event.from_status or '-'} -> {event.to_status} "
            f"by {event.reviewer}: {event.reason} (hash={event.event_hash[:12]})"
        )


def _claim_command_error(
    exc: Exception,
    command: str,
    json_output: bool,
    *,
    not_found_code: str = "claim_not_found",
) -> None:
    human_code = getattr(exc, "code", None)
    human = f"Error [{human_code}]: {exc}" if isinstance(human_code, str) else f"Error: {exc}"
    _exit_domain_error(
        exc,
        command=command,
        json_output=json_output,
        not_found_code=not_found_code,
        fallback_code="invalid_argument",
        human_message=human,
    )


@claims_app.command("create")
def claims_create(
    collection_id: str = typer.Argument(...),
    subject: str = typer.Option(..., "--subject"),
    predicate: str = typer.Option(..., "--predicate"),
    object_: str = typer.Option(..., "--object"),
    polarity: str = typer.Option("positive", "--polarity"),
    qualifier: list[str] | None = typer.Option(None, "--qualifier"),  # noqa: B008
    reviewer: str = typer.Option("local", "--reviewer"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Create a canonical claim in a collection's ledger."""
    try:
        detail = _with_claim_ledger_service(
            lambda service: service.create_claim(
                collection_id,
                subject=subject,
                predicate=predicate,
                object_=object_,
                polarity=polarity,
                qualifiers=qualifier or [],
                reviewer=reviewer,
            )
        )
        if json_output:
            _emit_json_success(
                "claims create",
                ClaimMutationViewV1(
                    command="claims create",
                    action="create",
                    resource_id=detail.claim.id,
                    detail=detail,
                ),
            )
        else:
            _print_claim_detail(detail)
    except (ClaimLedgerError, LookupError, ValueError, ValidationError) as exc:
        _claim_command_error(
            exc, "claims create", json_output, not_found_code="collection_not_found"
        )


@claims_app.command("list")
def claims_list(
    collection_id: str = typer.Argument(...),
    status: str | None = typer.Option(None, "--status"),
    query: str | None = typer.Option(None, "--query"),
    has_opposing: bool | None = typer.Option(None, "--has-opposing/--no-has-opposing"),
    include_archived: bool = typer.Option(False, "--include-archived"),
    limit: int = typer.Option(100, "--limit", min=1, max=500),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """List claims in a collection with status/evidence filters."""
    try:
        claims = _with_claim_ledger_service(
            lambda service: service.list_claims(
                collection_id,
                status=status,
                query=query,
                has_opposing=has_opposing,
                include_archived=include_archived,
                limit=limit,
            )
        )
        if json_output:
            _emit_json_success("claims list", build_claim_list_contract(collection_id, claims))
            return
        if not claims:
            summary_console.print("No claims.")
            return
        for claim in claims:
            summary_console.print(
                f"{claim.id} | {claim.status} | {claim.subject} {claim.predicate} "
                f"{claim.object} | support={claim.supporting_count} "
                f"oppose={claim.opposing_count} notes={claim.note_count} | {claim.claim_key[:12]}"
            )
    except (ClaimLedgerError, LookupError, ValueError, ValidationError) as exc:
        _claim_command_error(exc, "claims list", json_output, not_found_code="collection_not_found")


@claims_app.command("show")
def claims_show(
    claim_id: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Show a claim with evidence, links, notes, and status history."""
    try:
        detail = _with_claim_ledger_service(lambda service: service.get_claim(claim_id))
        if json_output:
            _emit_json_success("claims show", build_claim_detail_contract(detail))
        else:
            _print_claim_detail(detail)
    except (ClaimLedgerError, LookupError, ValueError, ValidationError) as exc:
        _claim_command_error(exc, "claims show", json_output)


@claims_app.command("status")
def claims_status(
    claim_id: str = typer.Argument(...),
    to_status: str = typer.Option(..., "--to", help="Target claim status."),
    reason: str = typer.Option(..., "--reason", help="Required review reason."),
    reviewer: str = typer.Option("local", "--reviewer"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Review and transition a claim status with append-only history."""
    try:
        detail = _with_claim_ledger_service(
            lambda service: service.transition_status(
                claim_id,
                to_status,
                reason=reason,
                reviewer=reviewer,
            )
        )
        if json_output:
            _emit_json_success(
                "claims status",
                ClaimMutationViewV1(
                    command="claims status",
                    action="status",
                    resource_id=claim_id,
                    detail=detail,
                ),
            )
        else:
            _print_claim_detail(detail)
    except (ClaimLedgerError, LookupError, ValueError, ValidationError) as exc:
        _claim_command_error(exc, "claims status", json_output)


@claims_app.command("history")
def claims_history(
    claim_id: str = typer.Argument(...),
    verify: bool = typer.Option(True, "--verify/--no-verify"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Show and verify a claim's append-only status event history."""
    try:
        detail = _with_claim_ledger_service(lambda service: service.get_claim(claim_id))
        verification = _with_claim_ledger_service(lambda service: service.verify_history(claim_id))
        if json_output:
            _emit_json_success(
                "claims history",
                ClaimHistoryViewV1(
                    verification=verification,
                    events=detail.status_history,
                ),
            )
            return
        for event in detail.status_history:
            summary_console.print(
                f"#{event.sequence} {event.from_status or '-'} -> {event.to_status} "
                f"by {event.reviewer} at {event.created_at}: {event.reason} "
                f"hash={event.event_hash}"
            )
        if verify:
            summary_console.print(
                f"History verified: {verification.verified} ({verification.event_count} events)"
            )
    except (ClaimLedgerError, LookupError, ValueError, ValidationError) as exc:
        _claim_command_error(exc, "claims history", json_output)


@claims_app.command("note")
def claims_note(
    claim_id: str = typer.Argument(...),
    body: str = typer.Option(..., "--body"),
    title: str | None = typer.Option(None, "--title"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Attach a reviewer note to a claim."""
    try:
        detail = _with_claim_ledger_service(
            lambda service: service.add_note(claim_id, body=body, title=title)
        )
        if json_output:
            _emit_json_success(
                "claims note",
                ClaimMutationViewV1(
                    command="claims note",
                    action="note",
                    resource_id=claim_id,
                    detail=detail,
                ),
            )
        else:
            _print_claim_detail(detail)
    except (ClaimLedgerError, LookupError, ValueError, ValidationError) as exc:
        _claim_command_error(exc, "claims note", json_output)


@claims_app.command("link-evidence")
def claims_link_evidence(
    claim_id: str = typer.Argument(...),
    document_claim_id: int = typer.Option(..., "--document-claim-id", min=1),
    stance: str = typer.Option("supporting", "--stance"),
    claim_evidence_id: int | None = typer.Option(None, "--claim-evidence-id", min=1),
    rationale: str | None = typer.Option(None, "--rationale"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Link extracted document claim evidence to a ledger claim."""
    try:
        detail = _with_claim_ledger_service(
            lambda service: service.link_evidence(
                claim_id,
                document_claim_id,
                stance=stance,
                claim_evidence_id=claim_evidence_id,
                rationale=rationale,
            )
        )
        if json_output:
            _emit_json_success(
                "claims link-evidence",
                ClaimMutationViewV1(
                    command="claims link-evidence",
                    action="link_evidence",
                    resource_id=claim_id,
                    detail=detail,
                ),
            )
        else:
            _print_claim_detail(detail)
    except (ClaimLedgerError, LookupError, ValueError, ValidationError) as exc:
        _claim_command_error(exc, "claims link-evidence", json_output)


@claims_app.command("link-paper")
def claims_link_paper(
    claim_id: str = typer.Argument(...),
    saved_paper_id: str | None = typer.Option(None, "--saved-paper-id"),
    paper_id: int | None = typer.Option(None, "--paper-id", min=1),
    role: str = typer.Option("reference", "--role"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Link a saved paper or paper to a ledger claim."""
    try:
        if (saved_paper_id is None) == (paper_id is None):
            raise CliInputError(
                "invalid_argument", "provide exactly one of --saved-paper-id or --paper-id"
            )

        def action(service: ClaimLedgerService) -> Any:
            if saved_paper_id is not None:
                return service.link_saved_paper(claim_id, saved_paper_id, role=role)
            if paper_id is None:
                raise CliInputError("invalid_argument", "missing --paper-id")
            return service.link_paper(claim_id, paper_id, role=role)

        detail = _with_claim_ledger_service(action)
        if json_output:
            _emit_json_success(
                "claims link-paper",
                ClaimMutationViewV1(
                    command="claims link-paper",
                    action="link_paper",
                    resource_id=claim_id,
                    detail=detail,
                ),
            )
        else:
            _print_claim_detail(detail)
    except (ClaimLedgerError, LookupError, ValueError, ValidationError) as exc:
        _claim_command_error(exc, "claims link-paper", json_output)


@claims_app.command("link-run")
def claims_link_run(
    claim_id: str = typer.Argument(...),
    run_id: str = typer.Option(..., "--run-id"),
    local: bool = typer.Option(False, "--local"),
    role: str = typer.Option("reference", "--role"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Link a pipeline or local run to a ledger claim."""
    try:
        detail = _with_claim_ledger_service(
            lambda service: (
                service.link_local_run(claim_id, run_id, role=role)
                if local
                else service.link_run(claim_id, run_id, role=role)
            )
        )
        if json_output:
            _emit_json_success(
                "claims link-run",
                ClaimMutationViewV1(
                    command="claims link-run",
                    action="link_run",
                    resource_id=claim_id,
                    detail=detail,
                ),
            )
        else:
            _print_claim_detail(detail)
    except (ClaimLedgerError, LookupError, ValueError, ValidationError) as exc:
        _claim_command_error(exc, "claims link-run", json_output)


@claims_app.command("link-hypothesis")
def claims_link_hypothesis(
    claim_id: str = typer.Argument(...),
    hypothesis_id: str = typer.Option(..., "--hypothesis-id"),
    role: str = typer.Option("reference", "--role"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Link a stored hypothesis to a ledger claim."""
    try:
        detail = _with_claim_ledger_service(
            lambda service: service.link_hypothesis(claim_id, hypothesis_id, role=role)
        )
        if json_output:
            _emit_json_success(
                "claims link-hypothesis",
                ClaimMutationViewV1(
                    command="claims link-hypothesis",
                    action="link_hypothesis",
                    resource_id=claim_id,
                    detail=detail,
                ),
            )
        else:
            _print_claim_detail(detail)
    except (ClaimLedgerError, LookupError, ValueError, ValidationError) as exc:
        _claim_command_error(exc, "claims link-hypothesis", json_output)


@claims_app.command("link-pattern")
def claims_link_pattern(
    claim_id: str = typer.Argument(...),
    local_run_id: str = typer.Option(..., "--local-run-id"),
    pattern_id: str = typer.Option(..., "--pattern-id"),
    role: str = typer.Option("reference", "--role"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Link a detected local-run pattern to a ledger claim."""
    try:
        detail = _with_claim_ledger_service(
            lambda service: service.link_pattern(claim_id, local_run_id, pattern_id, role=role)
        )
        if json_output:
            _emit_json_success(
                "claims link-pattern",
                ClaimMutationViewV1(
                    command="claims link-pattern",
                    action="link_pattern",
                    resource_id=claim_id,
                    detail=detail,
                ),
            )
        else:
            _print_claim_detail(detail)
    except (ClaimLedgerError, LookupError, ValueError, ValidationError) as exc:
        _claim_command_error(exc, "claims link-pattern", json_output)


@claims_app.command("sync")
def claims_sync(
    collection_id: str = typer.Argument(...),
    run_id: str | None = typer.Option(None, "--run-id"),
    local_run_id: str | None = typer.Option(None, "--local-run-id"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Sync extracted document claims/run links into a collection ledger."""
    try:
        summary = _with_claim_ledger_service(
            lambda service: service.sync_collection_claims(
                collection_id, run_id=run_id, local_run_id=local_run_id
            )
        )
        if json_output:
            _emit_json_success("claims sync", ClaimSyncViewV1(summary=summary))
            return
        summary_console.print(
            f"Synced {collection_id}: processed={summary.processed_document_claims} "
            f"created={summary.created_claims} existing={summary.existing_claims} "
            f"evidence_links={summary.evidence_links_added} "
            f"run_links={summary.run_links_added} pattern_links={summary.pattern_links_added}"
        )
    except (ClaimLedgerError, LookupError, ValueError, ValidationError) as exc:
        _claim_command_error(exc, "claims sync", json_output, not_found_code="collection_not_found")


@claims_app.command("reconcile")
def claims_reconcile(
    collection_id: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Detect evidence changes and mark affected claims stale with audited events."""
    try:
        summary = _with_claim_ledger_service(
            lambda service: service.reconcile_collection(collection_id)
        )
        if json_output:
            _emit_json_success("claims reconcile", ClaimReconcileViewV1(summary=summary))
            return
        summary_console.print(
            f"Reconciled {collection_id}: checked={summary.checked_claims} "
            f"stale_marked={summary.stale_marked}"
        )
        for claim_id in summary.stale_claim_ids:
            summary_console.print(f"  stale: {claim_id}")
    except (ClaimLedgerError, LookupError, ValueError, ValidationError) as exc:
        _claim_command_error(
            exc, "claims reconcile", json_output, not_found_code="collection_not_found"
        )


def _with_alert_service(action: Any) -> Any:
    settings = get_settings()
    configure_logging(settings.log_level)
    service = create_alert_service(settings)
    try:
        return action(service)
    finally:
        service.close()


def _alert_command_error(
    exc: Exception,
    command: str,
    json_output: bool,
) -> None:
    human_code = getattr(exc, "code", None)
    human = f"Error [{human_code}]: {exc}" if isinstance(human_code, str) else f"Error: {exc}"
    _exit_domain_error(
        exc,
        command=command,
        json_output=json_output,
        not_found_code="not_found",
        fallback_code="invalid_argument",
        human_message=human,
    )


def _print_alert_baseline(baseline: Any) -> None:
    summary_console.print(
        f"{baseline.id} | {baseline.scope_kind} | key={baseline.scope_key} | "
        f"source={baseline.source_kind} | snapshot={baseline.snapshot_hash}"
    )
    counts = " ".join(f"{key}={value}" for key, value in sorted(baseline.counts.items()))
    summary_console.print(f"Counts: {counts}")
    if baseline.query:
        summary_console.print(f"Query: {baseline.query}")
    if baseline.label:
        summary_console.print(f"Label: {baseline.label}")
    if baseline.source_run_id:
        summary_console.print(f"Source run: {baseline.source_run_id}")
    if baseline.source_local_run_id:
        summary_console.print(f"Source local run: {baseline.source_local_run_id}")


def _print_alert_record(alert: Any) -> None:
    summary_console.print(f"{alert.id} | {alert.alert_kind} | {alert.status} | {alert.title}")
    summary_console.print(f"  {alert.summary}")
    summary_console.print(f"  alert_key={alert.alert_key}")
    if alert.claim_key:
        summary_console.print(f"  claim_key={alert.claim_key}")
    if alert.pattern_id:
        summary_console.print(f"  pattern_id={alert.pattern_id}")
    if alert.document_id is not None:
        summary_console.print(f"  document={alert.document_id} paper={alert.paper_id}")
    for item in alert.evidence:
        quote = item.get("quote")
        if quote:
            summary_console.print(
                f"  evidence document={item.get('document_id')} chunk={item.get('chunk_index')} "
                f"hash={item.get('quote_hash')}: {quote[:160]}"
            )
        else:
            summary_console.print(
                f"  evidence document={item.get('document_id')} "
                f"change={item.get('change_type')} hash={item.get('content_hash')}"
            )
    provenance = alert.provenance
    summary_console.print(
        f"  provenance baseline={provenance.get('baseline_snapshot_hash')} "
        f"new={provenance.get('new_snapshot_hash')}"
    )
    if alert.reviewer or alert.review_note:
        summary_console.print(f"  review by {alert.reviewer or '-'}: {alert.review_note or '-'}")


def _print_alert_comparison(result: Any) -> None:
    summary_console.print(
        f"Baseline {result.baseline_id} -> snapshot {result.new_snapshot_hash} "
        f"(comparison {result.comparison_id}, created={result.created})"
    )
    if not result.alerts:
        summary_console.print("No new alerts.")
    for alert in result.alerts:
        _print_alert_record(alert)
    for warning in result.warnings:
        summary_console.print(f"Warning: {warning}")
    if result.refreshed_baseline_id:
        summary_console.print(f"Refreshed baseline: {result.refreshed_baseline_id}")


def _capture_alert_baseline(
    *,
    command: str,
    collection_id: str | None,
    query: str | None,
    run_id: str | None,
    local_run_id: str | None,
    label: str | None,
    json_output: bool,
) -> None:
    try:
        baseline = _with_alert_service(
            lambda service: service.capture_baseline(
                collection_id,
                query=query,
                run_id=run_id,
                local_run_id=local_run_id,
                label=label,
            )
        )
        if json_output:
            _emit_json_success(command, build_alert_baseline_contract(baseline))
        else:
            _print_alert_baseline(baseline)
    except (AlertError, LookupError, ValueError, ValidationError) as exc:
        _alert_command_error(exc, command, json_output)


@alerts_baseline_app.command("create")
def alerts_baseline_create(
    collection_id: str | None = typer.Argument(None),
    query: str | None = typer.Option(None, "--query"),
    run_id: str | None = typer.Option(None, "--run-id"),
    local_run_id: str | None = typer.Option(None, "--local-run-id"),
    label: str | None = typer.Option(None, "--label"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Capture a deterministic collection or query baseline snapshot."""
    _capture_alert_baseline(
        command="alerts baseline create",
        collection_id=collection_id,
        query=query,
        run_id=run_id,
        local_run_id=local_run_id,
        label=label,
        json_output=json_output,
    )


@alerts_baseline_app.command("create-query")
def alerts_baseline_create_query(
    query: str | None = typer.Option(None, "--query"),
    run_id: str | None = typer.Option(None, "--run-id"),
    local_run_id: str | None = typer.Option(None, "--local-run-id"),
    collection_id: str | None = typer.Option(None, "--collection-id"),
    label: str | None = typer.Option(None, "--label"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Capture a deterministic query/run baseline snapshot."""
    _capture_alert_baseline(
        command="alerts baseline create-query",
        collection_id=collection_id,
        query=query,
        run_id=run_id,
        local_run_id=local_run_id,
        label=label,
        json_output=json_output,
    )


@alerts_baseline_app.command("list")
def alerts_baseline_list(
    collection_id: str | None = typer.Option(None, "--collection-id"),
    query: str | None = typer.Option(None, "--query"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """List stored alert baselines."""
    try:
        baselines = _with_alert_service(
            lambda service: service.list_baselines(collection_id, query=query)
        )
        if json_output:
            _emit_json_success(
                "alerts baseline list", build_alert_baseline_list_contract(baselines)
            )
            return
        if not baselines:
            summary_console.print("No alert baselines.")
            return
        for baseline in baselines:
            _print_alert_baseline(baseline)
    except (AlertError, LookupError, ValueError, ValidationError) as exc:
        _alert_command_error(exc, "alerts baseline list", json_output)


@alerts_app.command("compare")
def alerts_compare(
    baseline_id: str = typer.Argument(...),
    run_id: str | None = typer.Option(None, "--run-id"),
    local_run_id: str | None = typer.Option(None, "--local-run-id"),
    refresh: bool = typer.Option(False, "--refresh", help="Store the new snapshot as a baseline."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Compare a baseline with current state and classify deterministic alerts."""
    try:
        result = _with_alert_service(
            lambda service: service.compare_baseline(
                baseline_id,
                run_id=run_id,
                local_run_id=local_run_id,
                refresh=refresh,
            )
        )
        if json_output:
            _emit_json_success("alerts compare", build_alert_comparison_contract(result))
        else:
            _print_alert_comparison(result)
    except (AlertError, LookupError, ValueError, ValidationError) as exc:
        _alert_command_error(exc, "alerts compare", json_output)


@alerts_app.command("list")
def alerts_list(
    collection_id: str | None = typer.Argument(None),
    status: str | None = typer.Option(None, "--status"),
    kind: str | None = typer.Option(None, "--kind"),
    baseline_id: str | None = typer.Option(None, "--baseline-id"),
    query: str | None = typer.Option(None, "--query"),
    limit: int = typer.Option(100, "--limit", min=1, max=500),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """List persisted alerts with status/kind/baseline/query filters."""
    try:
        alerts = _with_alert_service(
            lambda service: service.list_alerts(
                collection_id,
                status=status or None,
                kind=kind or None,
                baseline_id=baseline_id,
                query=query,
                limit=limit,
            )
        )
        if json_output:
            _emit_json_success(
                "alerts list", build_alert_list_contract(alerts, collection_id=collection_id)
            )
            return
        if not alerts:
            summary_console.print("No alerts.")
            return
        for alert in alerts:
            summary_console.print(
                f"{alert.id} | {alert.alert_kind} | {alert.status} | {alert.title} | "
                f"key={alert.alert_key[:12]}"
            )
    except (AlertError, LookupError, ValueError, ValidationError) as exc:
        _alert_command_error(exc, "alerts list", json_output)


@alerts_app.command("show")
def alerts_show(
    alert_id: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Show one alert with evidence and provenance."""
    try:
        alert = _with_alert_service(lambda service: service.get_alert(alert_id))
        if json_output:
            _emit_json_success("alerts show", build_alert_record_contract(alert))
        else:
            _print_alert_record(alert)
    except (AlertError, LookupError, ValueError, ValidationError) as exc:
        _alert_command_error(exc, "alerts show", json_output)


@alerts_app.command("ack")
def alerts_ack(
    alert_id: str = typer.Argument(...),
    note: str | None = typer.Option(None, "--note"),
    reviewer: str = typer.Option("local", "--reviewer"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Acknowledge an open alert."""
    try:
        alert = _with_alert_service(
            lambda service: service.acknowledge_alert(alert_id, reviewer=reviewer, note=note)
        )
        if json_output:
            _emit_json_success(
                "alerts ack",
                build_alert_mutation_contract(
                    command="alerts ack", action="acknowledge", alert=alert
                ),
            )
        else:
            _print_alert_record(alert)
    except (AlertError, LookupError, ValueError, ValidationError) as exc:
        _alert_command_error(exc, "alerts ack", json_output)


@alerts_app.command("dismiss")
def alerts_dismiss(
    alert_id: str = typer.Argument(...),
    reason: str = typer.Option(..., "--reason", help="Required dismissal reason."),
    reviewer: str = typer.Option("local", "--reviewer"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Dismiss an alert with a reviewer reason."""
    try:
        alert = _with_alert_service(
            lambda service: service.dismiss_alert(alert_id, reason, reviewer=reviewer)
        )
        if json_output:
            _emit_json_success(
                "alerts dismiss",
                build_alert_mutation_contract(
                    command="alerts dismiss", action="dismiss", alert=alert
                ),
            )
        else:
            _print_alert_record(alert)
    except (AlertError, LookupError, ValueError, ValidationError) as exc:
        _alert_command_error(exc, "alerts dismiss", json_output)


@audit_app.command("diff")
def audit_diff(
    baseline_id: str = typer.Option(..., "--baseline-id", help="Alert baseline to compare."),
    run_id: str | None = typer.Option(None, "--run-id"),
    local_run_id: str | None = typer.Option(None, "--local-run-id"),
    refresh: bool = typer.Option(False, "--refresh"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Compare a baseline and emit new-evidence alerts (synapse audit diff)."""
    try:
        result = _with_alert_service(
            lambda service: service.compare_baseline(
                baseline_id,
                run_id=run_id,
                local_run_id=local_run_id,
                refresh=refresh,
            )
        )
        if json_output:
            _emit_json_success("audit diff", build_alert_comparison_contract(result))
        else:
            _print_alert_comparison(result)
    except (AlertError, LookupError, ValueError, ValidationError) as exc:
        _alert_command_error(exc, "audit diff", json_output)


def _with_library_connector_service(action: Any) -> Any:
    settings = get_settings()
    configure_logging(settings.log_level)
    service = create_library_connector_service(settings)
    try:
        return action(service)
    finally:
        service.close()


def _print_library_import(result: Any) -> None:
    job = result.job
    summary_console.print(
        f"Import {job.id} ({job.source_format}) {job.source_name}: {job.status} | "
        f"total={job.total_count} created={job.created_count} updated={job.updated_count} "
        f"deduplicated={job.deduplicated_count} conflicts={job.conflict_count} "
        f"skipped={job.skipped_count} failed={job.failed_count} warnings={job.warning_count}"
    )
    for entry in result.entries:
        target = f" paper={entry.paper_id}" if entry.paper_id is not None else ""
        reason = f" reason={entry.reason}" if entry.reason else ""
        summary_console.print(
            f"  [{entry.source_index}] {entry.status} {entry.source_key or '-'}{target}{reason}"
        )
    for warning in job.warnings:
        summary_console.print(f"  warning: {warning}")


def _library_connector_error(exc: Exception, command: str, json_output: bool) -> None:
    human_code = getattr(exc, "code", None)
    human = f"Error [{human_code}]: {exc}" if isinstance(human_code, str) else f"Error: {exc}"
    _exit_domain_error(
        exc,
        command=command,
        json_output=json_output,
        not_found_code="not_found",
        fallback_code="library_import_failed",
        human_message=human,
    )


@library_connectors_app.command("import")
def library_connector_import(
    path: Path = typer.Argument(..., help="Library file or document folder path."),  # noqa: B008
    format: str = typer.Option(
        "auto", "--format", help="auto, bibtex, ris, zotero, or pdf-folder."
    ),
    collection_id: str | None = typer.Option(None, "--collection-id"),
    collection_name: str | None = typer.Option(None, "--collection-name"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    on_conflict: str = typer.Option(
        "skip", "--on-conflict", help="skip, link-existing, or update."
    ),
    sidecar: Path | None = typer.Option(  # noqa: B008
        None, "--sidecar", help="Optional sidecar metadata JSON path for BibTeX/RIS."
    ),
    recursive: bool = typer.Option(True, "--recursive/--no-recursive"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Import a BibTeX/RIS/Zotero file or a PDF/document folder."""
    try:
        normalized_format = format.strip().casefold().replace("-", "_")
        if normalized_format == "pdf_folder":
            result = _with_library_connector_service(
                lambda service: service.import_pdf_folder(
                    path,
                    collection_id=collection_id,
                    collection_name=collection_name,
                    recursive=recursive,
                    dry_run=dry_run,
                )
            )
        else:
            result = _with_library_connector_service(
                lambda service: service.import_file(
                    path,
                    format=format,
                    collection_id=collection_id,
                    collection_name=collection_name,
                    dry_run=dry_run,
                    on_conflict=on_conflict,
                    sidecar_path=sidecar,
                )
            )
        if json_output:
            _emit_json_success("library import", build_library_import_contract(result))
        else:
            _print_library_import(result)
    except (LibraryConnectorError, LookupError, ValueError, OSError, ValidationError) as exc:
        _library_connector_error(exc, "library import", json_output)


@library_connectors_app.command("export")
def library_connector_export(
    collection_id: str = typer.Argument(...),
    format: str = typer.Option("bibtex", "--format", help="bibtex, ris, or zotero."),
    output: Path = typer.Option(  # noqa: B008
        ..., "--output", "-o", help="Output export file path."
    ),
    sidecar: bool = typer.Option(True, "--sidecar/--no-sidecar"),
    include_notes: bool = typer.Option(True, "--include-notes/--no-notes"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Export one collection as BibTeX, RIS, or Zotero JSON."""
    try:
        result = _with_library_connector_service(
            lambda service: service.export_collection(
                collection_id,
                format=format,
                output_path=output,
                include_sidecar=sidecar,
                include_notes=include_notes,
            )
        )
        if json_output:
            _emit_json_success("library export", build_library_export_contract(result))
        else:
            summary_console.print(
                f"Exported {result.entry_count} entries as {result.format} to {result.output_path}"
            )
            if result.sidecar_path:
                summary_console.print(f"Sidecar: {result.sidecar_path}")
            for warning in result.warnings:
                summary_console.print(f"Warning: {warning}")
    except (LibraryConnectorError, LookupError, ValueError, OSError, ValidationError) as exc:
        _library_connector_error(exc, "library export", json_output)


@library_connectors_app.command("imports")
def library_connector_imports(
    limit: int = typer.Option(100, "--limit", min=1, max=500),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """List library import jobs."""
    try:
        jobs = _with_library_connector_service(
            lambda service: service.list_import_jobs(limit=limit)
        )
        if json_output:
            _emit_json_success("library imports", build_library_import_list_contract(jobs))
            return
        if not jobs:
            summary_console.print("No library import jobs.")
            return
        for job in jobs:
            summary_console.print(
                f"{job.id} | {job.source_format} | {job.status} | {job.source_name} | "
                f"created={job.created_count} dedup={job.deduplicated_count} "
                f"conflicts={job.conflict_count} warnings={job.warning_count}"
            )
    except (LibraryConnectorError, LookupError, ValueError, OSError, ValidationError) as exc:
        _library_connector_error(exc, "library imports", json_output)


@library_connectors_app.command("show-import")
def library_connector_show_import(
    job_id: str = typer.Argument(...),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Show one library import job with entries and warnings."""
    try:
        result = _with_library_connector_service(lambda service: service.get_import_job(job_id))
        if json_output:
            _emit_json_success("library show-import", build_library_import_job_contract(result))
        else:
            _print_library_import(result)
    except (LibraryConnectorError, LookupError, ValueError, OSError, ValidationError) as exc:
        _library_connector_error(exc, "library show-import", json_output)


def _with_study_metadata_service(action: Any) -> Any:
    settings = get_settings()
    configure_logging(settings.log_level)
    service = create_study_metadata_service(settings)
    try:
        return action(service)
    finally:
        service.close()


def _print_study_metadata(view: Any) -> None:
    summary_console.print(
        f"Study metadata paper={view.paper_id} | status={view.status} | "
        f"source={view.source_kind} | profile={view.domain_profile}:{view.domain_profile_version} | "
        f"grounded={view.grounded_field_count} conflicts={view.conflict_count} "
        f"unknown={view.unknown_count} rejected={view.rejected_count}"
    )
    for field in view.fields:
        if field.state == "reported":
            value = field.value_text or json.dumps(field.value_json, sort_keys=True)
            summary_console.print(
                f"  {field.field_name}: {field.state} = {value} "
                f"(confidence={field.confidence:.2f}, source={field.source_kind})"
            )
            for evidence in field.evidence:
                summary_console.print(
                    f"    evidence doc={evidence.document_id} chunk={evidence.chunk_index} "
                    f"hash={evidence.quote_hash[:12]}: {evidence.quote[:160]}"
                )
        elif field.state == "conflict":
            candidates = ", ".join(
                str(item.get("value_text")) for item in field.conflict_candidates
            )
            summary_console.print(f"  {field.field_name}: conflict candidates=[{candidates}]")
        else:
            summary_console.print(f"  {field.field_name}: {field.state}")
    for warning in view.warnings:
        summary_console.print(f"  warning: {warning}")


def _study_metadata_error(exc: Exception, command: str, json_output: bool) -> None:
    human_code = getattr(exc, "code", None)
    human = f"Error [{human_code}]: {exc}" if isinstance(human_code, str) else f"Error: {exc}"
    _exit_domain_error(
        exc,
        command=command,
        json_output=json_output,
        not_found_code="study_metadata_not_found",
        fallback_code="study_metadata_extraction_failed",
        human_message=human,
    )


@study_metadata_app.command("show")
def study_metadata_show(
    paper_id: int = typer.Argument(..., min=1),
    domain_profile: str | None = typer.Option(None, "--domain-profile"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Show study metadata for one paper/document (explicit unknown if absent)."""
    try:
        view = _with_study_metadata_service(
            lambda service: service.get_paper_metadata(paper_id, domain_profile=domain_profile)
        )
        if json_output:
            _emit_json_success("study-metadata show", build_study_metadata_contract(view))
        else:
            _print_study_metadata(view)
    except (StudyMetadataError, LookupError, ValueError, ValidationError) as exc:
        _study_metadata_error(exc, "study-metadata show", json_output)


@study_metadata_app.command("list")
def study_metadata_list(
    state: str | None = typer.Option(None, "--state"),
    field: str | None = typer.Option(None, "--field"),
    limit: int = typer.Option(100, "--limit", min=1, max=500),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """List stored study metadata records with state/field filters."""
    try:
        views = _with_study_metadata_service(
            lambda service: service.list_metadata(state=state, field_name=field, limit=limit)
        )
        if json_output:
            _emit_json_success("study-metadata list", build_study_metadata_list_contract(views))
            return
        if not views:
            summary_console.print("No study metadata records.")
            return
        for view in views:
            summary_console.print(
                f"paper={view.paper_id} | {view.status} | {view.source_kind} | "
                f"grounded={view.grounded_field_count} conflicts={view.conflict_count} "
                f"unknown={view.unknown_count}"
            )
    except (StudyMetadataError, LookupError, ValueError, ValidationError) as exc:
        _study_metadata_error(exc, "study-metadata list", json_output)


@study_metadata_app.command("extract")
def study_metadata_extract(
    paper_id: int = typer.Argument(..., min=1),
    domain_profile: str = typer.Option("biomedical", "--domain-profile"),
    force: bool = typer.Option(False, "--force"),
    use_llm: bool = typer.Option(False, "--use-llm", help="Opt in to budgeted LLM extraction."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Extract/cached study metadata using deterministic fallback or explicit LLM."""
    try:
        view = _with_study_metadata_service(
            lambda service: service.extract_paper_metadata(
                paper_id,
                domain_profile=domain_profile,
                fallback_only=not use_llm,
                force=force,
            )
        )
        if json_output:
            _emit_json_success(
                "study-metadata extract",
                build_study_metadata_extraction_contract(view),
            )
        else:
            _print_study_metadata(view)
    except (StudyMetadataError, LookupError, ValueError, ValidationError) as exc:
        _study_metadata_error(exc, "study-metadata extract", json_output)


@corpus_app.command("extract-metadata")
def corpus_extract_metadata(
    document_id: int = typer.Argument(..., min=1),
    domain_profile: str = typer.Option("engineering", "--domain-profile"),
    force: bool = typer.Option(False, "--force"),
    use_llm: bool = typer.Option(False, "--use-llm", help="Opt in to budgeted LLM extraction."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Extract span-grounded study metadata for one uploaded document."""
    try:
        settings = get_settings()
        configure_logging(settings.log_level)
        service = create_local_corpus_service(settings)
        try:
            view = service.extract_document_study_metadata(
                document_id,
                domain_profile=domain_profile,
                force=force,
                fallback_only=not use_llm,
            )
        finally:
            service.close()
        if json_output:
            _emit_json_success(
                "corpus extract-metadata",
                build_study_metadata_extraction_contract(view),
            )
        else:
            _print_study_metadata(view)
    except (StudyMetadataError, LookupError, ValueError, ValidationError) as exc:
        _study_metadata_error(exc, "corpus extract-metadata", json_output)


def _with_calibration_service(action: Any) -> Any:
    settings = get_settings()
    configure_logging(settings.log_level)
    service = create_calibration_service(settings)
    try:
        return action(service)
    finally:
        service.close()


def _calibration_error(exc: Exception, command: str, json_output: bool) -> None:
    human_code = getattr(exc, "code", None)
    human = f"Error [{human_code}]: {exc}" if isinstance(human_code, str) else f"Error: {exc}"
    _exit_domain_error(
        exc,
        command=command,
        json_output=json_output,
        not_found_code="calibration_not_found",
        fallback_code="calibration_failed",
        human_message=human,
    )


def _print_quality_assessment(assessment: Any) -> None:
    summary_console.print(
        f"Evidence quality paper={assessment.paper_id} | score={assessment.score:.1f} | "
        f"reliability={assessment.reliability_level} | "
        f"profile={assessment.profile_name}:{assessment.profile_version}"
    )
    for component in assessment.components:
        summary_console.print(
            f"  {component.name}: value={component.value:.3f} weight={component.weight:.3f} "
            f"contribution={component.contribution:.1f} — {component.explanation}"
        )
    if assessment.missing_inputs:
        summary_console.print("  missing inputs: " + ", ".join(assessment.missing_inputs))
    for warning in assessment.warnings:
        summary_console.print(f"  warning: {warning}")


def _print_conflict_assessment(assessment: Any) -> None:
    summary_console.print(
        f"Conflict {assessment.target_kind} {assessment.target_id} | "
        f"severity={assessment.severity} score={assessment.severity_score:.1f} | "
        f"support={assessment.support_score * 100:.1f} oppose={assessment.oppose_score * 100:.1f}"
    )
    summary_console.print(
        f"  subject={assessment.subject_key} support_count="
        f"{assessment.disagreement_summary.get('supporting_count')} "
        f"oppose_count={assessment.disagreement_summary.get('opposing_count')}"
    )
    if assessment.missing_inputs:
        summary_console.print("  unresolved inputs: " + ", ".join(assessment.missing_inputs))


def _print_falsification_summary(summary: Any) -> None:
    summary_console.print(
        f"Falsification summary {summary.subject_kind} {summary.subject_id}: {summary.conclusion}"
    )
    for signal in summary.signals:
        summary_console.print(
            f"  [{signal.code}] {signal.statement} | impact: {signal.estimated_impact}"
        )
    for warning in summary.warnings:
        summary_console.print(f"  warning: {warning}")


@calibration_app.command("quality")
def calibration_quality(
    paper_id: int = typer.Argument(..., min=1),
    domain_profile: str | None = typer.Option(None, "--domain-profile"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Compute/show deterministic evidence quality for one paper."""
    try:
        assessment = _with_calibration_service(
            lambda service: service.get_paper_quality(paper_id, domain_profile=domain_profile)
        )
        if json_output:
            _emit_json_success("calibration quality", build_evidence_quality_contract(assessment))
        else:
            _print_quality_assessment(assessment)
    except (CalibrationError, LookupError, ValueError, ValidationError) as exc:
        _calibration_error(exc, "calibration quality", json_output)


@calibration_app.command("conflicts")
def calibration_conflicts(
    run_id: str = typer.Argument(...),
    local: bool = typer.Option(False, "--local"),
    domain_profile: str | None = typer.Option(None, "--domain-profile"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Assess conflict severity for contradictions in a run."""
    try:
        assessments = _with_calibration_service(
            lambda service: service.assess_conflicts(
                run_id, local=local, domain_profile=domain_profile
            )
        )
        if json_output:
            _emit_json_success(
                "calibration conflicts",
                build_conflict_severity_list_contract(assessments),
            )
            return
        if not assessments:
            summary_console.print("No contradictions found for calibration.")
            return
        for assessment in assessments:
            _print_conflict_assessment(assessment)
    except (CalibrationError, LookupError, ValueError, ValidationError) as exc:
        _calibration_error(exc, "calibration conflicts", json_output)


@calibration_app.command("falsification")
def calibration_falsification(
    subject_id: str = typer.Argument(..., help="Hypothesis/run/local-run id."),
    local: bool = typer.Option(False, "--local"),
    domain_profile: str | None = typer.Option(None, "--domain-profile"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Build deterministic 'what would change this conclusion' falsification signals."""
    try:
        summary = _with_calibration_service(
            lambda service: service.falsification_for_run(
                subject_id, local=local, domain_profile=domain_profile
            )
        )
        if json_output:
            _emit_json_success(
                "calibration falsification",
                build_falsification_summary_contract(summary),
            )
        else:
            _print_falsification_summary(summary)
    except (CalibrationError, LookupError, ValueError, ValidationError) as exc:
        _calibration_error(exc, "calibration falsification", json_output)


@calibration_app.command("show")
def calibration_show(
    paper_id: int = typer.Argument(..., min=1),
    domain_profile: str | None = typer.Option(None, "--domain-profile"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Show combined evidence quality and falsification calibration for one paper."""
    try:

        def action(service: CalibrationService) -> Any:
            quality = service.get_paper_quality(paper_id, domain_profile=domain_profile)
            falsification = service.falsification_for_paper(paper_id, domain_profile=domain_profile)
            return quality, falsification

        quality, falsification = _with_calibration_service(action)
        if json_output:
            _emit_json_success(
                "calibration show",
                build_evidence_calibration_contract(quality, falsification),
            )
        else:
            _print_quality_assessment(quality)
            _print_falsification_summary(falsification)
    except (CalibrationError, LookupError, ValueError, ValidationError) as exc:
        _calibration_error(exc, "calibration show", json_output)


def _with_ontology_service(action: Any) -> Any:
    settings = get_settings()
    configure_logging(settings.log_level)
    service = create_ontology_service(settings)
    try:
        return action(service)
    finally:
        service.close()


def _ontology_error(exc: Exception, command: str, json_output: bool) -> None:
    human_code = getattr(exc, "code", None)
    human = f"Error [{human_code}]: {exc}" if isinstance(human_code, str) else f"Error: {exc}"
    _exit_domain_error(
        exc,
        command=command,
        json_output=json_output,
        not_found_code="ontology_term_not_found",
        fallback_code="ontology_mapping_failed",
        human_message=human,
    )


def _print_ontology_resolution(resolution: Any) -> None:
    summary_console.print(
        f"{resolution.surface_form} -> {resolution.canonical_id or '-'} "
        f"({resolution.ontology or '-'}) | status={resolution.status} "
        f"confidence={resolution.confidence:.3f} ambiguous={resolution.ambiguity}"
    )
    if resolution.preferred_label:
        summary_console.print(f"  preferred_label={resolution.preferred_label}")
    for candidate in resolution.candidates:
        summary_console.print(
            f"  candidate {candidate.canonical_id} [{candidate.status}] "
            f"conf={candidate.confidence:.3f} rule={candidate.matched_rule} "
            f"alias={candidate.matched_alias!r}"
        )
    warnings = resolution.provenance.get("warnings")
    if isinstance(warnings, list):
        for warning in warnings:
            summary_console.print(f"  warning: {warning}")


def _print_ontology_mappings(mappings: Sequence[Any]) -> None:
    if not mappings:
        summary_console.print("No ontology mappings.")
        return
    for item in mappings:
        summary_console.print(
            f"{item.scope_kind}:{item.scope_id or '-'} | {item.target_kind}:{item.target_ref} | "
            f"{item.surface_form!r} -> {item.canonical_id or '-'} "
            f"[{item.status}] conf={item.confidence:.3f}"
        )


@ontology_app.command("map")
def ontology_map(
    surface: str = typer.Argument(...),
    profile: str = typer.Option("biomedical", "--profile"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Resolve one surface form against a profile ontology catalog."""
    try:
        resolution = _with_ontology_service(
            lambda service: service.resolve_surface(surface, profile_name=profile)
        )
        if json_output:
            _emit_json_success("ontology map", build_ontology_resolution_contract(resolution))
        else:
            _print_ontology_resolution(resolution)
    except (OntologyMappingError, LookupError, ValueError, ValidationError) as exc:
        _ontology_error(exc, "ontology map", json_output)


@ontology_app.command("list")
def ontology_list(
    profile: str = typer.Option("biomedical", "--profile"),
    ontology: str | None = typer.Option(None, "--ontology"),
    status: str | None = typer.Option(None, "--status"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """List ontology catalog terms and aliases for a profile."""
    try:
        validation, terms = _with_ontology_service(
            lambda service: (
                service.validate_profile(profile),
                service.list_catalog(profile_name=profile, ontology=ontology, status=status),
            )
        )
        if json_output:
            _emit_json_success(
                "ontology list",
                build_ontology_catalog_contract(
                    profile_name=validation.profile_name,
                    profile_version=validation.profile_version,
                    mapping_profile_hash=validation.mapping_profile_hash,
                    terms=terms,
                ),
            )
            return
        for term in terms:
            summary_console.print(
                f"{term.canonical_id} | {term.ontology} | {term.preferred_label} | "
                f"{term.status} | aliases={len(term.aliases)}"
            )
    except (OntologyMappingError, LookupError, ValueError, ValidationError) as exc:
        _ontology_error(exc, "ontology list", json_output)


@ontology_app.command("validate")
def ontology_validate(
    path: Path = typer.Argument(...),  # noqa: B008
    profile: str = typer.Option("biomedical", "--profile"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Validate a versioned ontology mapping JSON file."""
    try:
        result = _with_ontology_service(
            lambda service: service.validate_mapping_file(path, profile_name=profile)
        )
        if json_output:
            _emit_json_success("ontology validate", build_ontology_validation_contract(result))
            return
        summary_console.print(
            f"Ontology mapping valid={result.valid}: {result.term_count} terms, "
            f"{result.alias_count} aliases, {result.override_count} overrides"
        )
        for error in result.errors:
            summary_console.print(f"  error: {error}")
        for warning in result.warnings:
            summary_console.print(f"  warning: {warning}")
    except (OntologyMappingError, LookupError, ValueError, ValidationError, OSError) as exc:
        _ontology_error(exc, "ontology validate", json_output)


@ontology_app.command("map-paper")
def ontology_map_paper(
    paper_id: int = typer.Argument(..., min=1),
    profile: str = typer.Option("biomedical", "--profile"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Map a paper's concepts, claim fields, entities, and MeSH terms to ontology IDs."""
    try:
        mappings = _with_ontology_service(
            lambda service: service.map_paper(paper_id, domain_profile=profile)
        )
        if json_output:
            _emit_json_success("ontology map-paper", build_ontology_mapping_list_contract(mappings))
        else:
            _print_ontology_mappings(mappings)
    except (OntologyMappingError, LookupError, ValueError, ValidationError) as exc:
        _ontology_error(exc, "ontology map-paper", json_output)


@ontology_app.command("map-run")
def ontology_map_run(
    run_id: str = typer.Argument(...),
    local: bool = typer.Option(False, "--local"),
    profile: str | None = typer.Option(None, "--profile"),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """Map concepts, claims, entities, and patterns in a run scope."""
    try:
        mappings = _with_ontology_service(
            lambda service: service.map_run(run_id, local=local, domain_profile=profile)
        )
        if json_output:
            _emit_json_success("ontology map-run", build_ontology_mapping_list_contract(mappings))
        else:
            _print_ontology_mappings(mappings)
    except (OntologyMappingError, LookupError, ValueError, ValidationError) as exc:
        _ontology_error(exc, "ontology map-run", json_output)


@ontology_app.command("mappings")
def ontology_mappings(
    paper_id: int | None = typer.Option(None, "--paper-id", min=1),
    run_id: str | None = typer.Option(None, "--run-id"),
    scope_kind: str | None = typer.Option(None, "--scope-kind"),
    local: bool = typer.Option(False, "--local"),
    status: str | None = typer.Option(None, "--status"),
    ontology: str | None = typer.Option(None, "--ontology"),
    profile: str | None = typer.Option(None, "--profile"),
    limit: int = typer.Option(500, "--limit", min=1, max=2000),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON on stdout."),
) -> None:
    """List persisted ontology mappings with scope/status/ontology filters."""
    try:
        mappings = _with_ontology_service(
            lambda service: service.list_mappings(
                paper_id=paper_id,
                run_id=run_id,
                scope_kind=scope_kind,
                local=local,
                status=status,
                ontology=ontology,
                profile_name=profile,
                limit=limit,
            )
        )
        if json_output:
            _emit_json_success("ontology mappings", build_ontology_mapping_list_contract(mappings))
        else:
            _print_ontology_mappings(mappings)
    except (OntologyMappingError, LookupError, ValueError, ValidationError) as exc:
        _ontology_error(exc, "ontology mappings", json_output)


def main() -> None:
    """Entry point for the ``synapse`` console script."""
    app()
