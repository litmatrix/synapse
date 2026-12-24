"""Stage 1: retrieve A/C literatures, exclude direct co-mentions, persist manifest."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sqlalchemy import delete
from sqlalchemy.engine import Engine

from synapse.cancellation import CancellationToken, PipelineCancelledError
from synapse.clients.europepmc import EuropePMCClient
from synapse.clients.pubmed import PubMedClient
from synapse.core.citation_chase import (
    CITATION_CHASE_VERSION,
    CitationChaser,
    CitationChaseResult,
    CitationEdge,
    DiscoveryPath,
    SideLabel,
    find_cross_corpus_paths,
)
from synapse.core.disjointness import (
    citation_metrics,
    classify_disjointness,
    direct_ratio,
    overlap_metrics,
)
from synapse.core.documents import document_structure_from_abstract
from synapse.core.queries import (
    QuerySpec,
    RetrievalConstraints,
    build_direct_query,
    build_entity_query,
    corpus_scope_key,
    date_bounds,
)
from synapse.core.seeds import (
    RetrievalMode,
    SeedExpansionConstraints,
    SeedPaper,
)
from synapse.db.base import PaperSource, RunPaperSide, RunStatus, utcnow
from synapse.db.engine import session_scope
from synapse.db.models import RunPaper
from synapse.db.repositories import (
    CitationRepository,
    DocumentRepository,
    PaperRepository,
    RunRepository,
)

SEARCH_PAGE_SIZE = 500
_SECRET_CONFIG_KEYS = frozenset(
    {"api_key", "api-key", "apikey", "secret", "token", "access_token", "password"}
)


def _within_year_bounds(pub_year: int | None, constraints: RetrievalConstraints) -> bool:
    if constraints.after_year is None and constraints.before_year is None:
        return True
    if pub_year is None:
        return False
    if constraints.after_year is not None and pub_year < constraints.after_year:
        return False
    return not (constraints.before_year is not None and pub_year >= constraints.before_year)


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sanitize_config(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _sanitize_config(item)
            for key, item in value.items()
            if str(key).lower() not in _SECRET_CONFIG_KEYS
        }
    if isinstance(value, list | tuple):
        return [_sanitize_config(item) for item in value]
    return value


@dataclass(frozen=True)
class RetrievalResult:
    run_id: str
    manifest: dict[str, Any]
    paper_ids_a: list[int]
    paper_ids_c: list[int]
    excluded_paper_ids: list[int]

    @property
    def corpus_hash(self) -> str:
        return str(self.manifest["corpus"]["corpus_hash"])


class RetrievalStage:
    """Orchestrate Stage 1 retrieval and persist the repeatable run manifest."""

    def __init__(
        self,
        *,
        engine: Engine,
        pubmed: PubMedClient,
        europepmc: EuropePMCClient | None = None,
        pipeline_version: str = "0.1.0",
        cancel_token: CancellationToken | None = None,
    ) -> None:
        self._engine = engine
        self._pubmed = pubmed
        self._europepmc = europepmc
        self._pipeline_version = pipeline_version
        self._cancel_token = cancel_token

    def _check_cancelled(self) -> None:
        if self._cancel_token is not None:
            self._cancel_token.raise_if_cancelled(stage="retrieval")

    def _create_running_run(
        self,
        entity_a: str,
        entity_c: str,
        constraints: RetrievalConstraints,
        config_snapshot: Mapping[str, Any] | None,
    ) -> str:
        sanitized = _sanitize_config(dict(config_snapshot or {}))
        with session_scope(self._engine) as session:
            repo = RunRepository(session)
            run = repo.create_run(
                entity_a,
                entity_c,
                constraints=constraints.model_dump(mode="json"),
                pipeline_version=self._pipeline_version,
                config_snapshot=sanitized,
            )
            repo.update_status(run.id, RunStatus.RUNNING)
            return run.id

    def _mark_failed(self, run_id: str, error: str) -> None:
        with session_scope(self._engine) as session:
            repo = RunRepository(session)
            run = repo.get(run_id)
            if run is not None and run.status is RunStatus.RUNNING:
                repo.update_status(run_id, RunStatus.FAILED, error=error)

    def _search_pmids(
        self,
        query: str,
        *,
        mindate: str | None,
        maxdate: str | None,
        limit: int,
    ) -> tuple[int, list[str], bool]:
        """Return total count, deterministically sorted PMIDs, and truncation flag."""
        self._check_cancelled()
        if limit <= 0:
            total = self._pubmed.count(query, mindate=mindate, maxdate=maxdate)
            return total, [], total > 0

        first_size = min(SEARCH_PAGE_SIZE, limit)
        self._check_cancelled()
        first = self._pubmed.search(
            query,
            mindate=mindate,
            maxdate=maxdate,
            retmax=first_size,
            retstart=0,
        )
        total = first.count
        collected = list(first.pmids)
        target = min(total, limit)
        start = first_size
        while start < target and len(collected) < target:
            self._check_cancelled()
            request_size = min(SEARCH_PAGE_SIZE, target - start)
            page = self._pubmed.search(
                query,
                mindate=mindate,
                maxdate=maxdate,
                retmax=request_size,
                retstart=start,
            )
            if not page.pmids:
                break
            collected.extend(page.pmids)
            start += request_size
        return total, sorted(set(collected)), total > limit

    def _resolve_seeds(
        self,
        seeds: tuple[SeedPaper, ...],
    ) -> tuple[list[str], list[dict[str, Any]]]:
        resolved: list[str] = []
        entries: list[dict[str, Any]] = []
        for seed in seeds:
            self._check_cancelled()
            pmid: str | None = None
            resolution: str | None = None
            if seed.kind == "pmid":
                pmid = seed.value
                resolution = "pmid"
            else:
                result = self._pubmed.search(f'"{seed.value}"[doi]', retmax=1)
                if result.pmids:
                    pmid = result.pmids[0].strip() or None
                    resolution = "pubmed_doi_search"
            entries.append(
                {
                    "input": seed.canonical,
                    "kind": seed.kind,
                    "value": seed.value,
                    "resolved_pmid": pmid,
                    "resolution": resolution,
                    "status": "resolved" if pmid is not None else "unresolved",
                }
            )
            if pmid is not None and pmid not in resolved:
                resolved.append(pmid)
        return resolved, entries

    def _run_citation_chase(
        self,
        roots: list[str],
        *,
        side: SideLabel,
        expansion: SeedExpansionConstraints,
        constraints: RetrievalConstraints,
    ) -> CitationChaseResult:
        cleaned = sorted(dict.fromkeys(str(root).strip() for root in roots if str(root).strip()))
        if not cleaned or not expansion.directions or self._europepmc is None:
            return CitationChaseResult(roots=cleaned)
        chaser = CitationChaser(self._europepmc, cancel_token=self._cancel_token)
        return chaser.chase(
            cleaned,
            constraints=expansion,
            side=side,
            year_allowed=lambda year: year is None or _within_year_bounds(year, constraints),
        )

    def _expansion_manifest(
        self,
        expansion: SeedExpansionConstraints,
        result: CitationChaseResult,
    ) -> dict[str, Any]:
        return {
            "available": self._europepmc is not None,
            "directions": sorted(expansion.directions),
            "max_hops": expansion.max_hops,
            "max_results_per_seed": expansion.max_results_per_seed,
            "max_seeds_per_side": expansion.max_seeds_per_side,
            "max_nodes_per_hop": expansion.max_nodes_per_hop,
            "max_nodes_total": expansion.max_nodes_total,
            "max_edges_total": expansion.max_edges_total,
            "max_paths_per_target": expansion.max_paths_per_target,
            "max_paths_total": expansion.max_paths_total,
            "max_lookups_total": expansion.max_lookups_total,
            "hops": result.hops,
            "source_papers_expanded": result.source_papers_expanded,
            "raw_records": result.raw_records,
            "skipped_no_pmid": result.skipped_no_pmid,
            "skipped_self_edges": result.skipped_self_edges,
            "candidate_count": len(result.candidates),
            "candidate_cap_truncated": False,
            "filtered_by_date_bounds": result.filtered_by_date_bounds,
            "accepted_pmids": 0,
            "truncated": result.truncated,
            "lookups": result.lookups,
            "edges_count": len(result.edges),
            "paths_count": len(result.paths),
            "queried_pmids": list(result.queried_pmids),
            "truncation_reasons": list(result.truncation_reasons),
            "error_count": len(result.errors),
            "errors": list(result.errors[:20]),
        }

    def _corpus_hash(
        self,
        *,
        query_a: str | None,
        query_c: str | None,
        direct_query: str | None,
        mindate: str | None,
        maxdate: str | None,
        constraints: RetrievalConstraints,
        pmids_a: list[str],
        pmids_c: list[str],
        direct_pmids: list[str],
        direct_count: int,
        retrieval_mode: RetrievalMode = RetrievalMode.ENTITY_PAIR,
        seed_papers_a: tuple[SeedPaper, ...] = (),
        seed_papers_c: tuple[SeedPaper, ...] = (),
        seed_expansion: SeedExpansionConstraints | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "pipeline_version": self._pipeline_version,
            "query_a": query_a,
            "query_c": query_c,
            "direct_query": direct_query,
            "mindate": mindate,
            "maxdate": maxdate,
            "constraints": constraints.model_dump(mode="json"),
            "pmids_a": pmids_a,
            "pmids_c": pmids_c,
            "direct_pmids": direct_pmids,
            "direct_cooccurrence_count": direct_count,
        }
        if retrieval_mode is not RetrievalMode.ENTITY_PAIR or (
            seed_expansion is not None and seed_expansion.chase_entity_roots
        ):
            expansion = seed_expansion or SeedExpansionConstraints()
            payload.update(
                {
                    "retrieval_mode": retrieval_mode.value,
                    "seed_papers_a": [seed.canonical for seed in seed_papers_a],
                    "seed_papers_c": [seed.canonical for seed in seed_papers_c],
                    "seed_expansion": expansion.model_dump(mode="json"),
                    "retrieval_extension_version": (
                        "seed-hybrid-v2"
                        if retrieval_mode is not RetrievalMode.ENTITY_PAIR
                        else "entity-citation-chase-v1"
                    ),
                }
            )
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()

    def _prepare_queries(
        self,
        *,
        entity_a_text: str,
        entity_c_text: str,
        constraints: RetrievalConstraints,
        query_a: QuerySpec | None,
        query_c: QuerySpec | None,
    ) -> tuple[str, str, str, str | None, str | None]:
        resolved_query_a = query_a or QuerySpec(text=entity_a_text)
        resolved_query_c = query_c or QuerySpec(text=entity_c_text)
        query_a_str = build_entity_query(resolved_query_a, include_mesh=constraints.include_mesh)
        query_c_str = build_entity_query(resolved_query_c, include_mesh=constraints.include_mesh)
        direct_query = build_direct_query(query_a_str, query_c_str)
        mindate, maxdate = date_bounds(constraints)
        return query_a_str, query_c_str, direct_query, mindate, maxdate

    def run(
        self,
        entity_a: str,
        entity_c: str,
        *,
        constraints: RetrievalConstraints | None = None,
        query_a: QuerySpec | None = None,
        query_c: QuerySpec | None = None,
        config_snapshot: Mapping[str, Any] | None = None,
        retrieval_mode: RetrievalMode = RetrievalMode.ENTITY_PAIR,
        seed_papers_a: tuple[SeedPaper, ...] = (),
        seed_papers_c: tuple[SeedPaper, ...] = (),
        seed_expansion: SeedExpansionConstraints | None = None,
    ) -> RetrievalResult:
        resolved_constraints = constraints or RetrievalConstraints()
        entity_a_text = entity_a.strip()
        entity_c_text = entity_c.strip()
        if not entity_a_text or not entity_c_text:
            raise ValueError("entity_a and entity_c must not be empty")
        query_a_str, query_c_str, direct_query, mindate, maxdate = self._prepare_queries(
            entity_a_text=entity_a_text,
            entity_c_text=entity_c_text,
            constraints=resolved_constraints,
            query_a=query_a,
            query_c=query_c,
        )

        run_id = self._create_running_run(
            entity_a_text, entity_c_text, resolved_constraints, config_snapshot
        )
        try:
            return self._execute(
                run_id=run_id,
                entity_a=entity_a_text,
                entity_c=entity_c_text,
                query_a=query_a_str,
                query_c=query_c_str,
                direct_query=direct_query,
                constraints=resolved_constraints,
                mindate=mindate,
                maxdate=maxdate,
                manage_status=True,
                retrieval_mode=retrieval_mode,
                seed_papers_a=seed_papers_a,
                seed_papers_c=seed_papers_c,
                seed_expansion=seed_expansion,
            )
        except PipelineCancelledError:
            raise
        except Exception as exc:
            self._mark_failed(run_id, str(exc))
            raise

    def run_in_run(
        self,
        run_id: str,
        entity_a: str,
        entity_c: str,
        *,
        constraints: RetrievalConstraints | None = None,
        query_a: QuerySpec | None = None,
        query_c: QuerySpec | None = None,
        retrieval_mode: RetrievalMode = RetrievalMode.ENTITY_PAIR,
        seed_papers_a: tuple[SeedPaper, ...] = (),
        seed_papers_c: tuple[SeedPaper, ...] = (),
        seed_expansion: SeedExpansionConstraints | None = None,
    ) -> RetrievalResult:
        """Run Stage 1 inside an orchestrator-owned run without changing status."""
        resolved_constraints = constraints or RetrievalConstraints()
        entity_a_text = entity_a.strip()
        entity_c_text = entity_c.strip()
        if not entity_a_text or not entity_c_text:
            raise ValueError("entity_a and entity_c must not be empty")
        with session_scope(self._engine) as session:
            if RunRepository(session).get(run_id) is None:
                raise LookupError(f"run not found: {run_id}")
        query_a_str, query_c_str, direct_query, mindate, maxdate = self._prepare_queries(
            entity_a_text=entity_a_text,
            entity_c_text=entity_c_text,
            constraints=resolved_constraints,
            query_a=query_a,
            query_c=query_c,
        )
        return self._execute(
            run_id=run_id,
            entity_a=entity_a_text,
            entity_c=entity_c_text,
            query_a=query_a_str,
            query_c=query_c_str,
            direct_query=direct_query,
            constraints=resolved_constraints,
            mindate=mindate,
            maxdate=maxdate,
            manage_status=False,
            retrieval_mode=retrieval_mode,
            seed_papers_a=seed_papers_a,
            seed_papers_c=seed_papers_c,
            seed_expansion=seed_expansion,
        )

    def _execute(
        self,
        *,
        run_id: str,
        entity_a: str,
        entity_c: str,
        query_a: str,
        query_c: str,
        direct_query: str,
        constraints: RetrievalConstraints,
        mindate: str | None,
        maxdate: str | None,
        manage_status: bool = True,
        retrieval_mode: RetrievalMode = RetrievalMode.ENTITY_PAIR,
        seed_papers_a: tuple[SeedPaper, ...] = (),
        seed_papers_c: tuple[SeedPaper, ...] = (),
        seed_expansion: SeedExpansionConstraints | None = None,
    ) -> RetrievalResult:
        self._check_cancelled()
        mode = retrieval_mode
        expansion_constraints = seed_expansion or SeedExpansionConstraints()
        query_manifest_a = query_a if mode is not RetrievalMode.SEED_PAPERS else None
        query_manifest_c = query_c if mode is not RetrievalMode.SEED_PAPERS else None
        direct_manifest_query = direct_query if mode is not RetrievalMode.SEED_PAPERS else None

        if mode in {RetrievalMode.ENTITY_PAIR, RetrievalMode.HYBRID}:
            total_a, query_raw_a, search_truncated_a = self._search_pmids(
                query_a,
                mindate=mindate,
                maxdate=maxdate,
                limit=constraints.max_search_ids,
            )
            self._check_cancelled()
            total_c, query_raw_c, search_truncated_c = self._search_pmids(
                query_c,
                mindate=mindate,
                maxdate=maxdate,
                limit=constraints.max_search_ids,
            )
            self._check_cancelled()
            direct_count, direct_pmids, direct_truncated = self._search_pmids(
                direct_query,
                mindate=mindate,
                maxdate=maxdate,
                limit=constraints.max_direct_ids,
            )
        else:
            total_a = total_c = direct_count = 0
            query_raw_a = []
            query_raw_c = []
            search_truncated_a = False
            search_truncated_c = False
            direct_pmids = []
            direct_truncated = False
        self._check_cancelled()

        warnings: list[str] = []

        resolved_seed_pmids_a: list[str] = []
        resolved_seed_pmids_c: list[str] = []
        seed_manifest_a: list[dict[str, Any]] = []
        seed_manifest_c: list[dict[str, Any]] = []
        expansion_ranked_a: list[str] = []
        expansion_ranked_c: list[str] = []
        empty_chase = CitationChaseResult()
        chase_a = empty_chase
        chase_c = empty_chase
        expansion_manifest_a = self._expansion_manifest(expansion_constraints, empty_chase)
        expansion_manifest_c = self._expansion_manifest(expansion_constraints, empty_chase)
        expansion_cap_truncated_a = False
        expansion_cap_truncated_c = False
        expansion_fetch_a: list[str] = []
        expansion_fetch_c: list[str] = []

        if mode is RetrievalMode.ENTITY_PAIR:
            overlap = overlap_metrics(query_raw_a, query_raw_c)
            excluded_ids = set(direct_pmids) | (set(query_raw_a) & set(query_raw_c))
            clean_a = sorted(set(query_raw_a) - excluded_ids)
            clean_c = sorted(set(query_raw_c) - excluded_ids)
            candidate_a = clean_a[: constraints.max_papers_per_side]
            candidate_c = clean_c[: constraints.max_papers_per_side]
            chase_started = False
            if expansion_constraints.chase_entity_roots and expansion_constraints.directions:
                if self._europepmc is None:
                    warnings.append("citation_chase_unavailable")
                else:
                    chase_started = True
                    chase_a = self._run_citation_chase(
                        candidate_a[: expansion_constraints.entity_roots_per_side],
                        side="A",
                        expansion=expansion_constraints,
                        constraints=constraints,
                    )
                    chase_c = self._run_citation_chase(
                        candidate_c[: expansion_constraints.entity_roots_per_side],
                        side="C",
                        expansion=expansion_constraints,
                        constraints=constraints,
                    )
                    expansion_ranked_a = list(chase_a.candidates)
                    expansion_ranked_c = list(chase_c.candidates)
                    expansion_manifest_a = self._expansion_manifest(expansion_constraints, chase_a)
                    expansion_manifest_c = self._expansion_manifest(expansion_constraints, chase_c)
            if chase_started:
                raw_a_set = set(query_raw_a) | set(expansion_ranked_a)
                raw_c_set = set(query_raw_c) | set(expansion_ranked_c)
                overlap = overlap_metrics(sorted(raw_a_set), sorted(raw_c_set))
                excluded_ids = set(direct_pmids) | (set(query_raw_a) & set(query_raw_c))
                opposite_for_a = set(query_raw_c) | set(expansion_ranked_c)
                opposite_for_c = set(query_raw_a) | set(expansion_ranked_a)
                expansion_ranked_a = [
                    pmid
                    for pmid in expansion_ranked_a
                    if pmid not in excluded_ids and pmid not in opposite_for_a
                ]
                expansion_ranked_c = [
                    pmid
                    for pmid in expansion_ranked_c
                    if pmid not in excluded_ids and pmid not in opposite_for_c
                ]
                candidate_a = [pmid for pmid in candidate_a if pmid not in excluded_ids]
                candidate_c = [pmid for pmid in candidate_c if pmid not in excluded_ids]
            expansion_unexcluded_a = [
                pmid for pmid in expansion_ranked_a if pmid not in excluded_ids
            ]
            expansion_unexcluded_c = [
                pmid for pmid in expansion_ranked_c if pmid not in excluded_ids
            ]
            expansion_fetch_a = expansion_unexcluded_a[: constraints.max_search_ids]
            expansion_fetch_c = expansion_unexcluded_c[: constraints.max_search_ids]
            expansion_cap_truncated_a = len(expansion_unexcluded_a) > len(expansion_fetch_a)
            expansion_cap_truncated_c = len(expansion_unexcluded_c) > len(expansion_fetch_c)
            fetch_pmids = list(
                dict.fromkeys(
                    [
                        *candidate_a,
                        *expansion_fetch_a,
                        *candidate_c,
                        *expansion_fetch_c,
                        *direct_pmids,
                    ]
                )
            )
            raw_count_a = len(query_raw_a)
            raw_count_c = len(query_raw_c)
        else:
            resolved_seed_pmids_a, seed_manifest_a = self._resolve_seeds(seed_papers_a)
            resolved_seed_pmids_c, seed_manifest_c = self._resolve_seeds(seed_papers_c)
            chase_a = self._run_citation_chase(
                resolved_seed_pmids_a,
                side="A",
                expansion=expansion_constraints,
                constraints=constraints,
            )
            chase_c = self._run_citation_chase(
                resolved_seed_pmids_c,
                side="C",
                expansion=expansion_constraints,
                constraints=constraints,
            )
            expansion_ranked_a = list(chase_a.candidates)
            expansion_ranked_c = list(chase_c.candidates)
            expansion_manifest_a = self._expansion_manifest(expansion_constraints, chase_a)
            expansion_manifest_c = self._expansion_manifest(expansion_constraints, chase_c)
            raw_a_set = set(query_raw_a) | set(resolved_seed_pmids_a) | set(expansion_ranked_a)
            raw_c_set = set(query_raw_c) | set(resolved_seed_pmids_c) | set(expansion_ranked_c)
            overlap = overlap_metrics(sorted(raw_a_set), sorted(raw_c_set))
            excluded_ids = (
                set(direct_pmids)
                | (set(query_raw_a) & set(query_raw_c))
                | (set(resolved_seed_pmids_a) & set(resolved_seed_pmids_c))
            )
            opposite_base_a = set(query_raw_c) | set(resolved_seed_pmids_c)
            opposite_base_c = set(query_raw_a) | set(resolved_seed_pmids_a)
            opposite_expansions_a = set(expansion_ranked_c)
            opposite_expansions_c = set(expansion_ranked_a)
            query_candidate_a = sorted(set(query_raw_a) - excluded_ids)[
                : constraints.max_papers_per_side
            ]
            query_candidate_c = sorted(set(query_raw_c) - excluded_ids)[
                : constraints.max_papers_per_side
            ]
            expansion_unexcluded_a = [
                pmid
                for pmid in expansion_ranked_a
                if pmid not in excluded_ids
                and pmid not in opposite_base_a
                and pmid not in opposite_expansions_a
            ]
            expansion_unexcluded_c = [
                pmid
                for pmid in expansion_ranked_c
                if pmid not in excluded_ids
                and pmid not in opposite_base_c
                and pmid not in opposite_expansions_c
            ]
            expansion_fetch_a = expansion_unexcluded_a[: constraints.max_search_ids]
            expansion_fetch_c = expansion_unexcluded_c[: constraints.max_search_ids]
            expansion_cap_truncated_a = len(expansion_unexcluded_a) > len(expansion_fetch_a)
            expansion_cap_truncated_c = len(expansion_unexcluded_c) > len(expansion_fetch_c)
            fetch_pmids = list(
                dict.fromkeys(
                    [
                        *resolved_seed_pmids_a,
                        *query_candidate_a,
                        *expansion_fetch_a,
                        *resolved_seed_pmids_c,
                        *query_candidate_c,
                        *expansion_fetch_c,
                        *direct_pmids,
                    ]
                )
            )
            raw_count_a = len(raw_a_set)
            raw_count_c = len(raw_c_set)

        self._check_cancelled()
        articles = self._pubmed.fetch(fetch_pmids) if fetch_pmids else []
        self._check_cancelled()
        articles_by_pmid = {article.pmid: article for article in articles}

        def _filter_expansion(pmids: list[str]) -> tuple[list[str], int]:
            accepted: list[str] = []
            filtered = 0
            for pmid in pmids:
                article = articles_by_pmid.get(pmid)
                if article is None:
                    continue
                if not _within_year_bounds(article.pub_year, constraints):
                    filtered += 1
                    continue
                accepted.append(pmid)
            return accepted, filtered

        if mode is RetrievalMode.ENTITY_PAIR:
            query_valid_a = [pmid for pmid in candidate_a if pmid in articles_by_pmid]
            query_valid_c = [pmid for pmid in candidate_c if pmid in articles_by_pmid]
            expanded_valid_a, filtered_a = _filter_expansion(expansion_fetch_a)
            expanded_valid_c, filtered_c = _filter_expansion(expansion_fetch_c)
            ordered_a = [
                pmid
                for pmid in dict.fromkeys([*query_valid_a, *expanded_valid_a])
                if pmid not in excluded_ids and pmid in articles_by_pmid
            ]
            ordered_c = [
                pmid
                for pmid in dict.fromkeys([*query_valid_c, *expanded_valid_c])
                if pmid not in excluded_ids and pmid in articles_by_pmid
            ]
            corpus_truncated_a = (
                len(clean_a) > constraints.max_papers_per_side
                or len(ordered_a) > constraints.max_papers_per_side
            )
            corpus_truncated_c = (
                len(clean_c) > constraints.max_papers_per_side
                or len(ordered_c) > constraints.max_papers_per_side
            )
            included_a = ordered_a[: constraints.max_papers_per_side]
            included_c = ordered_c[: constraints.max_papers_per_side]
            included_set_a = set(included_a)
            included_set_c = set(included_c)
            expanded_pmids_a = sorted(pmid for pmid in expanded_valid_a if pmid in included_set_a)
            expanded_pmids_c = sorted(pmid for pmid in expanded_valid_c if pmid in included_set_c)
            excluded_pmids = [pmid for pmid in direct_pmids if pmid in articles_by_pmid]
            missing_pmids = [pmid for pmid in fetch_pmids if pmid not in articles_by_pmid]
            expansion_manifest_a.update(
                {
                    "candidate_cap_truncated": expansion_cap_truncated_a,
                    "filtered_by_date_bounds": chase_a.filtered_by_date_bounds + filtered_a,
                    "accepted_pmids": len(expanded_valid_a),
                }
            )
            expansion_manifest_c.update(
                {
                    "candidate_cap_truncated": expansion_cap_truncated_c,
                    "filtered_by_date_bounds": chase_c.filtered_by_date_bounds + filtered_c,
                    "accepted_pmids": len(expanded_valid_c),
                }
            )
            if chase_a.truncated or expansion_cap_truncated_a:
                warnings.append("citation_chase_truncated:A")
            if chase_c.truncated or expansion_cap_truncated_c:
                warnings.append("citation_chase_truncated:C")
            if chase_a.errors:
                warnings.append("citation_chase_error:A")
            if chase_c.errors:
                warnings.append("citation_chase_error:C")
        else:
            expanded_valid_a, filtered_a = _filter_expansion(expansion_fetch_a)
            expanded_valid_c, filtered_c = _filter_expansion(expansion_fetch_c)
            query_valid_a = [pmid for pmid in query_candidate_a if pmid in articles_by_pmid]
            query_valid_c = [pmid for pmid in query_candidate_c if pmid in articles_by_pmid]

            def _merge_side(
                seeds: list[str],
                query_pmids: list[str],
                expanded_pmids: list[str],
            ) -> list[str]:
                ordered: list[str] = []
                seen: set[str] = set()
                for pmid in [*seeds, *query_pmids, *expanded_pmids]:
                    if pmid in excluded_ids or pmid in seen:
                        continue
                    if pmid not in articles_by_pmid:
                        continue
                    seen.add(pmid)
                    ordered.append(pmid)
                return ordered

            ordered_a = _merge_side(resolved_seed_pmids_a, query_valid_a, expanded_valid_a)
            ordered_c = _merge_side(resolved_seed_pmids_c, query_valid_c, expanded_valid_c)
            corpus_truncated_a = len(ordered_a) > constraints.max_papers_per_side
            corpus_truncated_c = len(ordered_c) > constraints.max_papers_per_side
            included_a = ordered_a[: constraints.max_papers_per_side]
            included_c = ordered_c[: constraints.max_papers_per_side]
            included_set_a = set(included_a)
            included_set_c = set(included_c)
            expanded_pmids_a = sorted(pmid for pmid in expanded_valid_a if pmid in included_set_a)
            expanded_pmids_c = sorted(pmid for pmid in expanded_valid_c if pmid in included_set_c)
            excluded_pmids = [pmid for pmid in sorted(excluded_ids) if pmid in articles_by_pmid]
            missing_pmids = [pmid for pmid in fetch_pmids if pmid not in articles_by_pmid]

            def _annotate_seeds(
                entries: list[dict[str, Any]],
                side: str,
            ) -> None:
                for entry in entries:
                    pmid = entry["resolved_pmid"]
                    if pmid is None:
                        warnings.append(f"seed_unresolved:{side}:{entry['input']}")
                        continue
                    article = articles_by_pmid.get(pmid)
                    if article is None:
                        entry["status"] = "missing_metadata"
                        warnings.append(f"seed_missing_metadata:{side}:{pmid}")
                    elif pmid in excluded_ids:
                        entry["status"] = "excluded"
                        warnings.append(f"seed_excluded_direct_or_overlap:{side}:{pmid}")
                    else:
                        entry["status"] = "included"
                        if not _within_year_bounds(article.pub_year, constraints):
                            warnings.append(f"seed_outside_date_bounds:{side}:{pmid}")

            _annotate_seeds(seed_manifest_a, "A")
            _annotate_seeds(seed_manifest_c, "C")
            expansion_manifest_a.update(
                {
                    "candidate_cap_truncated": expansion_cap_truncated_a,
                    "filtered_by_date_bounds": chase_a.filtered_by_date_bounds + filtered_a,
                    "accepted_pmids": len(expanded_valid_a),
                }
            )
            expansion_manifest_c.update(
                {
                    "candidate_cap_truncated": expansion_cap_truncated_c,
                    "filtered_by_date_bounds": chase_c.filtered_by_date_bounds + filtered_c,
                    "accepted_pmids": len(expanded_valid_c),
                }
            )
            if self._europepmc is None and expansion_constraints.directions:
                warnings.append("seed_expansion_unavailable")
            if expansion_manifest_a["truncated"] or expansion_manifest_a["candidate_cap_truncated"]:
                warnings.append("seed_expansion_truncated:A")
            if expansion_manifest_c["truncated"] or expansion_manifest_c["candidate_cap_truncated"]:
                warnings.append("seed_expansion_truncated:C")
            if chase_a.truncated or expansion_cap_truncated_a:
                warnings.append("citation_chase_truncated:A")
            if chase_c.truncated or expansion_cap_truncated_c:
                warnings.append("citation_chase_truncated:C")
            if chase_a.errors:
                warnings.append("citation_chase_error:A")
            if chase_c.errors:
                warnings.append("citation_chase_error:C")

        edge_map: dict[tuple[str, str], CitationEdge] = {}
        for edge in [*chase_a.edges, *chase_c.edges]:
            edge_map.setdefault((edge.citing_pmid, edge.cited_pmid), edge)
        citation_edges = [edge_map[key] for key in sorted(edge_map)]

        path_map: dict[str, DiscoveryPath] = {}
        for path in [*chase_a.paths, *chase_c.paths]:
            path_map.setdefault(path.path_hash, path)
        expansion_paths = sorted(
            path_map.values(),
            key=lambda path: (
                path.path_kind,
                path.side or "",
                path.root_pmid,
                path.target_pmid,
                path.depth,
                path.nodes,
                path.path_hash,
            ),
        )[: expansion_constraints.max_paths_total]
        remaining_path_budget = max(0, expansion_constraints.max_paths_total - len(expansion_paths))
        cross_corpus_paths: list[DiscoveryPath] = []
        if remaining_path_budget > 0:
            cross_corpus_paths = find_cross_corpus_paths(
                citation_edges,
                pmids_a=included_a,
                pmids_c=included_c,
                max_paths=min(10, remaining_path_budget),
                max_depth=max(1, expansion_constraints.max_hops * 2),
            )
        citation_paths = [*expansion_paths, *cross_corpus_paths]
        covered_pmids = sorted(set(chase_a.queried_pmids) | set(chase_c.queried_pmids))

        ratio = direct_ratio(direct_count, total_a, total_c)
        status = classify_disjointness(
            direct_count=direct_count,
            overlap_count=overlap.overlap_count,
            total_a=total_a,
            total_c=total_c,
            max_direct_overlap_ratio=constraints.max_direct_overlap_ratio,
        )
        direct_checked = mode is not RetrievalMode.SEED_PAPERS
        self._check_cancelled()
        citation = citation_metrics(
            self._europepmc,
            included_a,
            included_c,
            limit=constraints.citation_check_limit,
            cancel_token=self._cancel_token,
            citation_edges=citation_edges,
            citation_covered_pmids=covered_pmids,
        )
        self._check_cancelled()
        corpus_hash = self._corpus_hash(
            query_a=query_manifest_a,
            query_c=query_manifest_c,
            direct_query=direct_manifest_query,
            mindate=mindate,
            maxdate=maxdate,
            constraints=constraints,
            pmids_a=included_a,
            pmids_c=included_c,
            direct_pmids=direct_pmids,
            direct_count=direct_count,
            retrieval_mode=mode,
            seed_papers_a=seed_papers_a,
            seed_papers_c=seed_papers_c,
            seed_expansion=expansion_constraints,
        )
        seed_empty_sides: list[str] = []
        if mode is RetrievalMode.SEED_PAPERS:
            if not included_a:
                seed_empty_sides.append("A")
                warnings.append("seed_corpus_empty:A")
            if not included_c:
                seed_empty_sides.append("C")
                warnings.append("seed_corpus_empty:C")
        retrieval_warnings = sorted(set(warnings))
        manifest: dict[str, Any] = {
            "stage": "retrieval",
            "pipeline_version": self._pipeline_version,
            "generated_at": utcnow().isoformat(),
            "retrieval_mode": mode.value,
            "entity_a": {
                "text": entity_a,
                "query": query_manifest_a,
                "total_hits": total_a,
                "retrieved_count": raw_count_a,
                "included_pmids": included_a,
                "truncated": corpus_truncated_a,
                "search_ids_truncated": search_truncated_a,
                "seed_pmids": sorted(resolved_seed_pmids_a),
                "expanded_pmids": expanded_pmids_a,
                "source_counts": {
                    "query": len(query_raw_a),
                    "seeds": len(resolved_seed_pmids_a),
                    "expansion": len(expansion_ranked_a),
                    "included": len(included_a),
                },
            },
            "entity_c": {
                "text": entity_c,
                "query": query_manifest_c,
                "total_hits": total_c,
                "retrieved_count": raw_count_c,
                "included_pmids": included_c,
                "truncated": corpus_truncated_c,
                "search_ids_truncated": search_truncated_c,
                "seed_pmids": sorted(resolved_seed_pmids_c),
                "expanded_pmids": expanded_pmids_c,
                "source_counts": {
                    "query": len(query_raw_c),
                    "seeds": len(resolved_seed_pmids_c),
                    "expansion": len(expansion_ranked_c),
                    "included": len(included_c),
                },
            },
            "seeds": {"A": seed_manifest_a, "C": seed_manifest_c},
            "expansion": {
                "citation_chase_version": CITATION_CHASE_VERSION,
                "directions": sorted(expansion_constraints.directions),
                "max_hops": expansion_constraints.max_hops,
                "max_results_per_seed": expansion_constraints.max_results_per_seed,
                "max_seeds_per_side": expansion_constraints.max_seeds_per_side,
                "max_nodes_per_hop": expansion_constraints.max_nodes_per_hop,
                "max_nodes_total": expansion_constraints.max_nodes_total,
                "max_edges_total": expansion_constraints.max_edges_total,
                "max_paths_per_target": expansion_constraints.max_paths_per_target,
                "max_paths_total": expansion_constraints.max_paths_total,
                "max_lookups_total": expansion_constraints.max_lookups_total,
                "chase_entity_roots": expansion_constraints.chase_entity_roots,
                "entity_roots_per_side": expansion_constraints.entity_roots_per_side,
                "A": expansion_manifest_a,
                "C": expansion_manifest_c,
            },
            "citation_graph": {
                "version": CITATION_CHASE_VERSION,
                "persisted": True,
                "edges_count": len(citation_edges),
                "paths_count": len(citation_paths),
                "expansion_paths_count": len(expansion_paths),
                "cross_corpus_paths_count": len(cross_corpus_paths),
                "covered_pmids": covered_pmids,
                "truncated": chase_a.truncated or chase_c.truncated,
                "error_count": len(chase_a.errors) + len(chase_c.errors),
            },
            "retrieval_warnings": retrieval_warnings,
            "constraints": constraints.model_dump(mode="json"),
            "disjointness": {
                "direct_query": direct_manifest_query,
                "direct_cooccurrence_count": direct_count,
                "direct_cooccurrence_checked": direct_checked,
                "direct_pmids": direct_pmids,
                "direct_pmids_truncated": direct_truncated,
                "overlap_count": overlap.overlap_count,
                "jaccard": overlap.jaccard,
                "direct_ratio": ratio,
                "status": status.value,
                "excluded_pmids": sorted(excluded_ids),
                "citation": citation.model_dump(mode="json"),
            },
            "corpus": {
                "corpus_hash": corpus_hash,
                "scope_key": corpus_scope_key(corpus_hash),
                "pmids_a": included_a,
                "pmids_c": included_c,
            },
            "missing_pmids": missing_pmids,
        }

        now = utcnow()
        with session_scope(self._engine) as session:
            paper_repo = PaperRepository(session)
            document_repo = DocumentRepository(session)
            pmid_to_id: dict[str, int] = {}
            for article in articles:
                paper = paper_repo.upsert(
                    source=PaperSource.PUBMED,
                    source_id=article.pmid,
                    title=article.title,
                    abstract=article.abstract,
                    pmid=article.pmid,
                    doi=article.doi,
                    authors=article.authors,
                    mesh_terms=article.mesh_terms,
                    journal=article.journal,
                    pub_year=article.pub_year,
                    fetched_at=now,
                )
                if not document_repo.has_chunks(paper.id):
                    sections, chunks = document_structure_from_abstract(article.abstract)
                    if sections:
                        document_repo.replace_structure(
                            paper.id,
                            sections=sections,
                            chunks=chunks,
                        )
                pmid_to_id[article.pmid] = paper.id

            run_repo = RunRepository(session)
            run = run_repo.get(run_id)
            if run is None:
                raise LookupError(f"run not found: {run_id}")
            existing_manifest = {} if manage_status else dict(run.manifest or {})
            if not manage_status:
                session.execute(delete(RunPaper).where(RunPaper.run_id == run_id))
                session.flush()
            CitationRepository(session).replace_run_graph(run_id, citation_edges, citation_paths)
            paper_ids_a = [pmid_to_id[pmid] for pmid in included_a if pmid in pmid_to_id]
            paper_ids_c = [pmid_to_id[pmid] for pmid in included_c if pmid in pmid_to_id]
            excluded_paper_ids = [pmid_to_id[pmid] for pmid in excluded_pmids if pmid in pmid_to_id]
            run_repo.add_papers(run_id, paper_ids_a, RunPaperSide.A)
            run_repo.add_papers(run_id, paper_ids_c, RunPaperSide.C)
            run_repo.add_papers(run_id, excluded_paper_ids, RunPaperSide.EXCLUDED)
            manifest = {**existing_manifest, **manifest}
            run_repo.set_manifest(run_id, manifest)
            if manage_status and not seed_empty_sides:
                run_repo.update_status(run_id, RunStatus.COMPLETED)

        if seed_empty_sides:
            raise ValueError(
                "seed_papers mode produced no included papers for side(s): "
                + ", ".join(seed_empty_sides)
            )

        return RetrievalResult(
            run_id=run_id,
            manifest=manifest,
            paper_ids_a=paper_ids_a,
            paper_ids_c=paper_ids_c,
            excluded_paper_ids=excluded_paper_ids,
        )
