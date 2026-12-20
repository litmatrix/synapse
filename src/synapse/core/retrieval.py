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
from synapse.core.disjointness import (
    citation_metrics,
    classify_disjointness,
    direct_ratio,
    overlap_metrics,
)
from synapse.core.queries import (
    QuerySpec,
    RetrievalConstraints,
    build_direct_query,
    build_entity_query,
    corpus_scope_key,
    date_bounds,
)
from synapse.db.base import PaperSource, RunPaperSide, RunStatus, utcnow
from synapse.db.engine import session_scope
from synapse.db.models import RunPaper
from synapse.db.repositories import PaperRepository, RunRepository

SEARCH_PAGE_SIZE = 500
_SECRET_CONFIG_KEYS = frozenset(
    {"api_key", "api-key", "apikey", "secret", "token", "access_token", "password"}
)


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

    def _corpus_hash(
        self,
        *,
        query_a: str,
        query_c: str,
        direct_query: str,
        mindate: str | None,
        maxdate: str | None,
        constraints: RetrievalConstraints,
        pmids_a: list[str],
        pmids_c: list[str],
        direct_pmids: list[str],
        direct_count: int,
    ) -> str:
        payload = {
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
    ) -> RetrievalResult:
        self._check_cancelled()
        total_a, raw_a, search_truncated_a = self._search_pmids(
            query_a,
            mindate=mindate,
            maxdate=maxdate,
            limit=constraints.max_search_ids,
        )
        self._check_cancelled()
        total_c, raw_c, search_truncated_c = self._search_pmids(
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
        self._check_cancelled()

        overlap = overlap_metrics(raw_a, raw_c)
        excluded_ids = set(direct_pmids) | (set(raw_a) & set(raw_c))
        clean_a = sorted(set(raw_a) - excluded_ids)
        clean_c = sorted(set(raw_c) - excluded_ids)
        corpus_truncated_a = len(clean_a) > constraints.max_papers_per_side
        corpus_truncated_c = len(clean_c) > constraints.max_papers_per_side
        candidate_a = clean_a[: constraints.max_papers_per_side]
        candidate_c = clean_c[: constraints.max_papers_per_side]

        fetch_pmids = list(dict.fromkeys([*candidate_a, *candidate_c, *direct_pmids]))
        self._check_cancelled()
        articles = self._pubmed.fetch(fetch_pmids) if fetch_pmids else []
        self._check_cancelled()
        articles_by_pmid = {article.pmid: article for article in articles}
        included_a = [pmid for pmid in candidate_a if pmid in articles_by_pmid]
        included_c = [pmid for pmid in candidate_c if pmid in articles_by_pmid]
        excluded_pmids = [pmid for pmid in direct_pmids if pmid in articles_by_pmid]
        missing_pmids = [pmid for pmid in fetch_pmids if pmid not in articles_by_pmid]

        ratio = direct_ratio(direct_count, total_a, total_c)
        status = classify_disjointness(
            direct_count=direct_count,
            overlap_count=overlap.overlap_count,
            total_a=total_a,
            total_c=total_c,
            max_direct_overlap_ratio=constraints.max_direct_overlap_ratio,
        )
        self._check_cancelled()
        citation = citation_metrics(
            self._europepmc,
            included_a,
            included_c,
            limit=constraints.citation_check_limit,
            cancel_token=self._cancel_token,
        )
        self._check_cancelled()
        corpus_hash = self._corpus_hash(
            query_a=query_a,
            query_c=query_c,
            direct_query=direct_query,
            mindate=mindate,
            maxdate=maxdate,
            constraints=constraints,
            pmids_a=included_a,
            pmids_c=included_c,
            direct_pmids=direct_pmids,
            direct_count=direct_count,
        )
        manifest: dict[str, Any] = {
            "stage": "retrieval",
            "pipeline_version": self._pipeline_version,
            "generated_at": utcnow().isoformat(),
            "entity_a": {
                "text": entity_a,
                "query": query_a,
                "total_hits": total_a,
                "retrieved_count": len(raw_a),
                "included_pmids": included_a,
                "truncated": corpus_truncated_a,
                "search_ids_truncated": search_truncated_a,
            },
            "entity_c": {
                "text": entity_c,
                "query": query_c,
                "total_hits": total_c,
                "retrieved_count": len(raw_c),
                "included_pmids": included_c,
                "truncated": corpus_truncated_c,
                "search_ids_truncated": search_truncated_c,
            },
            "constraints": constraints.model_dump(mode="json"),
            "disjointness": {
                "direct_query": direct_query,
                "direct_cooccurrence_count": direct_count,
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
                pmid_to_id[article.pmid] = paper.id

            run_repo = RunRepository(session)
            run = run_repo.get(run_id)
            if run is None:
                raise LookupError(f"run not found: {run_id}")
            existing_manifest = {} if manage_status else dict(run.manifest or {})
            if not manage_status:
                session.execute(delete(RunPaper).where(RunPaper.run_id == run_id))
                session.flush()
            paper_ids_a = [pmid_to_id[pmid] for pmid in included_a if pmid in pmid_to_id]
            paper_ids_c = [pmid_to_id[pmid] for pmid in included_c if pmid in pmid_to_id]
            excluded_paper_ids = [pmid_to_id[pmid] for pmid in excluded_pmids if pmid in pmid_to_id]
            run_repo.add_papers(run_id, paper_ids_a, RunPaperSide.A)
            run_repo.add_papers(run_id, paper_ids_c, RunPaperSide.C)
            run_repo.add_papers(run_id, excluded_paper_ids, RunPaperSide.EXCLUDED)
            manifest = {**existing_manifest, **manifest}
            run_repo.set_manifest(run_id, manifest)
            if manage_status:
                run_repo.update_status(run_id, RunStatus.COMPLETED)

        return RetrievalResult(
            run_id=run_id,
            manifest=manifest,
            paper_ids_a=paper_ids_a,
            paper_ids_c=paper_ids_c,
            excluded_paper_ids=excluded_paper_ids,
        )
