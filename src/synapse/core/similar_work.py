"""Bounded co-citation, bibliographic-coupling, and embedding similarity discovery."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from synapse.cancellation import CancellationToken, PipelineCancelledError
from synapse.clients.base import SourceError
from synapse.clients.europepmc import EuropePMCClient
from synapse.clients.models import CitationRecord
from synapse.core.citation_chase import CitationDirection, CitationEdge, SideLabel
from synapse.core.embeddings import (
    CachedEmbeddingService,
    EmbeddingTarget,
    cosine_similarity,
)

SIMILAR_WORK_VERSION = "similar-work-v1"
SimilarWorkMethod = Literal["bibliographic_coupling", "co_citation", "embedding"]
EmbeddingFn = Callable[[Sequence[str]], Sequence[Sequence[float]]]

_METHOD_PRIORITY: dict[str, int] = {
    "bibliographic_coupling": 0,
    "co_citation": 1,
    "embedding": 2,
}


def _default_methods() -> frozenset[SimilarWorkMethod]:
    return frozenset({"bibliographic_coupling", "co_citation"})


_METHOD_ALIASES: dict[str, SimilarWorkMethod] = {
    "bibliographic_coupling": "bibliographic_coupling",
    "bibliographic-coupling": "bibliographic_coupling",
    "bibliographic": "bibliographic_coupling",
    "bc": "bibliographic_coupling",
    "co_citation": "co_citation",
    "co-citation": "co_citation",
    "cocitation": "co_citation",
    "cc": "co_citation",
    "embedding": "embedding",
    "embeddings": "embedding",
}


def parse_similar_work_methods(text: str) -> frozenset[SimilarWorkMethod]:
    """Parse ``both``, ``none``, ``all``, or comma-separated Similar Work methods."""
    normalized = text.strip().casefold().replace("_", "-")
    if normalized == "both":
        return frozenset({"bibliographic_coupling", "co_citation"})
    if normalized in {"none", ""}:
        return frozenset()
    if normalized == "all":
        return frozenset({"bibliographic_coupling", "co_citation", "embedding"})
    parts = {part.strip() for part in normalized.split(",") if part.strip()}
    parsed: set[SimilarWorkMethod] = set()
    for part in parts:
        method = _METHOD_ALIASES.get(part) or _METHOD_ALIASES.get(part.replace("-", "_"))
        if method is None:
            raise ValueError(
                "similar methods must be both, none, all, or a comma-separated list of "
                "bibliographic-coupling, co-citation, and embedding"
            )
        parsed.add(method)
    return frozenset(parsed)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SimilarWorkConstraints(BaseModel):
    """Bounded candidate generation and fusion settings for Similar Work."""

    enabled: bool | None = None
    methods: frozenset[SimilarWorkMethod] = Field(default_factory=_default_methods)
    max_anchors_per_side: int = Field(default=10, ge=1, le=100)
    max_neighbors_per_anchor: int = Field(default=50, ge=1, le=500)
    max_two_hop_lookups_per_side: int = Field(default=100, ge=0, le=1000)
    max_candidates_per_side: int = Field(default=100, ge=1, le=500)
    max_candidates_total: int = Field(default=200, ge=1, le=1000)
    min_shared_neighbors: int = Field(default=1, ge=1, le=100)
    min_similarity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    max_evidence_neighbors: int = Field(default=5, ge=1, le=50)
    include_query_hits_as_anchors: bool = True
    bibliographic_coupling_weight: float = Field(default=1.0, ge=0.0)
    co_citation_weight: float = Field(default=1.0, ge=0.0)
    embedding_weight: float = Field(default=0.5, ge=0.0)
    embedding_batch_size: int = Field(default=64, ge=1, le=512)

    def enabled_for_mode(self, retrieval_mode: str) -> bool:
        """Resolve auto enablement: seed/hybrid on, entity_pair opt-in."""
        if self.enabled is not None:
            return self.enabled
        return retrieval_mode != "entity_pair"


class SimilarWorkCandidate(_StrictModel):
    """One persisted method-level similar-work candidate row."""

    side: SideLabel | None = None
    anchor_pmid: str = Field(min_length=1)
    anchor_pmids: list[str] = Field(default_factory=list)
    candidate_pmid: str = Field(min_length=1)
    method: SimilarWorkMethod
    score: float = Field(ge=0.0)
    rank: int = Field(default=0, ge=0)
    shared_neighbor_count: int = Field(default=0, ge=0)
    shared_neighbors: list[str] = Field(default_factory=list)
    component_scores: dict[str, float] = Field(default_factory=dict)
    status: str = "candidate"
    exclusion_reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class FusedSimilarWorkCandidate(_StrictModel):
    """Candidate-level fused similarity score across methods and anchors."""

    side: SideLabel | None = None
    candidate_pmid: str = Field(min_length=1)
    score: float = Field(ge=0.0)
    anchor_pmid: str = Field(min_length=1)
    anchor_pmids: list[str] = Field(default_factory=list)
    methods: list[SimilarWorkMethod] = Field(default_factory=list)
    component_scores: dict[str, float] = Field(default_factory=dict)
    shared_neighbor_count: int = Field(default=0, ge=0)
    shared_neighbors: list[str] = Field(default_factory=list)


class SimilarWorkResult(_StrictModel):
    """Bounded similar-work candidate generation result for one side."""

    side: SideLabel | None = None
    anchors: list[str] = Field(default_factory=list)
    candidates: list[SimilarWorkCandidate] = Field(default_factory=list)
    edges: list[CitationEdge] = Field(default_factory=list)
    queried_pmids: list[str] = Field(default_factory=list)
    lookups: int = 0
    raw_records: int = 0
    skipped_no_pmid: int = 0
    filtered_by_date_bounds: int = 0
    errors: list[str] = Field(default_factory=list)
    truncation_reasons: list[str] = Field(default_factory=list)
    truncated: bool = False
    embedding_used: bool = False


def _normalize_pmid(raw: object) -> str | None:
    if raw is None:
        return None
    value = str(raw).strip()
    if not value.isdigit():
        return None
    try:
        if int(value) <= 0:
            return None
    except ValueError:
        return None
    return value


def _record_metadata(record: CitationRecord) -> dict[str, Any]:
    return record.model_dump(exclude_none=True)


def _method_weight(method: str, constraints: SimilarWorkConstraints) -> float:
    if method == "bibliographic_coupling":
        return constraints.bibliographic_coupling_weight
    if method == "co_citation":
        return constraints.co_citation_weight
    if method == "embedding":
        return constraints.embedding_weight
    return 0.0


class SimilarWorkFinder:
    """Generate bounded paper similarity candidates from citations or embeddings."""

    def __init__(
        self,
        europepmc: EuropePMCClient | None = None,
        *,
        cancel_token: CancellationToken | None = None,
        embed_fn: EmbeddingFn | None = None,
        embedding_service: CachedEmbeddingService | None = None,
    ) -> None:
        self._europepmc = europepmc
        self._cancel_token = cancel_token
        self._embed_fn = embed_fn
        self._embedding_service = embedding_service

    def _check_cancelled(self) -> None:
        if self._cancel_token is not None:
            self._cancel_token.raise_if_cancelled(stage="retrieval")

    def find_citation(
        self,
        anchors: Sequence[str],
        *,
        constraints: SimilarWorkConstraints,
        side: SideLabel | None = None,
        year_allowed: Callable[[int | None], bool] | None = None,
    ) -> SimilarWorkResult:
        cleaned_anchors = sorted(
            {pmid for pmid in (_normalize_pmid(anchor) for anchor in anchors) if pmid is not None}
        )
        citation_methods = sorted(
            method
            for method in constraints.methods
            if method in {"bibliographic_coupling", "co_citation"}
        )
        europepmc = self._europepmc
        if not cleaned_anchors or not citation_methods or europepmc is None:
            return SimilarWorkResult(side=side, anchors=cleaned_anchors)

        root_set = set(cleaned_anchors)
        limit = constraints.max_neighbors_per_anchor
        page_size = min(100, limit)
        max_pages = max(1, (limit + page_size - 1) // page_size)
        caches: dict[tuple[str, str], list[CitationRecord]] = {}
        lookups = 0
        raw_records = 0
        skipped_no_pmid = 0
        queried_pmids: set[str] = set()
        errors: list[str] = []
        reasons: set[str] = set()
        budget_exhausted = False
        filtered_date_nodes: set[str] = set()
        filtered_by_date_bounds = 0
        edges: dict[tuple[str, str], CitationEdge] = {}
        best_rows: dict[tuple[str, str], tuple[float, int, str, list[str], int]] = {}
        anchors_by_key: dict[tuple[str, str], set[str]] = defaultdict(set)

        def add_edge(
            record: CitationRecord,
            *,
            citing_pmid: str,
            cited_pmid: str,
            direction: CitationDirection,
            queried_pmid: str,
            first_hop: int,
            root_pmid: str,
        ) -> None:
            if citing_pmid == cited_pmid:
                return
            key = (citing_pmid, cited_pmid)
            if key in edges:
                return
            edges[key] = CitationEdge(
                citing_pmid=citing_pmid,
                cited_pmid=cited_pmid,
                discovered_via=direction,
                queried_pmid=queried_pmid,
                first_hop=first_hop,
                first_root_pmid=root_pmid,
                record_metadata=_record_metadata(record),
            )

        def fetch(kind: str, pmid: str) -> list[CitationRecord]:
            nonlocal lookups, raw_records, budget_exhausted
            cache_key = (kind, pmid)
            cached = caches.get(cache_key)
            if cached is not None:
                return cached
            if budget_exhausted or lookups >= constraints.max_two_hop_lookups_per_side:
                reasons.add("max_two_hop_lookups_per_side")
                budget_exhausted = True
                return []
            self._check_cancelled()
            lookups += 1
            try:
                if kind == "references":
                    records = europepmc.references(
                        pmid,
                        page_size=page_size,
                        max_pages=max_pages,
                        limit=limit,
                    )
                else:
                    records = europepmc.citations(
                        pmid,
                        page_size=page_size,
                        max_pages=max_pages,
                        limit=limit,
                    )
            except PipelineCancelledError:
                raise
            except SourceError as exc:
                errors.append(f"{kind}:{pmid}:{exc}")
                records = []
            queried_pmids.add(pmid)
            raw_records += len(records)
            if len(records) >= limit:
                reasons.add("per_lookup_limit")
            caches[cache_key] = records
            return records

        def admit_candidate(
            record: CitationRecord,
        ) -> tuple[str | None, bool]:
            nonlocal skipped_no_pmid, filtered_by_date_bounds
            linked = _normalize_pmid(record.pmid)
            if linked is None:
                skipped_no_pmid += 1
                return None, False
            if linked in root_set:
                return None, False
            if linked in filtered_date_nodes:
                return None, False
            if (
                year_allowed is not None
                and record.pub_year is not None
                and not year_allowed(record.pub_year)
            ):
                filtered_date_nodes.add(linked)
                filtered_by_date_bounds += 1
                return None, False
            return linked, True

        def store_candidate(
            *,
            method: SimilarWorkMethod,
            candidate_pmid: str,
            anchor: str,
            score: float,
            shared_neighbors: set[str],
            anchor_degree: int,
        ) -> None:
            shared_count = len(shared_neighbors)
            if shared_count < constraints.min_shared_neighbors:
                return
            if score < constraints.min_similarity_score:
                return
            key = (method, candidate_pmid)
            anchors_by_key[key].add(anchor)
            existing = best_rows.get(key)
            evidence = sorted(shared_neighbors)[: constraints.max_evidence_neighbors]
            if (
                existing is None
                or score > existing[0]
                or (score == existing[0] and anchor < existing[2])
            ):
                best_rows[key] = (score, shared_count, anchor, evidence, anchor_degree)

        for anchor in cleaned_anchors:
            self._check_cancelled()
            if "bibliographic_coupling" in citation_methods:
                refs = fetch("references", anchor)
                anchor_ref_pmids: list[str] = []
                seen_refs: set[str] = set()
                for record in refs:
                    ref_pmid = _normalize_pmid(record.pmid)
                    if ref_pmid is None:
                        skipped_no_pmid += 1
                        continue
                    if ref_pmid not in seen_refs:
                        seen_refs.add(ref_pmid)
                        anchor_ref_pmids.append(ref_pmid)
                    add_edge(
                        record,
                        citing_pmid=anchor,
                        cited_pmid=ref_pmid,
                        direction="references",
                        queried_pmid=anchor,
                        first_hop=1,
                        root_pmid=anchor,
                    )
                shared_refs_by_candidate: dict[str, set[str]] = defaultdict(set)
                for ref_pmid in sorted(anchor_ref_pmids):
                    if budget_exhausted:
                        break
                    citers = fetch("citations", ref_pmid)
                    for record in citers:
                        linked, admitted = admit_candidate(record)
                        if linked is None:
                            continue
                        add_edge(
                            record,
                            citing_pmid=linked,
                            cited_pmid=ref_pmid,
                            direction="citations",
                            queried_pmid=ref_pmid,
                            first_hop=2,
                            root_pmid=anchor,
                        )
                        if not admitted:
                            continue
                        shared_refs_by_candidate[linked].add(ref_pmid)
                degree = len(anchor_ref_pmids)
                for candidate_pmid, shared in sorted(shared_refs_by_candidate.items()):
                    score = len(shared) / max(1, degree)
                    store_candidate(
                        method="bibliographic_coupling",
                        candidate_pmid=candidate_pmid,
                        anchor=anchor,
                        score=score,
                        shared_neighbors=shared,
                        anchor_degree=degree,
                    )

            if "co_citation" in citation_methods:
                citing_records = fetch("citations", anchor)
                citer_pmids: list[str] = []
                seen_citers: set[str] = set()
                for record in citing_records:
                    citer_pmid = _normalize_pmid(record.pmid)
                    if citer_pmid is None:
                        skipped_no_pmid += 1
                        continue
                    if citer_pmid not in seen_citers:
                        seen_citers.add(citer_pmid)
                        citer_pmids.append(citer_pmid)
                    add_edge(
                        record,
                        citing_pmid=citer_pmid,
                        cited_pmid=anchor,
                        direction="citations",
                        queried_pmid=anchor,
                        first_hop=1,
                        root_pmid=anchor,
                    )
                shared_citers_by_candidate: dict[str, set[str]] = defaultdict(set)
                for citer_pmid in sorted(citer_pmids):
                    if budget_exhausted:
                        break
                    refs = fetch("references", citer_pmid)
                    for record in refs:
                        linked, admitted = admit_candidate(record)
                        if linked is None:
                            continue
                        add_edge(
                            record,
                            citing_pmid=citer_pmid,
                            cited_pmid=linked,
                            direction="references",
                            queried_pmid=citer_pmid,
                            first_hop=2,
                            root_pmid=anchor,
                        )
                        if not admitted:
                            continue
                        shared_citers_by_candidate[linked].add(citer_pmid)
                degree = len(citer_pmids)
                for candidate_pmid, shared in sorted(shared_citers_by_candidate.items()):
                    score = len(shared) / max(1, degree)
                    store_candidate(
                        method="co_citation",
                        candidate_pmid=candidate_pmid,
                        anchor=anchor,
                        score=score,
                        shared_neighbors=shared,
                        anchor_degree=degree,
                    )

        candidates: list[SimilarWorkCandidate] = []
        for (method, candidate_pmid), (
            score,
            shared_count,
            anchor,
            evidence,
            anchor_degree,
        ) in best_rows.items():
            anchor_pmids = sorted(anchors_by_key[(method, candidate_pmid)])
            candidates.append(
                SimilarWorkCandidate(
                    side=side,
                    anchor_pmid=anchor,
                    anchor_pmids=anchor_pmids,
                    candidate_pmid=candidate_pmid,
                    method=method,  # type: ignore[arg-type]
                    score=round(score, 6),
                    shared_neighbor_count=shared_count,
                    shared_neighbors=evidence,
                    component_scores={
                        "overlap": round(score, 6),
                        "raw_shared": float(shared_count),
                        "anchor_neighbor_count": float(anchor_degree),
                        "supporting_anchors": float(len(anchor_pmids)),
                    },
                )
            )
        candidates.sort(
            key=lambda item: (
                -item.score,
                -item.shared_neighbor_count,
                _METHOD_PRIORITY[item.method],
                item.candidate_pmid,
                item.anchor_pmid,
            )
        )
        if len(candidates) > constraints.max_candidates_per_side:
            reasons.add("max_candidates_per_side")
            candidates = candidates[: constraints.max_candidates_per_side]
        for rank, candidate in enumerate(candidates, start=1):
            candidate.rank = rank
        sorted_edges = [edges[key] for key in sorted(edges)]
        truncation_reasons = sorted(reasons)
        return SimilarWorkResult(
            side=side,
            anchors=cleaned_anchors,
            candidates=candidates,
            edges=sorted_edges,
            queried_pmids=sorted(queried_pmids),
            lookups=lookups,
            raw_records=raw_records,
            skipped_no_pmid=skipped_no_pmid,
            filtered_by_date_bounds=filtered_by_date_bounds,
            errors=sorted(errors),
            truncation_reasons=truncation_reasons,
            truncated=bool(truncation_reasons),
        )

    def find_embeddings(
        self,
        anchor_texts: Mapping[str, str],
        candidate_texts: Mapping[str, str],
        *,
        constraints: SimilarWorkConstraints,
        side: SideLabel | None = None,
    ) -> SimilarWorkResult:
        anchors = sorted(
            {pmid for pmid in (_normalize_pmid(anchor) for anchor in anchor_texts) if pmid}
        )
        embed_fn = self._embed_fn
        embedding_service = self._embedding_service
        embedding_available = embed_fn is not None or (
            embedding_service is not None and embedding_service.available
        )
        if (
            "embedding" not in constraints.methods
            or not embedding_available
            or not anchors
            or not candidate_texts
        ):
            return SimilarWorkResult(side=side, anchors=anchors)
        anchor_set = set(anchors)
        normalized_anchor_texts = {
            anchor: anchor_texts[anchor]
            for anchor in anchors
            if anchor in anchor_texts and anchor_texts[anchor].strip()
        }
        candidate_map: dict[str, str] = {}
        for raw_pmid, text in sorted(candidate_texts.items()):
            pmid = _normalize_pmid(raw_pmid)
            if pmid is None or pmid in anchor_set or pmid in candidate_map:
                continue
            if text.strip():
                candidate_map[pmid] = text
        if not normalized_anchor_texts or not candidate_map:
            return SimilarWorkResult(side=side, anchors=anchors)

        vectors: dict[str, list[float]] = {}
        errors: list[str] = []
        if embedding_service is not None and embedding_service.available:
            targets: list[EmbeddingTarget] = []
            for pmid, text in sorted(normalized_anchor_texts.items()):
                targets.append(EmbeddingTarget(target_kind="paper", target_id=pmid, text=text))
            for pmid, text in sorted(candidate_map.items()):
                targets.append(EmbeddingTarget(target_kind="paper", target_id=pmid, text=text))
            lookup = embedding_service.embed_targets(targets)
            errors.extend(lookup.errors)
            for (target_kind, target_id), vector in lookup.vectors.items():
                if target_kind == "paper":
                    vectors[target_id] = vector
        elif embed_fn is not None:
            all_texts: list[str] = []
            keys: list[str] = []
            for pmid, text in sorted(normalized_anchor_texts.items()):
                keys.append(f"a:{pmid}")
                all_texts.append(text)
            for pmid, text in sorted(candidate_map.items()):
                keys.append(f"c:{pmid}")
                all_texts.append(text)
            try:
                for start in range(0, len(all_texts), constraints.embedding_batch_size):
                    batch = all_texts[start : start + constraints.embedding_batch_size]
                    batch_vectors = list(embed_fn(batch))
                    if len(batch_vectors) != len(batch):
                        raise ValueError(
                            "embedding provider returned a mismatched number of vectors"
                        )
                    for offset, raw_vector in enumerate(batch_vectors):
                        vector_list = [float(value) for value in raw_vector]
                        if not vector_list:
                            raise ValueError("embedding provider returned an empty vector")
                        vectors[keys[start + offset][2:]] = vector_list
            except Exception as exc:
                return SimilarWorkResult(
                    side=side,
                    anchors=anchors,
                    errors=[f"embedding:{exc}"],
                    truncation_reasons=[],
                    truncated=False,
                )

        if not vectors:
            return SimilarWorkResult(
                side=side,
                anchors=anchors,
                errors=errors or ["embedding:unavailable"],
                truncation_reasons=[],
                truncated=False,
            )
        candidate_dim = len(next(iter(vectors.values())))
        if any(len(vector) != candidate_dim for vector in vectors.values()):
            return SimilarWorkResult(
                side=side,
                anchors=anchors,
                errors=sorted(set([*errors, "embedding:inconsistent vector dimensions"])),
            )

        best_rows: dict[str, tuple[float, str]] = {}
        anchors_by_candidate: dict[str, set[str]] = defaultdict(set)
        for anchor in sorted(normalized_anchor_texts):
            anchor_vector = vectors.get(anchor)
            if anchor_vector is None:
                continue
            for candidate_pmid in sorted(candidate_map):
                candidate_vector = vectors.get(candidate_pmid)
                if candidate_vector is None:
                    continue
                score = max(0.0, cosine_similarity(anchor_vector, candidate_vector))
                if score < constraints.min_similarity_score:
                    continue
                anchors_by_candidate[candidate_pmid].add(anchor)
                existing = best_rows.get(candidate_pmid)
                if (
                    existing is None
                    or score > existing[0]
                    or (score == existing[0] and anchor < existing[1])
                ):
                    best_rows[candidate_pmid] = (round(score, 6), anchor)

        candidates = [
            SimilarWorkCandidate(
                side=side,
                anchor_pmid=anchor,
                anchor_pmids=sorted(anchors_by_candidate[candidate_pmid]),
                candidate_pmid=candidate_pmid,
                method="embedding",
                score=score,
                shared_neighbor_count=0,
                shared_neighbors=[],
                component_scores={
                    "cosine": score,
                    "supporting_anchors": float(len(anchors_by_candidate[candidate_pmid])),
                },
            )
            for candidate_pmid, (score, anchor) in best_rows.items()
        ]
        candidates.sort(
            key=lambda item: (
                -item.score,
                item.candidate_pmid,
                item.anchor_pmid,
            )
        )
        reasons: set[str] = set()
        if len(candidates) > constraints.max_candidates_per_side:
            reasons.add("max_candidates_per_side")
            candidates = candidates[: constraints.max_candidates_per_side]
        for rank, candidate in enumerate(candidates, start=1):
            candidate.rank = rank
        truncation_reasons = sorted(reasons)
        return SimilarWorkResult(
            side=side,
            anchors=anchors,
            candidates=candidates,
            errors=sorted(set(errors)),
            embedding_used=True,
            truncation_reasons=truncation_reasons,
            truncated=bool(truncation_reasons),
        )

    def find(
        self,
        anchors: Sequence[str],
        *,
        constraints: SimilarWorkConstraints,
        side: SideLabel | None = None,
        year_allowed: Callable[[int | None], bool] | None = None,
        anchor_texts: Mapping[str, str] | None = None,
        candidate_texts: Mapping[str, str] | None = None,
    ) -> SimilarWorkResult:
        """Run citation methods and optional embedding similarity in one result."""
        citation = self.find_citation(
            anchors,
            constraints=constraints,
            side=side,
            year_allowed=year_allowed,
        )
        if (
            "embedding" not in constraints.methods
            or anchor_texts is None
            or candidate_texts is None
        ):
            return citation
        embedded = self.find_embeddings(
            anchor_texts,
            candidate_texts,
            constraints=constraints,
            side=side,
        )
        combined_candidates = [*citation.candidates, *embedded.candidates]
        combined_candidates.sort(
            key=lambda item: (
                -item.score,
                -item.shared_neighbor_count,
                _METHOD_PRIORITY[item.method],
                item.candidate_pmid,
                item.anchor_pmid,
            )
        )
        reasons = set(citation.truncation_reasons) | set(embedded.truncation_reasons)
        if len(combined_candidates) > constraints.max_candidates_per_side:
            reasons.add("max_candidates_per_side")
            combined_candidates = combined_candidates[: constraints.max_candidates_per_side]
        for rank, candidate in enumerate(combined_candidates, start=1):
            candidate.rank = rank
        truncation_reasons = sorted(reasons)
        return SimilarWorkResult(
            side=side,
            anchors=citation.anchors,
            candidates=combined_candidates,
            edges=citation.edges,
            queried_pmids=citation.queried_pmids,
            lookups=citation.lookups,
            raw_records=citation.raw_records,
            skipped_no_pmid=citation.skipped_no_pmid,
            filtered_by_date_bounds=citation.filtered_by_date_bounds,
            errors=sorted([*citation.errors, *embedded.errors]),
            truncation_reasons=truncation_reasons,
            truncated=bool(truncation_reasons),
            embedding_used=embedded.embedding_used,
        )


def fuse_similar_candidates(
    candidates: Sequence[SimilarWorkCandidate],
    *,
    constraints: SimilarWorkConstraints,
    max_candidates: int | None = None,
) -> list[FusedSimilarWorkCandidate]:
    """Fuse method-level similarity rows into deterministic candidate-level scores."""
    grouped: dict[tuple[SideLabel | None, str], list[SimilarWorkCandidate]] = defaultdict(list)
    for candidate in candidates:
        grouped[(candidate.side, candidate.candidate_pmid)].append(candidate)

    fused: list[FusedSimilarWorkCandidate] = []
    for (side, candidate_pmid), rows in grouped.items():
        best_by_method: dict[SimilarWorkMethod, SimilarWorkCandidate] = {}
        for row in rows:
            existing = best_by_method.get(row.method)
            if (
                existing is None
                or row.score > existing.score
                or (row.score == existing.score and row.anchor_pmid < existing.anchor_pmid)
            ):
                best_by_method[row.method] = row
        weighted_score = sum(
            _method_weight(method, constraints) * row.score
            for method, row in best_by_method.items()
        )
        if weighted_score <= 0.0:
            continue
        ordered_methods: list[SimilarWorkMethod] = sorted(
            best_by_method,
            key=lambda method: (_METHOD_PRIORITY[method], method),
        )
        contributing_methods = [
            method for method in ordered_methods if _method_weight(method, constraints) > 0
        ]
        if not contributing_methods:
            continue
        best_row = max(
            best_by_method.values(),
            key=lambda row: (
                _method_weight(row.method, constraints) * row.score,
                row.score,
                -_METHOD_PRIORITY[row.method],
            ),
        )
        anchor_set: set[str] = set()
        neighbor_union: set[str] = set()
        component_scores: dict[str, float] = {}
        for method in contributing_methods:
            row = best_by_method[method]
            anchor_set.update(row.anchor_pmids or [row.anchor_pmid])
            neighbor_union.update(row.shared_neighbors)
            component_scores[method] = round(row.score, 6)
        shared_neighbors = sorted(neighbor_union)[: constraints.max_evidence_neighbors]
        fused.append(
            FusedSimilarWorkCandidate(
                side=side,
                candidate_pmid=candidate_pmid,
                score=round(weighted_score, 6),
                anchor_pmid=best_row.anchor_pmid,
                anchor_pmids=sorted(anchor_set),
                methods=contributing_methods,
                component_scores=component_scores,
                shared_neighbor_count=sum(
                    row.shared_neighbor_count for row in best_by_method.values()
                ),
                shared_neighbors=shared_neighbors,
            )
        )
    fused.sort(
        key=lambda item: (
            -item.score,
            -item.shared_neighbor_count,
            _METHOD_PRIORITY[item.methods[0]] if item.methods else 99,
            item.candidate_pmid,
            item.side or "",
        )
    )
    if max_candidates is not None:
        return fused[:max_candidates]
    return fused
