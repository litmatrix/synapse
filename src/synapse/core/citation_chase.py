"""Bounded recursive forward/backward citation chasing over Europe PMC."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from synapse.cancellation import CancellationToken, PipelineCancelledError
from synapse.clients.base import SourceError
from synapse.clients.europepmc import EuropePMCClient
from synapse.clients.models import CitationRecord

CITATION_CHASE_VERSION = "citation-chase-v1"
CitationDirection = Literal["references", "citations"]
PathKind = Literal["expansion", "cross_corpus"]
SideLabel = Literal["A", "C"]


def _default_directions() -> frozenset[CitationDirection]:
    return frozenset({"references", "citations"})


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CitationChaseConstraints(BaseModel):
    """Bounded breadth/depth settings for recursive citation chasing."""

    directions: frozenset[CitationDirection] = Field(default_factory=_default_directions)
    max_hops: int = Field(default=1, ge=1, le=3)
    max_results_per_seed: int = Field(default=25, ge=1, le=500)
    max_seeds_per_side: int = Field(default=50, ge=1, le=500)
    max_nodes_per_hop: int = Field(default=50, ge=1, le=500)
    max_nodes_total: int = Field(default=500, ge=1, le=5000)
    max_edges_total: int = Field(default=5000, ge=1, le=50000)
    max_paths_per_target: int = Field(default=2, ge=1, le=10)
    max_paths_total: int = Field(default=1000, ge=1, le=10000)
    max_lookups_total: int = Field(default=500, ge=1, le=10000)
    chase_entity_roots: bool = False
    entity_roots_per_side: int = Field(default=10, ge=1, le=100)


class CitationEdge(_StrictModel):
    """Canonical directed citation edge (citing paper -> cited paper)."""

    citing_pmid: str = Field(min_length=1)
    cited_pmid: str = Field(min_length=1)
    discovered_via: CitationDirection
    queried_pmid: str = Field(min_length=1)
    first_hop: int = Field(ge=1)
    first_root_pmid: str = Field(min_length=1)
    record_metadata: dict[str, Any] = Field(default_factory=dict)


class CitationStep(_StrictModel):
    """One traversal step along a discovery path."""

    from_pmid: str = Field(min_length=1)
    to_pmid: str = Field(min_length=1)
    direction: CitationDirection
    citing_pmid: str = Field(min_length=1)
    cited_pmid: str = Field(min_length=1)


class DiscoveryPath(_StrictModel):
    """Traceable root-to-target path through citation edges."""

    path_kind: PathKind = "expansion"
    side: SideLabel | None = None
    root_pmid: str = Field(min_length=1)
    target_pmid: str = Field(min_length=1)
    depth: int = Field(ge=1)
    nodes: list[str] = Field(min_length=2)
    steps: list[CitationStep] = Field(min_length=1)
    path_hash: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_path(self) -> DiscoveryPath:
        if len(self.nodes) != len(self.steps) + 1:
            raise ValueError("path nodes must contain one more entry than steps")
        if self.nodes[0] != self.root_pmid or self.nodes[-1] != self.target_pmid:
            raise ValueError("path endpoints must match root_pmid and target_pmid")
        if self.depth != len(self.steps):
            raise ValueError("path depth must match number of steps")
        for index, step in enumerate(self.steps):
            if step.from_pmid != self.nodes[index] or step.to_pmid != self.nodes[index + 1]:
                raise ValueError("path step endpoints must match consecutive nodes")
        return self


class CitationChaseResult(_StrictModel):
    """Deterministic result of one bounded citation chase."""

    roots: list[str] = Field(default_factory=list)
    candidates: list[str] = Field(default_factory=list)
    edges: list[CitationEdge] = Field(default_factory=list)
    paths: list[DiscoveryPath] = Field(default_factory=list)
    queried_pmids: list[str] = Field(default_factory=list)
    depth_by_pmid: dict[str, int] = Field(default_factory=dict)
    root_support: dict[str, int] = Field(default_factory=dict)
    parent_counts: dict[str, int] = Field(default_factory=dict)
    hops: int = 0
    source_papers_expanded: int = 0
    raw_records: int = 0
    skipped_no_pmid: int = 0
    skipped_self_edges: int = 0
    filtered_by_date_bounds: int = 0
    lookups: int = 0
    errors: list[str] = Field(default_factory=list)
    truncation_reasons: list[str] = Field(default_factory=list)
    truncated: bool = False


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


def compute_path_hash(
    *,
    path_kind: str,
    side: str | None,
    root_pmid: str,
    nodes: Sequence[str],
    directions: Sequence[str],
) -> str:
    payload = {
        "path_kind": path_kind,
        "side": side,
        "root_pmid": root_pmid,
        "nodes": list(nodes),
        "directions": list(directions),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _record_metadata(record: CitationRecord) -> dict[str, Any]:
    return record.model_dump(exclude_none=True)


@dataclass(frozen=True)
class _PartialPath:
    root: str
    nodes: tuple[str, ...]
    steps: tuple[CitationStep, ...]

    @property
    def directions(self) -> tuple[str, ...]:
        return tuple(step.direction for step in self.steps)


def _to_discovery_path(
    partial: _PartialPath,
    *,
    path_kind: PathKind,
    side: SideLabel | None,
    target: str,
) -> DiscoveryPath:
    return DiscoveryPath(
        path_kind=path_kind,
        side=side,
        root_pmid=partial.root,
        target_pmid=target,
        depth=len(partial.steps),
        nodes=list(partial.nodes),
        steps=list(partial.steps),
        path_hash=compute_path_hash(
            path_kind=path_kind,
            side=side,
            root_pmid=partial.root,
            nodes=partial.nodes,
            directions=partial.directions,
        ),
    )


class CitationChaser:
    """Chase references (backward) and citations (forward) with hard budgets."""

    def __init__(
        self,
        europepmc: EuropePMCClient,
        *,
        cancel_token: CancellationToken | None = None,
    ) -> None:
        self._europepmc = europepmc
        self._cancel_token = cancel_token

    def _check_cancelled(self) -> None:
        if self._cancel_token is not None:
            self._cancel_token.raise_if_cancelled(stage="retrieval")

    def chase(
        self,
        roots: Sequence[str],
        *,
        constraints: CitationChaseConstraints,
        side: SideLabel | None = None,
        year_allowed: Callable[[int | None], bool] | None = None,
    ) -> CitationChaseResult:
        cleaned_roots = sorted(
            {pmid for pmid in (_normalize_pmid(root) for root in roots) if pmid is not None}
        )
        directions = sorted(constraints.directions)
        if not cleaned_roots or not directions:
            return CitationChaseResult(roots=cleaned_roots)

        limit = constraints.max_results_per_seed
        page_size = min(100, limit)
        max_pages = max(1, (limit + page_size - 1) // page_size)
        root_set = set(cleaned_roots)

        edges: dict[tuple[str, str], CitationEdge] = {}
        stored_paths: list[DiscoveryPath] = []
        path_hash_seen: set[str] = set()
        paths_by_node: dict[str, list[_PartialPath]] = {
            root: [_PartialPath(root=root, nodes=(root,), steps=())] for root in cleaned_roots
        }
        path_hashes_by_node: dict[str, set[str]] = {
            root: {self._partial_hash(partial)}
            for root, partials in paths_by_node.items()
            for partial in partials
        }
        root_support_sets: dict[str, set[str]] = {root: {root} for root in cleaned_roots}
        parent_sets: dict[str, set[str]] = defaultdict(set)
        depth_by_pmid: dict[str, int] = {}
        filtered_date_nodes: set[str] = set()
        queried_pmids: set[str] = set()
        expanded_sources: set[str] = set()
        reasons: set[str] = set()
        errors: list[str] = []

        raw_records = 0
        skipped_no_pmid = 0
        skipped_self_edges = 0
        filtered_by_date_bounds = 0
        lookups = 0
        hops_completed = 0
        lookup_budget_exhausted = False
        frontier = list(cleaned_roots)
        visited: set[str] = set()

        for hop in range(1, constraints.max_hops + 1):
            if not frontier or lookup_budget_exhausted:
                break
            self._check_cancelled()
            hops_completed = hop
            next_candidates: set[str] = set()
            for source in sorted(frontier):
                if source in visited:
                    continue
                visited.add(source)
                expanded_sources.add(source)
                source_roots = sorted(root_support_sets.get(source, {source}))
                source_paths = list(paths_by_node.get(source, []))
                source_had_success = False
                source_had_error = False
                source_was_skipped = False

                for direction in directions:
                    self._check_cancelled()
                    if lookups >= constraints.max_lookups_total:
                        reasons.add("max_lookups_total")
                        lookup_budget_exhausted = True
                        source_was_skipped = True
                        break
                    lookups += 1
                    try:
                        if direction == "references":
                            records = self._europepmc.references(
                                source,
                                page_size=page_size,
                                max_pages=max_pages,
                                limit=limit,
                            )
                        else:
                            records = self._europepmc.citations(
                                source,
                                page_size=page_size,
                                max_pages=max_pages,
                                limit=limit,
                            )
                    except PipelineCancelledError:
                        raise
                    except SourceError as exc:
                        source_had_error = True
                        errors.append(f"{direction}:{source}:{exc}")
                        continue
                    source_had_success = True
                    if len(records) >= limit:
                        reasons.add("per_lookup_limit")

                    for record in records[:limit]:
                        raw_records += 1
                        linked_pmid = _normalize_pmid(record.pmid)
                        if linked_pmid is None:
                            skipped_no_pmid += 1
                            continue
                        if linked_pmid == source:
                            skipped_self_edges += 1
                            continue

                        if direction == "references":
                            citing_pmid, cited_pmid = source, linked_pmid
                        else:
                            citing_pmid, cited_pmid = linked_pmid, source
                        edge_key = (citing_pmid, cited_pmid)
                        step = CitationStep(
                            from_pmid=source,
                            to_pmid=linked_pmid,
                            direction=direction,
                            citing_pmid=citing_pmid,
                            cited_pmid=cited_pmid,
                        )

                        if edge_key not in edges:
                            if len(edges) >= constraints.max_edges_total:
                                reasons.add("max_edges_total")
                                continue
                            edges[edge_key] = CitationEdge(
                                citing_pmid=citing_pmid,
                                cited_pmid=cited_pmid,
                                discovered_via=direction,
                                queried_pmid=source,
                                first_hop=hop,
                                first_root_pmid=source_roots[0],
                                record_metadata=_record_metadata(record),
                            )

                        if linked_pmid in root_set:
                            continue

                        record_year = record.pub_year
                        if (
                            year_allowed is not None
                            and record_year is not None
                            and not year_allowed(record_year)
                        ):
                            if linked_pmid not in filtered_date_nodes:
                                filtered_date_nodes.add(linked_pmid)
                                filtered_by_date_bounds += 1
                            continue
                        if linked_pmid in filtered_date_nodes:
                            continue

                        known_candidates = len(
                            [pmid for pmid in root_support_sets if pmid not in root_set]
                        )
                        is_new_candidate = linked_pmid not in root_support_sets
                        if is_new_candidate and known_candidates >= constraints.max_nodes_total:
                            reasons.add("max_nodes_total")
                            continue

                        root_support_sets.setdefault(linked_pmid, set()).update(source_roots)
                        parent_sets[linked_pmid].add(source)
                        if is_new_candidate:
                            depth_by_pmid.setdefault(linked_pmid, hop)
                            next_candidates.add(linked_pmid)
                        else:
                            depth_by_pmid[linked_pmid] = min(
                                depth_by_pmid.get(linked_pmid, hop), hop
                            )

                        existing_node_paths = paths_by_node.setdefault(linked_pmid, [])
                        seen_node_hashes = path_hashes_by_node.setdefault(linked_pmid, set())
                        for partial in source_paths:
                            if len(partial.steps) >= constraints.max_hops:
                                continue
                            child = _PartialPath(
                                root=partial.root,
                                nodes=(*partial.nodes, linked_pmid),
                                steps=(*partial.steps, step),
                            )
                            child_hash = self._partial_hash(child)
                            if child_hash in seen_node_hashes:
                                continue
                            if len(existing_node_paths) >= constraints.max_paths_per_target:
                                reasons.add("max_paths_per_target")
                                continue
                            existing_node_paths.append(child)
                            seen_node_hashes.add(child_hash)
                            discovery_path = _to_discovery_path(
                                child,
                                path_kind="expansion",
                                side=side,
                                target=linked_pmid,
                            )
                            if discovery_path.path_hash in path_hash_seen:
                                continue
                            if len(stored_paths) >= constraints.max_paths_total:
                                reasons.add("max_paths_total")
                                continue
                            path_hash_seen.add(discovery_path.path_hash)
                            stored_paths.append(discovery_path)

                if source_had_success and not source_had_error and not source_was_skipped:
                    queried_pmids.add(source)

            ranked_next = sorted(
                next_candidates,
                key=lambda pmid: (
                    -len(root_support_sets.get(pmid, set())),
                    depth_by_pmid.get(pmid, hop),
                    -len(parent_sets.get(pmid, set())),
                    pmid,
                ),
            )
            if len(ranked_next) > constraints.max_nodes_per_hop:
                reasons.add("max_nodes_per_hop")
            if len(ranked_next) > constraints.max_seeds_per_side:
                reasons.add("max_seeds_per_side")
            frontier_limit = min(
                constraints.max_nodes_per_hop,
                constraints.max_seeds_per_side,
            )
            frontier = ranked_next[:frontier_limit]

        candidate_pmids = [pmid for pmid in root_support_sets if pmid not in root_set]
        candidates = sorted(
            candidate_pmids,
            key=lambda pmid: (
                -len(root_support_sets.get(pmid, set())),
                depth_by_pmid.get(pmid, constraints.max_hops),
                -len(parent_sets.get(pmid, set())),
                pmid,
            ),
        )
        stored_paths.sort(
            key=lambda path: (
                path.path_kind,
                path.side or "",
                path.root_pmid,
                path.target_pmid,
                path.depth,
                path.nodes,
                path.path_hash,
            )
        )
        sorted_edges = [edges[key] for key in sorted(edges)]
        truncation_reasons = sorted(reasons)
        return CitationChaseResult(
            roots=cleaned_roots,
            candidates=candidates,
            edges=sorted_edges,
            paths=stored_paths,
            queried_pmids=sorted(queried_pmids),
            depth_by_pmid={
                pmid: depth_by_pmid[pmid]
                for pmid in sorted(candidate_pmids)
                if pmid in depth_by_pmid
            },
            root_support={pmid: len(root_support_sets[pmid]) for pmid in sorted(candidate_pmids)},
            parent_counts={
                pmid: len(parent_sets.get(pmid, set())) for pmid in sorted(candidate_pmids)
            },
            hops=hops_completed,
            source_papers_expanded=len(expanded_sources),
            raw_records=raw_records,
            skipped_no_pmid=skipped_no_pmid,
            skipped_self_edges=skipped_self_edges,
            filtered_by_date_bounds=filtered_by_date_bounds,
            lookups=lookups,
            errors=sorted(errors),
            truncation_reasons=truncation_reasons,
            truncated=bool(truncation_reasons),
        )

    @staticmethod
    def _partial_hash(partial: _PartialPath) -> str:
        return compute_path_hash(
            path_kind="expansion",
            side=None,
            root_pmid=partial.root,
            nodes=partial.nodes,
            directions=partial.directions,
        )


def find_cross_corpus_paths(
    edges: Sequence[CitationEdge],
    *,
    pmids_a: Sequence[str],
    pmids_c: Sequence[str],
    max_paths: int,
    max_depth: int | None = None,
) -> list[DiscoveryPath]:
    """Find bounded undirected citation paths connecting A papers to C papers."""
    if max_paths <= 0:
        return []
    a_set = {pmid for pmid in pmids_a if pmid}
    c_set = {pmid for pmid in pmids_c if pmid}
    if not a_set or not c_set:
        return []

    adjacency: dict[str, list[tuple[str, CitationDirection, CitationEdge]]] = defaultdict(list)
    for edge in edges:
        adjacency[edge.citing_pmid].append((edge.cited_pmid, "references", edge))
        adjacency[edge.cited_pmid].append((edge.citing_pmid, "citations", edge))
    for links in adjacency.values():
        links.sort(key=lambda item: (item[0], item[1], item[2].citing_pmid, item[2].cited_pmid))

    paths: list[DiscoveryPath] = []
    seen_hashes: set[str] = set()
    for root in sorted(a_set):
        if len(paths) >= max_paths:
            break
        queue: deque[tuple[str, tuple[str, ...], tuple[CitationStep, ...]]] = deque(
            [(root, (root,), ())]
        )
        visited: set[str] = {root}
        while queue and len(paths) < max_paths:
            node, nodes, steps = queue.popleft()
            if max_depth is not None and len(steps) >= max_depth:
                continue
            for next_node, direction, edge in adjacency.get(node, []):
                if next_node in visited:
                    continue
                step = CitationStep(
                    from_pmid=node,
                    to_pmid=next_node,
                    direction=direction,
                    citing_pmid=edge.citing_pmid,
                    cited_pmid=edge.cited_pmid,
                )
                next_nodes = (*nodes, next_node)
                next_steps = (*steps, step)
                if next_node in c_set:
                    path_hash = compute_path_hash(
                        path_kind="cross_corpus",
                        side="A",
                        root_pmid=root,
                        nodes=next_nodes,
                        directions=[item.direction for item in next_steps],
                    )
                    if path_hash in seen_hashes:
                        continue
                    seen_hashes.add(path_hash)
                    paths.append(
                        DiscoveryPath(
                            path_kind="cross_corpus",
                            side="A",
                            root_pmid=root,
                            target_pmid=next_node,
                            depth=len(next_steps),
                            nodes=list(next_nodes),
                            steps=list(next_steps),
                            path_hash=path_hash,
                        )
                    )
                    if len(paths) >= max_paths:
                        break
                    continue
                visited.add(next_node)
                queue.append((next_node, next_nodes, next_steps))
    paths.sort(
        key=lambda path: (
            path.depth,
            path.root_pmid,
            path.target_pmid,
            path.nodes,
            path.path_hash,
        )
    )
    return paths[:max_paths]
