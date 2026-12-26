"""Bounded community-aware bridge path search, scoring, and path models."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from synapse.core.communities import Community
from synapse.core.universal_graph import UniversalGraph

BRIDGE_PATH_VERSION = "bridge-path-v1"
PathKind = Literal["direct", "multi_hop"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BridgePathConstraints(_StrictModel):
    """Bounds and score weights for deterministic bridge-path discovery."""

    max_hops: int = Field(default=3, ge=1, le=6)
    max_paths: int = Field(default=50, ge=1, le=1000)
    max_paths_per_source: int = Field(default=5, ge=1, le=100)
    max_frontier: int = Field(default=200, ge=1, le=5000)
    max_nodes: int = Field(default=300, ge=1, le=5000)
    max_edges: int = Field(default=2000, ge=1, le=20000)
    min_edge_weight: float = Field(default=0.0, ge=0.0)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    edge_support_weight: float = Field(default=0.35, ge=0.0)
    evidence_weight: float = Field(default=0.20, ge=0.0)
    community_weight: float = Field(default=0.20, ge=0.0)
    specificity_weight: float = Field(default=0.15, ge=0.0)
    brevity_weight: float = Field(default=0.10, ge=0.0)

    @model_validator(mode="after")
    def _validate_weights(self) -> BridgePathConstraints:
        total = (
            self.edge_support_weight
            + self.evidence_weight
            + self.community_weight
            + self.specificity_weight
            + self.brevity_weight
        )
        if total <= 0.0:
            raise ValueError("bridge path scoring weights must sum to a positive value")
        return self


class BridgePathStep(_StrictModel):
    """One traversed graph edge in a bridge path."""

    source: str
    target: str
    kind: str
    weight: float
    evidence: list[str] = Field(default_factory=list)


class BridgePath(_StrictModel):
    """A scored path across graph nodes/communities with supporting evidence."""

    path_hash: str
    path_kind: PathKind = "direct"
    rank: int = 0
    nodes: list[str] = Field(min_length=2)
    labels: list[str] = Field(default_factory=list)
    community_ids: list[str] = Field(default_factory=list)
    crosses_communities: bool = False
    hops: int = Field(ge=1)
    score: float = Field(ge=0.0, le=1.0)
    score_components: dict[str, float] = Field(default_factory=dict)
    source_anchors: list[str] = Field(default_factory=list)
    target_anchors: list[str] = Field(default_factory=list)
    steps: list[BridgePathStep] = Field(default_factory=list)
    supporting_pmids: list[str] = Field(default_factory=list)
    supporting_documents: list[str] = Field(default_factory=list)
    supporting_claims: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class BridgePathSearchResult:
    """Bounded path search outcome including communities and truncation flags."""

    paths: list[BridgePath] = field(default_factory=list)
    communities: list[Community] = field(default_factory=list)
    community_by_node: dict[str, str] = field(default_factory=dict)
    truncated: bool = False
    truncation_reasons: list[str] = field(default_factory=list)
    candidates_evaluated: int = 0


def compute_bridge_path_hash(nodes: Sequence[str]) -> str:
    payload = {"path_kind": "bridge_path", "nodes": list(nodes)}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _as_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, Sequence) and not isinstance(value, bytes):
        return sorted({str(item) for item in value if item is not None and str(item)})
    return [str(value)] if str(value) else []


def _edge_support_lists(
    attributes: Mapping[str, Any],
    *,
    fallback_evidence: bool = True,
) -> dict[str, list[str]]:
    pmids = _as_string_list(
        attributes.get("supporting_pmids") or attributes.get("pmids") or attributes.get("pmid")
    )
    documents = _as_string_list(
        attributes.get("supporting_documents")
        or attributes.get("documents")
        or attributes.get("document_ids")
        or attributes.get("document_id")
    )
    claims = _as_string_list(
        attributes.get("supporting_claims")
        or attributes.get("claim_keys")
        or attributes.get("claim_key")
    )
    evidence = _as_string_list(attributes.get("evidence"))
    if fallback_evidence and not evidence:
        evidence = sorted({*pmids, *documents, *claims})
    return {
        "pmids": pmids,
        "documents": documents,
        "claims": claims,
        "evidence": evidence,
    }


def _score_path(
    universal: UniversalGraph,
    nodes: Sequence[str],
    steps: Sequence[tuple[str, str, str, float, Mapping[str, Any]]],
    constraints: BridgePathConstraints,
) -> tuple[float, dict[str, float], list[str], bool]:
    step_weights = [max(0.0, float(step[3])) for step in steps]
    edge_support = (
        min(1.0, sum(min(1.0, weight) for weight in step_weights) / len(step_weights))
        if step_weights
        else 0.0
    )
    evidence_steps = sum(1 for step in steps if _edge_support_lists(step[4]).get("evidence"))
    evidence_coverage = evidence_steps / len(steps) if steps else 0.0
    community_ids = [universal.community_by_node.get(node, "") for node in nodes]
    distinct_communities = {community_id for community_id in community_ids if community_id}
    community_score = (
        min(1.0, (len(distinct_communities) - 1) / max(1, len(nodes) - 1))
        if distinct_communities
        else 0.0
    )
    specificity_scores: list[float] = []
    for node in nodes:
        degree = universal.graph.degree(node) if universal.has_node(node) else 0
        specificity_scores.append(1.0 / (1.0 + math.log1p(degree)))
    specificity = sum(specificity_scores) / len(specificity_scores) if specificity_scores else 0.0
    brevity = max(0.0, min(1.0, 1.0 - (len(steps) - 1) / max(1, constraints.max_hops)))
    total_weight = (
        constraints.edge_support_weight
        + constraints.evidence_weight
        + constraints.community_weight
        + constraints.specificity_weight
        + constraints.brevity_weight
    )
    components = {
        "edge_support": round(edge_support, 6),
        "evidence_coverage": round(evidence_coverage, 6),
        "community_crossing": round(community_score, 6),
        "specificity": round(specificity, 6),
        "brevity": round(brevity, 6),
        "distinct_communities": float(len(distinct_communities)),
    }
    score = (
        constraints.edge_support_weight * edge_support
        + constraints.evidence_weight * evidence_coverage
        + constraints.community_weight * community_score
        + constraints.specificity_weight * specificity
        + constraints.brevity_weight * brevity
    ) / total_weight
    return (
        round(max(0.0, min(1.0, score)), 6),
        components,
        community_ids,
        len(distinct_communities) > 1,
    )


def find_bridge_paths(
    universal: UniversalGraph,
    *,
    source_nodes: Sequence[str],
    target_nodes: Sequence[str],
    constraints: BridgePathConstraints | None = None,
    symmetric: bool = False,
    community_prefix: str = "C",
) -> BridgePathSearchResult:
    """Search bounded simple paths between source and target anchors."""
    resolved = constraints or BridgePathConstraints()
    if not universal.communities and universal.graph.number_of_nodes() > 0:
        universal.detect_communities(prefix=community_prefix)
    communities = list(universal.communities)
    community_by_node = dict(universal.community_by_node)
    sources = sorted({node for node in source_nodes if universal.has_node(node)})
    targets = sorted({node for node in target_nodes if universal.has_node(node)})
    target_set = set(targets)
    if not sources or not targets or universal.graph.number_of_edges() == 0:
        return BridgePathSearchResult(
            paths=[],
            communities=communities,
            community_by_node=community_by_node,
        )

    reasons: set[str] = set()
    truncated = False
    stop_search = False
    candidate_limit = max(resolved.max_paths * 10, 100)
    candidates: list[
        tuple[str, str, tuple[str, ...], tuple[tuple[str, str, str, float, Mapping[str, Any]], ...]]
    ] = []
    search_nodes: set[str] = set(sources)
    edges_scanned = 0
    for source in sources:
        frontier: list[
            tuple[
                str,
                tuple[str, ...],
                tuple[tuple[str, str, str, float, Mapping[str, Any]], ...],
            ]
        ] = [(source, (source,), ())]
        for depth in range(1, resolved.max_hops + 1):
            next_frontier: list[
                tuple[
                    str,
                    tuple[str, ...],
                    tuple[tuple[str, str, str, float, Mapping[str, Any]], ...],
                ]
            ] = []
            for current, nodes, steps in frontier:
                for neighbor in sorted(str(node) for node in universal.graph.neighbors(current)):
                    edges_scanned += 1
                    if edges_scanned > resolved.max_edges:
                        reasons.add("max_edges")
                        truncated = True
                        stop_search = True
                        break
                    if neighbor in nodes:
                        continue
                    if neighbor not in search_nodes:
                        if len(search_nodes) >= resolved.max_nodes:
                            reasons.add("max_nodes")
                            truncated = True
                            stop_search = True
                            break
                        search_nodes.add(neighbor)
                    edge_data = dict(universal.graph[current][neighbor])
                    try:
                        edge_weight = float(edge_data.get("weight", 1.0))
                    except (TypeError, ValueError):
                        edge_weight = 0.0
                    if edge_weight < resolved.min_edge_weight:
                        continue
                    next_nodes = (*nodes, neighbor)
                    next_steps = (
                        *steps,
                        (
                            current,
                            neighbor,
                            str(edge_data.get("kind", "edge")),
                            edge_weight,
                            edge_data,
                        ),
                    )
                    if neighbor in target_set:
                        candidates.append((source, neighbor, next_nodes, next_steps))
                        if len(candidates) >= candidate_limit:
                            reasons.add("max_candidates")
                            truncated = True
                            stop_search = True
                            break
                        continue
                    if depth < resolved.max_hops:
                        next_frontier.append((neighbor, next_nodes, next_steps))
                if stop_search:
                    break
            if stop_search:
                break
            if len(next_frontier) > resolved.max_frontier:
                reasons.add("max_frontier")
                truncated = True
                next_frontier.sort(
                    key=lambda item: (
                        -sum(step[3] for step in item[2]) / max(1, len(item[2])),
                        item[1],
                    )
                )
                next_frontier = next_frontier[: resolved.max_frontier]
            frontier = next_frontier
            if not frontier:
                break
        if stop_search:
            break

    scored_paths: list[BridgePath] = []
    seen_keys: set[tuple[str, ...]] = set()
    for source, target, nodes, steps in candidates:
        candidate_key = min(nodes, tuple(reversed(nodes))) if symmetric else nodes
        if candidate_key in seen_keys:
            continue
        score, components, community_ids, crosses = _score_path(
            universal,
            nodes,
            steps,
            resolved,
        )
        if score < resolved.min_score:
            continue
        path_hash = compute_bridge_path_hash(candidate_key)
        seen_keys.add(candidate_key)
        supporting_pmids: set[str] = set()
        supporting_documents: set[str] = set()
        supporting_claims: set[str] = set()
        supporting_evidence: set[str] = set()
        path_steps: list[BridgePathStep] = []
        for step_source, step_target, edge_kind, edge_weight, step_data in steps:
            lists = _edge_support_lists(step_data, fallback_evidence=False)
            supporting_pmids.update(lists["pmids"])
            supporting_documents.update(lists["documents"])
            supporting_claims.update(lists["claims"])
            supporting_evidence.update(lists["evidence"])
            path_steps.append(
                BridgePathStep(
                    source=step_source,
                    target=step_target,
                    kind=edge_kind,
                    weight=round(edge_weight, 6),
                    evidence=lists["evidence"],
                )
            )
        for node in nodes:
            node_data: Mapping[str, Any] = universal.graph.nodes.get(node, {})
            node_lists = _edge_support_lists(node_data, fallback_evidence=False)
            supporting_pmids.update(node_lists["pmids"])
            supporting_documents.update(node_lists["documents"])
            supporting_claims.update(node_lists["claims"])
            supporting_evidence.update(node_lists["evidence"])
        scored_paths.append(
            BridgePath(
                path_hash=path_hash,
                path_kind="direct" if len(steps) == 1 else "multi_hop",
                nodes=list(nodes),
                labels=[universal.node_label(node) for node in nodes],
                community_ids=list(community_ids),
                crosses_communities=crosses,
                hops=len(steps),
                score=score,
                score_components=components,
                source_anchors=[source],
                target_anchors=[target],
                steps=path_steps,
                supporting_pmids=sorted(supporting_pmids),
                supporting_documents=sorted(supporting_documents),
                supporting_claims=sorted(supporting_claims),
                supporting_evidence=sorted(supporting_evidence),
            )
        )

    scored_paths.sort(
        key=lambda path: (
            -path.score,
            path.hops,
            path.nodes,
            path.target_anchors,
        )
    )
    selected: list[BridgePath] = []
    per_source: Counter[str] = Counter()
    for path in scored_paths:
        if len(selected) >= resolved.max_paths:
            reasons.add("max_paths")
            truncated = True
            break
        source_anchor = path.source_anchors[0] if path.source_anchors else path.nodes[0]
        if per_source[source_anchor] >= resolved.max_paths_per_source:
            reasons.add("max_paths_per_source")
            truncated = True
            continue
        per_source[source_anchor] += 1
        selected.append(path.model_copy(update={"rank": len(selected) + 1}))
    return BridgePathSearchResult(
        paths=selected,
        communities=communities,
        community_by_node=community_by_node,
        truncated=truncated,
        truncation_reasons=sorted(reasons),
        candidates_evaluated=len(candidates),
    )
