"""Shared universal graph abstraction over concepts, documents, claims, and papers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import networkx as nx
from pydantic import BaseModel, Field

from synapse.core.communities import Community, detect_communities

UNIVERSAL_GRAPH_VERSION = "universal-graph-v1"
_MERGE_LIST_KEYS = frozenset(
    {"evidence", "supporting_pmids", "supporting_documents", "supporting_claims", "claim_keys"}
)


class UniversalGraphSummary(BaseModel):
    """Compact counts describing a universal graph."""

    node_count: int
    edge_count: int
    community_count: int
    node_kinds: dict[str, int] = Field(default_factory=dict)
    edge_kinds: dict[str, int] = Field(default_factory=dict)


class UniversalGraph:
    """Thin deterministic wrapper around a NetworkX graph with shared attributes."""

    def __init__(self, *, version: str = UNIVERSAL_GRAPH_VERSION) -> None:
        self.version = version
        self.graph: nx.Graph[Any] = nx.Graph()
        self.communities: list[Community] = []
        self.community_by_node: dict[str, str] = {}

    @classmethod
    def from_networkx(
        cls,
        graph: nx.Graph[Any],
        *,
        version: str = UNIVERSAL_GRAPH_VERSION,
    ) -> UniversalGraph:
        universal = cls(version=version)
        universal.graph = graph.copy()
        return universal

    def has_node(self, node_id: str) -> bool:
        return self.graph.has_node(node_id)

    def add_node(
        self,
        node_id: str,
        *,
        kind: str,
        label: str | None = None,
        **attributes: Any,
    ) -> None:
        existing = self.graph.nodes.get(node_id)
        if existing is not None:
            existing.setdefault("kind", kind)
            if label is not None and not existing.get("label"):
                existing["label"] = label
            for key, value in attributes.items():
                if (
                    key in _MERGE_LIST_KEYS
                    and isinstance(value, Sequence)
                    and not isinstance(value, str | bytes)
                ):
                    current = existing.get(key, [])
                    merged = sorted({str(item) for item in [*current, *value] if str(item)})
                    existing[key] = merged
                elif key.endswith("_count") and isinstance(value, int | float):
                    existing[key] = float(existing.get(key, 0.0)) + float(value)
                else:
                    existing.setdefault(key, value)
            return
        self.graph.add_node(
            node_id,
            kind=kind,
            label=label or node_id,
            **attributes,
        )

    def add_edge(
        self,
        source: str,
        target: str,
        *,
        kind: str,
        weight: float = 1.0,
        **attributes: Any,
    ) -> None:
        if source == target:
            return
        if not self.graph.has_node(source):
            self.add_node(source, kind="unknown")
        if not self.graph.has_node(target):
            self.add_node(target, kind="unknown")
        numeric_weight = max(0.0, float(weight))
        if self.graph.has_edge(source, target):
            existing = self.graph[source][target]
            existing["weight"] = float(existing.get("weight", 0.0)) + numeric_weight
            for key, value in attributes.items():
                if (
                    key in _MERGE_LIST_KEYS
                    and isinstance(value, Sequence)
                    and not isinstance(value, str | bytes)
                ):
                    merged = sorted(
                        {str(item) for item in [*existing.get(key, []), *value] if str(item)}
                    )
                    existing[key] = merged
                elif key.endswith("_count") and isinstance(value, int | float):
                    existing[key] = float(existing.get(key, 0.0)) + float(value)
                elif key not in existing:
                    existing[key] = value
            return
        self.graph.add_edge(
            source,
            target,
            kind=kind,
            weight=numeric_weight,
            **attributes,
        )

    def detect_communities(
        self,
        *,
        prefix: str = "C",
        weight: str = "weight",
        fallback_components: bool = True,
    ) -> tuple[list[Community], dict[str, str]]:
        communities, mapping = detect_communities(
            self.graph,
            weight=weight,
            prefix=prefix,
            fallback_components=fallback_components,
        )
        self.communities = communities
        self.community_by_node = mapping
        for node_id, community_id in mapping.items():
            if self.graph.has_node(node_id):
                self.graph.nodes[node_id]["community_id"] = community_id
        return communities, mapping

    def node_label(self, node_id: str) -> str:
        attributes: Mapping[str, Any] = self.graph.nodes.get(node_id, {})
        return str(attributes.get("label") or attributes.get("name") or node_id)

    def summary(self) -> UniversalGraphSummary:
        node_kinds = Counter(
            str(data.get("kind", "unknown")) for _, data in self.graph.nodes(data=True)
        )
        edge_kinds = Counter(
            str(data.get("kind", "unknown")) for _, _, data in self.graph.edges(data=True)
        )
        return UniversalGraphSummary(
            node_count=self.graph.number_of_nodes(),
            edge_count=self.graph.number_of_edges(),
            community_count=len(self.communities),
            node_kinds=dict(sorted(node_kinds.items())),
            edge_kinds=dict(sorted(edge_kinds.items())),
        )
