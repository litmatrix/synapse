"""Deterministic community detection shared by discovery and graph views."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import networkx as nx
from pydantic import BaseModel, Field


class Community(BaseModel):
    """One deterministic graph community."""

    id: str
    label: str
    members: list[str] = Field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.members)


def _sorted_nodes(graph: nx.Graph[Any], node_ids: Sequence[str] | None) -> list[str]:
    if node_ids is None:
        return sorted(str(node) for node in graph.nodes())
    return sorted({str(node) for node in node_ids if graph.has_node(node)})


def connected_component_groups(
    graph: nx.Graph[Any],
    *,
    node_ids: Sequence[str] | None = None,
) -> list[list[str]]:
    """Return deterministic connected-component groups."""
    nodes = _sorted_nodes(graph, node_ids)
    if not nodes:
        return []
    view = graph.subgraph(nodes)
    groups = [
        sorted(str(node) for node in component) for component in nx.connected_components(view)
    ]
    return sorted(groups, key=lambda group: (-len(group), group[0]))


def greedy_community_groups(
    graph: nx.Graph[Any],
    *,
    node_ids: Sequence[str] | None = None,
    weight: str = "weight",
) -> list[list[str]]:
    """Return deterministic greedy-modularity groups, or [] for edgeless graphs."""
    nodes = _sorted_nodes(graph, node_ids)
    if not nodes:
        return []
    node_set = set(nodes)
    subgraph: nx.Graph[Any] = nx.Graph()
    subgraph.add_nodes_from(nodes)
    edges = sorted(
        (
            (str(source), str(target), data)
            for source, target, data in graph.edges(data=True)
            if str(source) in node_set and str(target) in node_set and str(source) != str(target)
        ),
        key=lambda item: (item[0], item[1]),
    )
    for source, target, data in edges:
        edge_weight = data.get(weight, 1.0)
        try:
            numeric_weight = float(edge_weight)
        except (TypeError, ValueError):
            numeric_weight = 1.0
        if numeric_weight <= 0.0:
            continue
        existing = float(subgraph.get_edge_data(source, target, {}).get("weight", 0.0))
        subgraph.add_edge(source, target, weight=existing + numeric_weight)
    if subgraph.number_of_edges() == 0:
        return []
    raw_groups = nx.algorithms.community.greedy_modularity_communities(
        subgraph,
        weight="weight",
    )
    groups = [sorted(str(node) for node in group) for group in raw_groups]
    assigned = {node for group in groups for node in group}
    for node in nodes:
        if node not in assigned:
            groups.append([node])
    return groups


def assign_community_ids(
    groups: Sequence[Sequence[str]],
    *,
    prefix: str = "C",
) -> tuple[list[Community], dict[str, str]]:
    """Assign stable sorted community IDs and return groups plus node mapping."""
    cleaned = [sorted({str(node) for node in group}) for group in groups if group]
    if not cleaned:
        return [], {}
    ordered = sorted(cleaned, key=lambda group: (-len(group), group[0]))
    communities: list[Community] = []
    membership: dict[str, str] = {}
    for index, members in enumerate(ordered, start=1):
        community_id = f"{prefix}{index:02d}"
        communities.append(
            Community(
                id=community_id,
                label=f"Community {community_id}",
                members=members,
            )
        )
        for member in members:
            membership[member] = community_id
    return communities, membership


def detect_communities(
    graph: nx.Graph[Any],
    *,
    node_ids: Sequence[str] | None = None,
    weight: str = "weight",
    prefix: str = "C",
    fallback_components: bool = True,
) -> tuple[list[Community], dict[str, str]]:
    """Detect greedy-modularity communities with optional component fallback."""
    groups = greedy_community_groups(graph, node_ids=node_ids, weight=weight)
    if not groups and fallback_components:
        groups = connected_component_groups(graph, node_ids=node_ids)
    return assign_community_ids(groups, prefix=prefix)
