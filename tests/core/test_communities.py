"""Tests for deterministic shared community detection helpers."""

from __future__ import annotations

import networkx as nx

from synapse.core.communities import (
    assign_community_ids,
    connected_component_groups,
    detect_communities,
    greedy_community_groups,
)


def test_detect_communities_finds_deterministic_weighted_groups() -> None:
    graph = nx.Graph()
    graph.add_weighted_edges_from(
        [
            ("a", "b", 1.0),
            ("b", "c", 1.0),
            ("a", "c", 1.0),
            ("d", "e", 1.0),
            ("e", "f", 1.0),
            ("d", "f", 1.0),
            ("c", "d", 0.05),
        ]
    )

    communities, membership = detect_communities(graph)

    assert [community.id for community in communities] == ["C01", "C02"]
    assert [community.members for community in communities] == [
        ["a", "b", "c"],
        ["d", "e", "f"],
    ]
    assert membership == {
        "a": "C01",
        "b": "C01",
        "c": "C01",
        "d": "C02",
        "e": "C02",
        "f": "C02",
    }
    repeated, repeated_membership = detect_communities(graph)
    assert repeated == communities
    assert repeated_membership == membership
    assert communities[0].size == 3
    assert communities[0].label == "Community C01"


def test_communities_fall_back_to_singleton_components_without_edges() -> None:
    graph = nx.Graph()
    graph.add_nodes_from(["c", "a", "b"])

    assert greedy_community_groups(graph) == []
    assert connected_component_groups(graph) == [["a"], ["b"], ["c"]]
    communities, membership = detect_communities(graph)
    assert [(community.id, community.members) for community in communities] == [
        ("C01", ["a"]),
        ("C02", ["b"]),
        ("C03", ["c"]),
    ]
    assert membership == {"a": "C01", "b": "C02", "c": "C03"}


def test_greedy_groups_respect_node_subset_and_assign_ids_are_stable() -> None:
    graph = nx.Graph()
    graph.add_weighted_edges_from([("a", "b", 2.0), ("b", "c", 2.0), ("d", "e", 1.0)])

    groups = greedy_community_groups(graph, node_ids=["c", "b", "a"])
    assert sorted(groups) == [["a", "b", "c"]]

    communities, membership = assign_community_ids([["z"], ["c", "a"]], prefix="G")
    assert [(community.id, community.members) for community in communities] == [
        ("G01", ["a", "c"]),
        ("G02", ["z"]),
    ]
    assert membership == {"a": "G01", "c": "G01", "z": "G02"}
    assert assign_community_ids([]) == ([], {})
