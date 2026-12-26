"""Tests for the shared universal graph abstraction."""

from __future__ import annotations

import networkx as nx

from synapse.core.universal_graph import UNIVERSAL_GRAPH_VERSION, UniversalGraph


def test_universal_graph_merges_nodes_edges_and_support() -> None:
    universal = UniversalGraph()

    universal.add_node("a", kind="entity", label="Entity A", supporting_pmids=["1"])
    universal.add_node("a", kind="entity", supporting_pmids=["2"], evidence=["quote"])
    universal.add_node("b", kind="concept", label="Concept B")
    universal.add_edge(
        "a",
        "b",
        kind="co_mention",
        weight=1.5,
        supporting_pmids=["1"],
        evidence=["edge quote"],
    )
    universal.add_edge(
        "b",
        "a",
        kind="claim",
        weight=2.0,
        supporting_pmids=["2"],
        evidence=["later quote"],
        claim_count=1,
    )
    universal.add_edge("a", "a", kind="invalid")

    assert universal.version == UNIVERSAL_GRAPH_VERSION
    assert universal.graph.nodes["a"]["label"] == "Entity A"
    assert universal.graph.nodes["a"]["supporting_pmids"] == ["1", "2"]
    edge = universal.graph["a"]["b"]
    assert edge["kind"] == "co_mention"
    assert edge["weight"] == 3.5
    assert edge["supporting_pmids"] == ["1", "2"]
    assert edge["evidence"] == ["edge quote", "later quote"]
    assert edge["claim_count"] == 1.0
    assert universal.graph.number_of_edges() == 1


def test_universal_graph_detects_communities_and_summarizes() -> None:
    source = nx.Graph()
    source.add_weighted_edges_from(
        [
            ("a", "b", 1.0),
            ("b", "c", 1.0),
            ("a", "c", 1.0),
            ("d", "e", 1.0),
        ]
    )
    universal = UniversalGraph.from_networkx(source)
    source.add_edge("x", "y")

    assert not universal.graph.has_edge("x", "y")
    communities, mapping = universal.detect_communities()
    assert [community.members for community in communities] == [["a", "b", "c"], ["d", "e"]]
    assert mapping["a"] == "C01"
    assert universal.graph.nodes["a"]["community_id"] == "C01"
    summary = universal.summary()
    assert summary.node_count == 5
    assert summary.edge_count == 4
    assert summary.community_count == 2
    assert summary.node_kinds == {"unknown": 5}
    assert summary.edge_kinds == {"unknown": 4}


def test_universal_graph_auto_creates_nodes_for_edges_and_labels() -> None:
    universal = UniversalGraph()
    universal.add_node("concept:coolant", kind="concept", label="Coolant Flow")
    universal.add_edge("concept:coolant", "document:1", kind="document_concept", weight=2.0)

    assert universal.has_node("document:1")
    assert universal.graph.nodes["document:1"]["kind"] == "unknown"
    assert universal.node_label("concept:coolant") == "Coolant Flow"
    assert universal.node_label("document:1") == "document:1"
    assert universal.node_label("missing") == "missing"
