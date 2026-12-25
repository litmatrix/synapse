"""Tests for deterministic citation-map graph construction."""

from __future__ import annotations

from synapse.core.citation_map import (
    CITATION_MAP_VERSION,
    MapBridge,
    MapCitationEdge,
    MapPaper,
    build_citation_map,
)


def _papers() -> list[MapPaper]:
    return [
        MapPaper(
            pmid="101",
            title="Paper 101",
            authors=("Ada Lovelace", "Alan Turing"),
            journal="Journal A",
            pub_year=1980,
            doi="10.1000/101",
            side="A",
        ),
        MapPaper(
            pmid="102",
            title="Paper 102",
            authors=("Grace Hopper",),
            journal="Journal A",
            pub_year=1982,
            side="A",
        ),
        MapPaper(
            pmid="201",
            title="Paper 201",
            authors=("Ada Lovelace",),
            journal="Journal C",
            pub_year=1985,
            doi="10.1000/201",
            side="C",
        ),
    ]


def _bridges() -> list[MapBridge]:
    return [
        MapBridge(
            entity_id="MESH:D1",
            name="Bridge One",
            entity_type="DISEASE",
            rank=1,
            score=0.5,
            paper_count_a=1,
            paper_count_c=1,
            novelty_flag=True,
            pmids_a=("101",),
            pmids_c=("201",),
        )
    ]


def test_build_citation_map_counts_authors_bridges_and_metadata() -> None:
    edges = [
        MapCitationEdge(
            citing_pmid="201",
            cited_pmid="101",
            discovered_via="references",
            first_hop=1,
            first_root_pmid="201",
        ),
        MapCitationEdge(
            citing_pmid="201",
            cited_pmid="301",
            discovered_via="references",
            first_hop=1,
            first_root_pmid="201",
            record_metadata={
                "pmid": "301",
                "title": "External Paper",
                "author_string": "Lv Y, Yuan Y.",
                "journal": "External Journal",
                "pub_year": 1979,
                "doi": "10.1000/301",
                "cited_by_count": 7,
            },
        ),
    ]

    view = build_citation_map(
        "run-1",
        papers=_papers(),
        citation_edges=edges,
        bridges=_bridges(),
    )

    assert view.version == CITATION_MAP_VERSION
    assert view.run_id == "run-1"
    assert view.cluster_mode == "citation"
    assert view.has_citation_edges is True
    assert view.paper_count == 4
    assert view.corpus_paper_count == 3
    assert view.citation_edge_count == 2
    assert view.total_citation_edges == 2
    assert view.author_count == 5
    assert view.bridge_count == 1
    assert view.available_years == [1979, 1980, 1982, 1985]
    assert view.year_min == 1979
    assert view.year_max == 1985
    assert view.truncated is False
    assert view.warnings == []

    nodes = {node.id: node for node in view.nodes}
    paper_101 = nodes["paper:101"]
    assert paper_101.kind == "paper"
    assert paper_101.citation_count == 1
    assert paper_101.reference_count == 0
    assert paper_101.bridge_ids == ["MESH:D1"]
    assert paper_101.x == 1980.0

    paper_102 = nodes["paper:102"]
    assert paper_102.citation_count == 0
    assert paper_102.reference_count == 0

    paper_201 = nodes["paper:201"]
    assert paper_201.citation_count == 0
    assert paper_201.reference_count == 2

    paper_301 = nodes["paper:301"]
    assert paper_301.in_corpus is False
    assert paper_301.title == "External Paper"
    assert paper_301.authors == ["Lv Y", "Yuan Y"]
    assert paper_301.year == 1979
    assert paper_301.journal == "External Journal"
    assert paper_301.cited_by_count == 7
    assert paper_301.citation_count == 1
    assert paper_301.x == 1979.0

    ada = nodes["author:ada lovelace"]
    assert ada.kind == "author"
    assert ada.paper_count == 2
    assert ada.paper_ids == ["101", "201"]
    assert ada.cluster_id == paper_101.cluster_id == paper_201.cluster_id

    bridge = nodes["bridge:MESH:D1"]
    assert bridge.kind == "bridge"
    assert bridge.rank == 1
    assert bridge.score == 0.5
    assert bridge.paper_count_a == 1
    assert bridge.paper_count_c == 1
    assert bridge.novelty_flag is True
    assert bridge.paper_ids == ["101", "201"]

    edge_kinds = [(edge.kind, edge.source, edge.target) for edge in view.edges]
    assert ("citation", "paper:201", "paper:101") in edge_kinds
    assert ("citation", "paper:201", "paper:301") in edge_kinds
    assert ("authorship", "paper:101", "author:ada lovelace") in edge_kinds
    assert ("bridge", "paper:101", "bridge:MESH:D1") in edge_kinds
    assert ("bridge", "paper:201", "bridge:MESH:D1") in edge_kinds

    clusters = {cluster.id: cluster for cluster in view.clusters}
    assert len(clusters) == 2
    assert clusters[paper_101.cluster_id or ""].size == 3
    assert clusters[paper_101.cluster_id or ""].top_bridge_id == "MESH:D1"
    assert clusters[paper_101.cluster_id or ""].label == "Cluster 1 · Bridge One"
    assert clusters[paper_102.cluster_id or ""].size == 1

    # The same stored inputs always produce the same IDs, clusters, and coordinates.
    again = build_citation_map(
        "run-1",
        papers=_papers(),
        citation_edges=edges,
        bridges=_bridges(),
    )
    assert again.model_dump() == view.model_dump()


def test_citation_map_filters_year_and_optional_layers() -> None:
    edges = [
        MapCitationEdge(citing_pmid="201", cited_pmid="101", discovered_via="references"),
    ]

    view = build_citation_map(
        "run-1",
        papers=_papers(),
        citation_edges=edges,
        bridges=_bridges(),
        include_authors=False,
        include_bridges=False,
        year_from=1980,
        year_to=1982,
    )

    assert [node.pmid for node in view.nodes if node.kind == "paper"] == ["101", "102"]
    assert view.author_count == 0
    assert view.bridge_count == 0
    assert view.citation_edge_count == 0
    assert view.total_citation_edges == 1
    assert view.has_citation_edges is True
    assert "citation_edges_filtered_out" in view.warnings
    assert not any(edge.kind in {"authorship", "bridge"} for edge in view.edges)


def test_citation_map_unknown_years_are_kept_and_placed_before_axis() -> None:
    papers = [
        MapPaper(pmid="1", title="Known", pub_year=1990, side="A"),
        MapPaper(pmid="2", title="Unknown", pub_year=None, side="C"),
    ]
    view = build_citation_map(
        "run-1",
        papers=papers,
        citation_edges=[],
        include_authors=False,
        include_bridges=False,
    )
    nodes = {node.id: node for node in view.nodes}
    assert nodes["paper:2"].year is None
    assert nodes["paper:2"].x == 1989.0
    assert view.available_years == [1990]
    assert "no_citation_edges_in_run" in view.warnings


def test_citation_map_cluster_modes() -> None:
    edges = [
        MapCitationEdge(citing_pmid="201", cited_pmid="101", discovered_via="references"),
    ]
    bridge_view = build_citation_map(
        "run-1",
        papers=_papers(),
        citation_edges=edges,
        bridges=_bridges(),
        cluster_mode="bridge",
    )
    cluster_by_pmid = {
        node.pmid: node.cluster_id for node in bridge_view.nodes if node.kind == "paper"
    }
    assert cluster_by_pmid["101"] == cluster_by_pmid["201"]
    assert cluster_by_pmid["102"] != cluster_by_pmid["101"]

    author_view = build_citation_map(
        "run-1",
        papers=_papers(),
        citation_edges=edges,
        bridges=_bridges(),
        cluster_mode="author",
    )
    author_cluster_by_pmid = {
        node.pmid: node.cluster_id for node in author_view.nodes if node.kind == "paper"
    }
    assert author_cluster_by_pmid["101"] == author_cluster_by_pmid["201"]
    assert author_cluster_by_pmid["102"] != author_cluster_by_pmid["101"]


def test_citation_map_caps_edges_authors_and_nodes() -> None:
    edges = [
        MapCitationEdge(citing_pmid="201", cited_pmid="101", discovered_via="references"),
        MapCitationEdge(citing_pmid="201", cited_pmid="102", discovered_via="references"),
    ]
    view = build_citation_map(
        "run-1",
        papers=_papers(),
        citation_edges=edges,
        bridges=_bridges(),
        max_edges=1,
        max_authors=1,
    )
    assert view.truncated is True
    assert view.total_citation_edges == 2
    assert view.citation_edge_count == 1
    assert view.author_count == 1
    assert "citation_edges_truncated" in view.warnings
    assert "author_nodes_truncated" in view.warnings

    trimmed = build_citation_map(
        "run-1",
        papers=_papers(),
        citation_edges=edges,
        include_authors=False,
        include_bridges=False,
        max_nodes=2,
    )
    assert trimmed.truncated is True
    assert trimmed.paper_count == 2
    assert "max_nodes_truncated" in trimmed.warnings


def test_citation_map_empty_input_and_citations_metadata_fallback() -> None:
    empty = build_citation_map(
        "run-empty",
        papers=[],
        citation_edges=[],
        bridges=[],
        include_authors=False,
        include_bridges=False,
    )
    assert empty.nodes == []
    assert empty.edges == []
    assert empty.clusters == []
    assert empty.year_min is None
    assert "no_citation_edges_in_run" in empty.warnings

    edge = MapCitationEdge(
        citing_pmid="900",
        cited_pmid="101",
        discovered_via="citations",
        record_metadata={"title": "Citing Paper", "pub_year": 2001},
    )
    view = build_citation_map(
        "run-1",
        papers=[MapPaper(pmid="101", title="Paper 101", pub_year=1980, side="C")],
        citation_edges=[edge],
        include_authors=False,
        include_bridges=False,
    )
    citing = next(node for node in view.nodes if node.pmid == "900")
    assert citing.title == "Citing Paper"
    assert citing.year == 2001
    assert citing.in_corpus is False
    assert citing.reference_count == 1
