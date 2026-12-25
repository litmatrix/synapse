"""Build deterministic citation-map graphs with time, author, bridge, and cluster data."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import networkx as nx
from pydantic import BaseModel, Field

CITATION_MAP_VERSION = "citation-map-v1"
ClusterMode = Literal["citation", "bridge", "author"]
NodeKind = Literal["paper", "author", "bridge"]
EdgeKind = Literal["citation", "authorship", "bridge"]

_AUTHOR_SPLIT_RE = re.compile(r"[,;]")
_AUTHOR_NODE_PREFIX = "author:"
_BRIDGE_NODE_PREFIX = "bridge:"
_PAPER_NODE_PREFIX = "paper:"
_CO_SUPPORT_PAIR_LIMIT = 30
_AUTHOR_PAIR_LIMIT = 30


@dataclass(frozen=True)
class MapPaper:
    """Paper metadata available for citation-map construction."""

    pmid: str
    title: str
    authors: tuple[str, ...] = ()
    journal: str | None = None
    pub_year: int | None = None
    doi: str | None = None
    side: str | None = None
    in_corpus: bool = True


@dataclass(frozen=True)
class MapCitationEdge:
    """Stored citation edge with optional metadata for a non-corpus endpoint."""

    citing_pmid: str
    cited_pmid: str
    discovered_via: str = "references"
    first_hop: int = 1
    first_root_pmid: str = ""
    record_metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MapBridge:
    """Stored ranked bridge candidate and its supporting paper PMIDs."""

    entity_id: str
    name: str
    entity_type: str = "OTHER"
    rank: int = 0
    score: float = 0.0
    paper_count_a: int = 0
    paper_count_c: int = 0
    novelty_flag: bool = False
    pmids_a: tuple[str, ...] = ()
    pmids_c: tuple[str, ...] = ()


class CitationMapNode(BaseModel):
    """One paper, author, or bridge node in a citation map."""

    id: str
    kind: NodeKind
    label: str
    year: int | None = None
    x: float = 0.0
    y: float = 0.0
    cluster_id: str | None = None
    pmid: str | None = None
    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    journal: str | None = None
    doi: str | None = None
    side: str | None = None
    in_corpus: bool = False
    citation_count: int = 0
    reference_count: int = 0
    cited_by_count: int | None = None
    bridge_ids: list[str] = Field(default_factory=list)
    paper_ids: list[str] = Field(default_factory=list)
    entity_id: str | None = None
    entity_type: str | None = None
    rank: int | None = None
    score: float | None = None
    paper_count_a: int | None = None
    paper_count_c: int | None = None
    novelty_flag: bool | None = None
    paper_count: int | None = None


class CitationMapEdge(BaseModel):
    """One citation, authorship, or bridge-membership edge."""

    id: str
    source: str
    target: str
    kind: EdgeKind
    directed: bool = False
    discovered_via: str | None = None
    first_hop: int | None = None
    first_root_pmid: str | None = None
    weight: float = 1.0
    bridge_id: str | None = None


class CitationMapCluster(BaseModel):
    """Deterministic cluster summary for the visible paper graph."""

    id: str
    label: str
    size: int
    paper_ids: list[str] = Field(default_factory=list)
    min_year: int | None = None
    max_year: int | None = None
    top_bridge_id: str | None = None
    top_bridge_name: str | None = None


class CitationMapView(BaseModel):
    """Run-scoped citation map payload rendered by the dashboard."""

    run_id: str
    version: str = CITATION_MAP_VERSION
    cluster_mode: ClusterMode = "citation"
    nodes: list[CitationMapNode] = Field(default_factory=list)
    edges: list[CitationMapEdge] = Field(default_factory=list)
    clusters: list[CitationMapCluster] = Field(default_factory=list)
    available_years: list[int] = Field(default_factory=list)
    year_min: int | None = None
    year_max: int | None = None
    paper_count: int = 0
    corpus_paper_count: int = 0
    author_count: int = 0
    bridge_count: int = 0
    citation_edge_count: int = 0
    total_citation_edges: int = 0
    has_citation_edges: bool = False
    truncated: bool = False
    warnings: list[str] = Field(default_factory=list)


@dataclass
class _PaperState:
    pmid: str
    title: str
    authors: list[str] = field(default_factory=list)
    journal: str | None = None
    pub_year: int | None = None
    doi: str | None = None
    side: str | None = None
    in_corpus: bool = False
    cited_by_count: int | None = None


def _clean_pmid(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            return None
    return None


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalise_author(raw: str) -> tuple[str, str] | None:
    cleaned = " ".join(raw.replace("\u00a0", " ").strip().rstrip(".").split())
    if not cleaned:
        return None
    return cleaned.casefold(), cleaned


def _parse_author_list(authors: Sequence[str]) -> list[str]:
    parsed: list[str] = []
    seen: set[str] = set()
    for raw in authors:
        normalised = _normalise_author(raw)
        if normalised is None:
            continue
        key, display = normalised
        if key in seen:
            continue
        seen.add(key)
        parsed.append(display)
    return parsed


def _parse_author_string(raw: str | None) -> list[str]:
    if not raw:
        return []
    return _parse_author_list([part for part in _AUTHOR_SPLIT_RE.split(raw) if part.strip()])


def _ensure_paper(paper_states: dict[str, _PaperState], pmid: str) -> _PaperState:
    state = paper_states.get(pmid)
    if state is None:
        state = _PaperState(pmid=pmid, title=pmid)
        paper_states[pmid] = state
    return state


def _merge_paper(state: _PaperState, paper: MapPaper, authors: list[str]) -> None:
    if paper.title and (state.title == state.pmid or not state.title):
        state.title = paper.title
    if authors:
        state.authors = authors
    if paper.journal is not None:
        state.journal = paper.journal
    if paper.pub_year is not None:
        state.pub_year = paper.pub_year
    if paper.doi is not None:
        state.doi = paper.doi
    if paper.side is not None:
        state.side = paper.side
    state.in_corpus = state.in_corpus or paper.in_corpus


def _enrich_from_metadata(state: _PaperState, metadata: Mapping[str, Any]) -> None:
    title = _optional_str(metadata.get("title"))
    if title is not None and (state.title == state.pmid or not state.title):
        state.title = title
    if not state.authors:
        state.authors = _parse_author_string(_optional_str(metadata.get("author_string")))
    if state.journal is None:
        state.journal = _optional_str(metadata.get("journal"))
    if state.pub_year is None:
        state.pub_year = _optional_int(metadata.get("pub_year"))
    if state.doi is None:
        state.doi = _optional_str(metadata.get("doi"))
    if state.cited_by_count is None:
        state.cited_by_count = _optional_int(
            metadata.get("cited_by_count", metadata.get("citedByCount"))
        )


def _metadata_target(
    edge: MapCitationEdge,
    *,
    citing_pmid: str,
    cited_pmid: str,
) -> str:
    metadata_pmid = _clean_pmid(edge.record_metadata.get("pmid"))
    if metadata_pmid is not None and metadata_pmid in {citing_pmid, cited_pmid}:
        return metadata_pmid
    if edge.discovered_via == "citations":
        return citing_pmid
    return cited_pmid


def _dedupe_bridges(bridges: Sequence[MapBridge]) -> list[MapBridge]:
    by_id: dict[str, MapBridge] = {}
    for bridge in bridges:
        entity_id = bridge.entity_id.strip()
        if not entity_id:
            continue
        by_id.setdefault(entity_id, bridge)
    return sorted(
        by_id.values(),
        key=lambda bridge: (
            bridge.rank if bridge.rank > 0 else 10**9,
            bridge.entity_id,
        ),
    )


def _fallback_side_groups(
    pmids: Sequence[str],
    paper_states: Mapping[str, _PaperState],
) -> list[list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for pmid in sorted(pmids):
        side = paper_states[pmid].side or "unknown"
        groups[side].append(pmid)
    return [sorted(group) for _, group in sorted(groups.items())]


def _communities_from_graph(
    graph: nx.Graph[Any],
    pmids: Sequence[str],
) -> list[list[str]]:
    if graph.number_of_edges() == 0:
        return []
    raw_communities = nx.algorithms.community.greedy_modularity_communities(graph, weight="weight")
    groups = [sorted(str(node) for node in community) for community in raw_communities]
    assigned = {pmid for group in groups for pmid in group}
    for pmid in sorted(set(pmids) - assigned):
        groups.append([pmid])
    return [group for group in groups if group]


def _cluster_visible_papers(
    *,
    pmids: Sequence[str],
    citation_pairs: Sequence[tuple[str, str]],
    bridge_memberships: Mapping[str, Sequence[str]],
    bridge_by_entity: Mapping[str, MapBridge],
    paper_states: Mapping[str, _PaperState],
    cluster_mode: ClusterMode,
    author_papers: Mapping[str, Sequence[str]],
) -> list[list[str]]:
    sorted_pmids = sorted(pmids)
    if not sorted_pmids:
        return []
    visible_set = set(sorted_pmids)

    if cluster_mode == "bridge":
        bridge_groups: dict[str, list[str]] = defaultdict(list)
        for pmid in sorted_pmids:
            memberships = bridge_memberships.get(pmid, ())
            key = memberships[0] if memberships else "unassigned"
            bridge_groups[key].append(pmid)
        return [sorted(group) for group in bridge_groups.values()]

    graph: nx.Graph[Any] = nx.Graph()
    graph.add_nodes_from(sorted_pmids)

    if cluster_mode == "author":
        for author_key in sorted(author_papers):
            papers = sorted(set(author_papers[author_key]) & visible_set)[:_AUTHOR_PAIR_LIMIT]
            for index, left in enumerate(papers):
                for right in papers[index + 1 :]:
                    existing = float(graph.get_edge_data(left, right, {}).get("weight", 0.0))
                    graph.add_edge(left, right, weight=existing + 1.0)
        author_groups = _communities_from_graph(graph, sorted_pmids)
        if author_groups:
            return author_groups
        for citing, cited in sorted(set(citation_pairs)):
            if citing in visible_set and cited in visible_set:
                graph.add_edge(citing, cited, weight=1.0)
        citation_groups = _communities_from_graph(graph, sorted_pmids)
        return citation_groups or _fallback_side_groups(sorted_pmids, paper_states)

    # Citation communities. Sparse runs without citation edges still get useful
    # clusters from shared bridge support, then side grouping as a final fallback.
    for citing, cited in sorted(set(citation_pairs)):
        if citing not in visible_set or cited not in visible_set or citing == cited:
            continue
        existing = float(graph.get_edge_data(citing, cited, {}).get("weight", 0.0))
        graph.add_edge(citing, cited, weight=existing + 2.0)

    papers_by_bridge: dict[str, list[str]] = defaultdict(list)
    for pmid in sorted_pmids:
        for entity_id in bridge_memberships.get(pmid, ()):
            papers_by_bridge[entity_id].append(pmid)
    for entity_id in sorted(papers_by_bridge):
        bridge = bridge_by_entity.get(entity_id)
        rank_weight = 1.0 / max(1, bridge.rank) if bridge is not None else 1.0
        supporters = sorted(set(papers_by_bridge[entity_id]))[:_CO_SUPPORT_PAIR_LIMIT]
        for index, left in enumerate(supporters):
            for right in supporters[index + 1 :]:
                existing = float(graph.get_edge_data(left, right, {}).get("weight", 0.0))
                graph.add_edge(left, right, weight=existing + rank_weight)

    citation_groups = _communities_from_graph(graph, sorted_pmids)
    return citation_groups or _fallback_side_groups(sorted_pmids, paper_states)


def _known_years(pmids: Sequence[str], paper_states: Mapping[str, _PaperState]) -> list[int]:
    return [year for pmid in pmids if (year := paper_states[pmid].pub_year) is not None]


def _assign_clusters(
    *,
    groups: Sequence[Sequence[str]],
    paper_states: Mapping[str, _PaperState],
    bridge_memberships: Mapping[str, Sequence[str]],
    bridge_by_entity: Mapping[str, MapBridge],
) -> tuple[dict[str, str], list[CitationMapCluster]]:
    cleaned_groups = [sorted(set(group)) for group in groups if group]
    sorted_groups = sorted(cleaned_groups, key=lambda group: (-len(group), group[0]))
    cluster_by_pmid: dict[str, str] = {}
    clusters: list[CitationMapCluster] = []
    for index, group in enumerate(sorted_groups, start=1):
        cluster_id = f"C{index:02d}"
        for pmid in group:
            cluster_by_pmid[pmid] = cluster_id
        bridge_counts: Counter[str] = Counter()
        for pmid in group:
            for entity_id in bridge_memberships.get(pmid, ()):
                bridge_counts[entity_id] += 1
        top_bridge: MapBridge | None = None
        if bridge_counts:
            top_entity_id = sorted(
                bridge_counts,
                key=lambda entity_id: (
                    -bridge_counts[entity_id],
                    bridge_by_entity[entity_id].rank if entity_id in bridge_by_entity else 10**9,
                    entity_id,
                ),
            )[0]
            top_bridge = bridge_by_entity.get(top_entity_id)
        years = _known_years(group, paper_states)
        label = f"Cluster {index} · {top_bridge.name}" if top_bridge else f"Cluster {index}"
        clusters.append(
            CitationMapCluster(
                id=cluster_id,
                label=label,
                size=len(group),
                paper_ids=list(group),
                min_year=min(years) if years else None,
                max_year=max(years) if years else None,
                top_bridge_id=top_bridge.entity_id if top_bridge else None,
                top_bridge_name=top_bridge.name if top_bridge else None,
            )
        )
    return cluster_by_pmid, clusters


def _edge_id(kind: EdgeKind, source: str, target: str) -> str:
    return f"{kind}:{source}->{target}"


def _jitter(identifier: str) -> float:
    digest = hashlib.sha256(identifier.encode("utf-8")).hexdigest()
    fraction = int(digest[:8], 16) / 0xFFFFFFFF
    return round((fraction - 0.5) * 0.7, 4)


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _assign_layout(
    nodes: Sequence[CitationMapNode],
    clusters: Sequence[CitationMapCluster],
) -> None:
    lane_by_cluster = {cluster.id: index for index, cluster in enumerate(clusters)}
    default_lane = len(clusters)
    paper_x: dict[str, float] = {}
    # First resolve paper coordinates so author/bridge nodes can anchor on them.
    paper_nodes = [node for node in nodes if node.kind == "paper"]
    known_years = sorted({node.year for node in paper_nodes if node.year is not None})
    fallback_x = float(known_years[0] - 1) if known_years else 0.0
    for node in paper_nodes:
        node.x = float(node.year) if node.year is not None else fallback_x
        if node.pmid is not None:
            paper_x[node.pmid] = node.x
    for node in nodes:
        if node.kind == "paper":
            continue
        linked_x = [paper_x[pmid] for pmid in node.paper_ids if pmid in paper_x]
        median_x = _median(linked_x)
        node.x = median_x if median_x is not None else fallback_x
        lane = lane_by_cluster.get(node.cluster_id or "", default_lane)
        node.y = round(lane * 2.5 + _jitter(node.id), 4)
    for node in paper_nodes:
        lane = lane_by_cluster.get(node.cluster_id or "", default_lane)
        node.y = round(lane * 2.5 + _jitter(node.id), 4)


def _trim_to_max_nodes(
    nodes: Sequence[CitationMapNode],
    edges: Sequence[CitationMapEdge],
    clusters: Sequence[CitationMapCluster],
    max_nodes: int,
) -> tuple[list[CitationMapNode], list[CitationMapEdge], list[CitationMapCluster], bool]:
    if max_nodes <= 0 or len(nodes) <= max_nodes:
        return list(nodes), list(edges), list(clusters), False
    authors = sorted(
        (node for node in nodes if node.kind == "author"),
        key=lambda node: (node.paper_count or 0, node.id),
    )
    bridges = sorted(
        (node for node in nodes if node.kind == "bridge"),
        key=lambda node: (node.rank if node.rank is not None else 10**9, node.id),
    )
    papers = sorted(
        (node for node in nodes if node.kind == "paper"),
        key=lambda node: (node.citation_count + node.reference_count, node.id),
    )
    drop_order = [*authors, *bridges, *papers]
    dropped_ids = {node.id for node in drop_order[: len(nodes) - max_nodes]}
    kept_nodes = [node for node in nodes if node.id not in dropped_ids]
    kept_edges = [
        edge for edge in edges if edge.source not in dropped_ids and edge.target not in dropped_ids
    ]
    dropped_pmids = {
        node.pmid for node in nodes if node.id in dropped_ids and node.pmid is not None
    }
    kept_pmids = {node.pmid for node in kept_nodes if node.kind == "paper" and node.pmid}
    updated_clusters: list[CitationMapCluster] = []
    for cluster in clusters:
        paper_ids = [pmid for pmid in cluster.paper_ids if pmid in kept_pmids]
        if not paper_ids:
            continue
        if dropped_pmids:
            updated_clusters.append(
                cluster.model_copy(
                    update={
                        "paper_ids": paper_ids,
                        "size": len(paper_ids),
                    }
                )
            )
        else:
            updated_clusters.append(cluster)
    return kept_nodes, kept_edges, updated_clusters, True


def build_citation_map(
    run_id: str,
    *,
    papers: Sequence[MapPaper],
    citation_edges: Sequence[MapCitationEdge],
    bridges: Sequence[MapBridge] = (),
    cluster_mode: ClusterMode = "citation",
    include_authors: bool = True,
    include_bridges: bool = True,
    year_from: int | None = None,
    year_to: int | None = None,
    top_bridges: int = 10,
    max_authors: int = 120,
    max_edges: int = 2000,
    max_nodes: int = 1200,
) -> CitationMapView:
    """Assemble a deterministic citation-map view from stored run data."""
    warnings: set[str] = set()
    truncated = False

    paper_states: dict[str, _PaperState] = {}
    for paper in sorted(papers, key=lambda item: (_clean_pmid(item.pmid) or "", item.title)):
        pmid = _clean_pmid(paper.pmid)
        if pmid is None:
            continue
        state = _ensure_paper(paper_states, pmid)
        _merge_paper(state, paper, _parse_author_list(paper.authors))

    unique_edges: dict[tuple[str, str], MapCitationEdge] = {}
    for edge in sorted(
        citation_edges,
        key=lambda item: (_clean_pmid(item.citing_pmid) or "", _clean_pmid(item.cited_pmid) or ""),
    ):
        citing = _clean_pmid(edge.citing_pmid)
        cited = _clean_pmid(edge.cited_pmid)
        if citing is None or cited is None or citing == cited:
            continue
        unique_edges.setdefault((citing, cited), edge)
    total_unique_edges = len(unique_edges)
    kept_edges = [unique_edges[key] for key in sorted(unique_edges)]
    if len(kept_edges) > max_edges:
        kept_edges = kept_edges[:max_edges]
        truncated = True
        warnings.add("citation_edges_truncated")

    normalized_edges: list[tuple[str, str, MapCitationEdge]] = []
    for edge in kept_edges:
        citing = _clean_pmid(edge.citing_pmid)
        cited = _clean_pmid(edge.cited_pmid)
        if citing is None or cited is None:
            continue
        normalized_edges.append((citing, cited, edge))
        _ensure_paper(paper_states, citing)
        _ensure_paper(paper_states, cited)
        target_pmid = _metadata_target(edge, citing_pmid=citing, cited_pmid=cited)
        _enrich_from_metadata(paper_states[target_pmid], edge.record_metadata)

    all_bridges = _dedupe_bridges(bridges)
    selected_bridges = all_bridges[: max(0, top_bridges)] if include_bridges else []
    if include_bridges and len(all_bridges) > len(selected_bridges):
        warnings.add(f"bridges_limited_to_{len(selected_bridges)}")
    bridge_by_entity = {bridge.entity_id: bridge for bridge in selected_bridges}
    bridge_memberships: dict[str, list[str]] = defaultdict(list)
    bridge_pmids_by_entity: dict[str, set[str]] = defaultdict(set)
    for bridge in selected_bridges:
        for raw_pmid in (*bridge.pmids_a, *bridge.pmids_c):
            pmid = _clean_pmid(raw_pmid)
            if pmid is None:
                continue
            _ensure_paper(paper_states, pmid)
            bridge_pmids_by_entity[bridge.entity_id].add(pmid)
    for bridge in selected_bridges:
        for pmid in sorted(bridge_pmids_by_entity[bridge.entity_id]):
            bridge_memberships[pmid].append(bridge.entity_id)
    for memberships in bridge_memberships.values():
        memberships.sort(key=lambda entity_id: (bridge_by_entity[entity_id].rank, entity_id))

    visible_pmids = sorted(
        pmid
        for pmid, state in paper_states.items()
        if (year_from is None or state.pub_year is None or state.pub_year >= year_from)
        and (year_to is None or state.pub_year is None or state.pub_year <= year_to)
    )
    visible_set = set(visible_pmids)

    in_degree: Counter[str] = Counter()
    out_degree: Counter[str] = Counter()
    for citing, cited, _ in normalized_edges:
        out_degree[citing] += 1
        in_degree[cited] += 1
    visible_citation_pairs = sorted(
        {
            (citing, cited)
            for citing, cited, _ in normalized_edges
            if citing in visible_set and cited in visible_set
        }
    )
    if total_unique_edges == 0:
        warnings.add("no_citation_edges_in_run")
    elif not visible_citation_pairs:
        warnings.add("citation_edges_filtered_out")

    author_displays: dict[str, str] = {}
    author_papers: dict[str, list[str]] = defaultdict(list)
    for pmid in visible_pmids:
        state = paper_states[pmid]
        seen_for_paper: set[str] = set()
        for raw_author in state.authors:
            normalised = _normalise_author(raw_author)
            if normalised is None:
                continue
            key, display = normalised
            if key in seen_for_paper:
                continue
            seen_for_paper.add(key)
            author_displays.setdefault(key, display)
            author_papers[key].append(pmid)

    selected_author_keys: list[str] = []
    if include_authors:
        selected_author_keys = sorted(
            author_papers,
            key=lambda key: (-len(author_papers[key]), key),
        )
        if len(selected_author_keys) > max_authors:
            selected_author_keys = selected_author_keys[:max_authors]
            truncated = True
            warnings.add("author_nodes_truncated")

    cluster_groups = _cluster_visible_papers(
        pmids=visible_pmids,
        citation_pairs=visible_citation_pairs,
        bridge_memberships=bridge_memberships,
        bridge_by_entity=bridge_by_entity,
        paper_states=paper_states,
        cluster_mode=cluster_mode,
        author_papers=author_papers,
    )
    cluster_by_pmid, clusters = _assign_clusters(
        groups=cluster_groups,
        paper_states=paper_states,
        bridge_memberships=bridge_memberships,
        bridge_by_entity=bridge_by_entity,
    )
    # Ensure every visible paper has a cluster even if clustering returned partial data.
    if visible_pmids:
        unassigned = sorted(set(visible_pmids) - set(cluster_by_pmid))
        if unassigned:
            next_index = len(clusters) + 1
            cluster_id = f"C{next_index:02d}"
            cluster_by_pmid.update({pmid: cluster_id for pmid in unassigned})
            years = _known_years(unassigned, paper_states)
            clusters.append(
                CitationMapCluster(
                    id=cluster_id,
                    label=f"Cluster {next_index}",
                    size=len(unassigned),
                    paper_ids=unassigned,
                    min_year=min(years) if years else None,
                    max_year=max(years) if years else None,
                )
            )

    nodes: list[CitationMapNode] = []
    for pmid in visible_pmids:
        state = paper_states[pmid]
        bridge_ids = list(bridge_memberships.get(pmid, ())) if include_bridges else []
        nodes.append(
            CitationMapNode(
                id=f"{_PAPER_NODE_PREFIX}{pmid}",
                kind="paper",
                label=state.title or pmid,
                pmid=pmid,
                title=state.title,
                authors=list(state.authors),
                journal=state.journal,
                doi=state.doi,
                side=state.side,
                in_corpus=state.in_corpus,
                year=state.pub_year,
                citation_count=in_degree.get(pmid, 0),
                reference_count=out_degree.get(pmid, 0),
                cited_by_count=state.cited_by_count,
                bridge_ids=bridge_ids,
                paper_ids=[pmid],
                cluster_id=cluster_by_pmid.get(pmid),
            )
        )

    edges: list[CitationMapEdge] = []
    for citing, cited, edge in normalized_edges:
        if citing not in visible_set or cited not in visible_set:
            continue
        source = f"{_PAPER_NODE_PREFIX}{citing}"
        target = f"{_PAPER_NODE_PREFIX}{cited}"
        edges.append(
            CitationMapEdge(
                id=_edge_id("citation", source, target),
                source=source,
                target=target,
                kind="citation",
                directed=True,
                discovered_via=edge.discovered_via,
                first_hop=edge.first_hop,
                first_root_pmid=edge.first_root_pmid,
                weight=1.0,
            )
        )

    def majority_cluster(pmids: Sequence[str]) -> str | None:
        counts = Counter(cluster_by_pmid[pmid] for pmid in pmids if pmid in cluster_by_pmid)
        if not counts:
            return None
        return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]

    for author_key in selected_author_keys:
        linked_pmids = sorted(set(author_papers[author_key]) & visible_set)
        author_node_id = f"{_AUTHOR_NODE_PREFIX}{author_key}"
        nodes.append(
            CitationMapNode(
                id=author_node_id,
                kind="author",
                label=author_displays[author_key],
                cluster_id=majority_cluster(linked_pmids),
                paper_ids=linked_pmids,
                paper_count=len(linked_pmids),
            )
        )
        for pmid in linked_pmids:
            source = f"{_PAPER_NODE_PREFIX}{pmid}"
            edges.append(
                CitationMapEdge(
                    id=_edge_id("authorship", source, author_node_id),
                    source=source,
                    target=author_node_id,
                    kind="authorship",
                    directed=False,
                    weight=1.0,
                )
            )

    if include_bridges:
        for bridge in selected_bridges:
            supporting = sorted(bridge_pmids_by_entity[bridge.entity_id] & visible_set)
            if not supporting:
                continue
            bridge_node_id = f"{_BRIDGE_NODE_PREFIX}{bridge.entity_id}"
            nodes.append(
                CitationMapNode(
                    id=bridge_node_id,
                    kind="bridge",
                    label=bridge.name,
                    cluster_id=majority_cluster(supporting),
                    paper_ids=supporting,
                    entity_id=bridge.entity_id,
                    entity_type=bridge.entity_type,
                    rank=bridge.rank,
                    score=bridge.score,
                    paper_count_a=bridge.paper_count_a,
                    paper_count_c=bridge.paper_count_c,
                    novelty_flag=bridge.novelty_flag,
                    paper_count=len(supporting),
                    bridge_ids=[bridge.entity_id],
                )
            )
            for pmid in supporting:
                source = f"{_PAPER_NODE_PREFIX}{pmid}"
                edges.append(
                    CitationMapEdge(
                        id=_edge_id("bridge", source, bridge_node_id),
                        source=source,
                        target=bridge_node_id,
                        kind="bridge",
                        directed=False,
                        weight=1.0 / max(1, bridge.rank),
                        bridge_id=bridge.entity_id,
                    )
                )

    kind_order = {"paper": 0, "bridge": 1, "author": 2}
    nodes.sort(key=lambda node: (kind_order[node.kind], node.id))
    edges.sort(key=lambda edge: (edge.kind, edge.source, edge.target))

    nodes, edges, clusters, trimmed = _trim_to_max_nodes(nodes, edges, clusters, max_nodes)
    if trimmed:
        truncated = True
        warnings.add("max_nodes_truncated")

    nodes.sort(key=lambda node: (kind_order[node.kind], node.id))
    edges.sort(key=lambda edge: (edge.kind, edge.source, edge.target))
    clusters.sort(key=lambda cluster: cluster.id)
    _assign_layout(nodes, clusters)

    paper_nodes = [node for node in nodes if node.kind == "paper"]
    available_years = sorted({node.year for node in paper_nodes if node.year is not None})
    return CitationMapView(
        run_id=run_id,
        cluster_mode=cluster_mode,
        nodes=nodes,
        edges=edges,
        clusters=clusters,
        available_years=available_years,
        year_min=available_years[0] if available_years else None,
        year_max=available_years[-1] if available_years else None,
        paper_count=len(paper_nodes),
        corpus_paper_count=sum(1 for node in paper_nodes if node.in_corpus),
        author_count=sum(1 for node in nodes if node.kind == "author"),
        bridge_count=sum(1 for node in nodes if node.kind == "bridge"),
        citation_edge_count=sum(1 for edge in edges if edge.kind == "citation"),
        total_citation_edges=total_unique_edges,
        has_citation_edges=total_unique_edges > 0,
        truncated=truncated,
        warnings=sorted(warnings),
    )
