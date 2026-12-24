"""Disjointness and citation-link metrics between two literature sets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from synapse.cancellation import CancellationToken, PipelineCancelledError
from synapse.clients.base import SourceError
from synapse.clients.europepmc import EuropePMCClient
from synapse.core.citation_chase import CitationEdge


class DisjointnessStatus(StrEnum):
    DISJOINT = "disjoint"
    SEMI_DISJOINT = "semi_disjoint"
    CONNECTED = "connected"


class OverlapMetrics(BaseModel):
    overlap_count: int
    jaccard: float


class CitationMetrics(BaseModel):
    sampled_side: Literal["A", "C"] | None = None
    checked_pmids: list[str] = Field(default_factory=list)
    sample_truncated: bool = False
    cross_links: list[dict[str, str]] = Field(default_factory=list)
    cross_link_count: int = 0
    link_list_may_be_truncated: bool = False
    error: str | None = None
    source: Literal["none", "citation_graph", "europepmc_sample", "citation_graph+sample"] = "none"


@dataclass(frozen=True)
class CitationSample:
    side: Literal["A", "C"] | None
    pmids: list[str]
    truncated: bool = False


def overlap_metrics(pmids_a: Sequence[str], pmids_c: Sequence[str]) -> OverlapMetrics:
    """Compute raw paper-set overlap between two PMID lists."""
    set_a = set(pmids_a)
    set_c = set(pmids_c)
    overlap = len(set_a & set_c)
    union = len(set_a | set_c)
    jaccard = overlap / union if union else 0.0
    return OverlapMetrics(overlap_count=overlap, jaccard=jaccard)


def direct_ratio(direct_count: int, total_a: int, total_c: int) -> float:
    """Return direct co-mention count relative to the smaller literature set."""
    denominator = max(1, min(total_a, total_c))
    return direct_count / denominator


def classify_disjointness(
    *,
    direct_count: int,
    overlap_count: int,
    total_a: int,
    total_c: int,
    max_direct_overlap_ratio: float,
) -> DisjointnessStatus:
    if direct_count == 0 and overlap_count == 0:
        return DisjointnessStatus.DISJOINT
    if direct_ratio(direct_count, total_a, total_c) <= max_direct_overlap_ratio:
        return DisjointnessStatus.SEMI_DISJOINT
    return DisjointnessStatus.CONNECTED


def select_citation_sample(
    pmids_a: Sequence[str],
    pmids_c: Sequence[str],
    limit: int,
) -> CitationSample:
    """Deterministically sample the smaller side for bounded citation checks."""
    unique_a = sorted(set(pmids_a))
    unique_c = sorted(set(pmids_c))
    if limit <= 0 or not unique_a or not unique_c:
        return CitationSample(side=None, pmids=[], truncated=False)
    side: Literal["A", "C"] = "A" if len(unique_a) <= len(unique_c) else "C"
    candidates = unique_a if side == "A" else unique_c
    return CitationSample(
        side=side,
        pmids=candidates[:limit],
        truncated=len(candidates) > limit,
    )


def _dedupe_links(links: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str, str]] = set()
    unique: list[dict[str, str]] = []
    for link in links:
        key = (link["sampled_pmid"], link["direction"], link["linked_pmid"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(link)
    return unique


def _choose_side(pmids_a: Sequence[str], pmids_c: Sequence[str]) -> Literal["A", "C"] | None:
    unique_a = sorted(set(pmids_a))
    unique_c = sorted(set(pmids_c))
    if not unique_a or not unique_c:
        return None
    return "A" if len(unique_a) <= len(unique_c) else "C"


def _graph_cross_links(
    edges: Sequence[CitationEdge],
    *,
    set_a: set[str],
    set_c: set[str],
    side: Literal["A", "C"],
) -> list[dict[str, str]]:
    links: list[dict[str, str]] = []
    for edge in edges:
        citing = edge.citing_pmid
        cited = edge.cited_pmid
        if citing in set_c and cited in set_a:
            if side == "A":
                links.append(
                    {"sampled_pmid": cited, "direction": "cited_by", "linked_pmid": citing}
                )
            else:
                links.append({"sampled_pmid": citing, "direction": "cites", "linked_pmid": cited})
        elif citing in set_a and cited in set_c:
            if side == "A":
                links.append({"sampled_pmid": citing, "direction": "cites", "linked_pmid": cited})
            else:
                links.append(
                    {"sampled_pmid": cited, "direction": "cited_by", "linked_pmid": citing}
                )
    return _dedupe_links(links)


def citation_metrics(
    europepmc: EuropePMCClient | None,
    pmids_a: Sequence[str],
    pmids_c: Sequence[str],
    *,
    limit: int,
    page_size: int = 100,
    max_pages: int = 1,
    cancel_token: CancellationToken | None = None,
    citation_edges: Sequence[CitationEdge] | None = None,
    citation_covered_pmids: Sequence[str] | None = None,
) -> CitationMetrics:
    """Check citation links between retrieved corpora.

    Citation-graph edges derived from recursive chasing are used first; a
    bounded Europe PMC sample covers papers not covered by the graph when a
    client and sample budget are available. Source failures are captured in
    ``error`` instead of aborting retrieval.
    """
    graph_edges = list(citation_edges or ())
    explicit_coverage = set(citation_covered_pmids) if citation_covered_pmids is not None else None
    graph_available = bool(graph_edges) or bool(explicit_coverage)
    if not graph_available and (europepmc is None or limit <= 0):
        return CitationMetrics()

    unique_a = sorted(set(pmids_a))
    unique_c = sorted(set(pmids_c))
    if not unique_a or not unique_c:
        return CitationMetrics()
    set_a = set(unique_a)
    set_c = set(unique_c)
    side = _choose_side(unique_a, unique_c)
    if side is None:
        return CitationMetrics()

    links: list[dict[str, str]] = []
    checked: list[str] = []
    sample_truncated = False
    may_be_truncated = False
    fallback_pmids: list[str] = []

    if graph_available:
        if explicit_coverage is None:
            coverage = {
                pmid
                for edge in graph_edges
                for pmid in (edge.citing_pmid, edge.cited_pmid)
                if pmid in (set_a if side == "A" else set_c)
            }
        else:
            coverage = explicit_coverage & (set_a if side == "A" else set_c)
        links.extend(_graph_cross_links(graph_edges, set_a=set_a, set_c=set_c, side=side))
        checked = sorted(coverage)
        source: Literal["none", "citation_graph", "europepmc_sample", "citation_graph+sample"] = (
            "citation_graph"
        )
        chosen = sorted(set_a if side == "A" else set_c)
        uncovered = [pmid for pmid in chosen if pmid not in coverage]
        if europepmc is not None and limit > 0 and uncovered:
            fallback_pmids = uncovered[:limit]
            sample_truncated = len(uncovered) > len(fallback_pmids)
            source = "citation_graph+sample"
    else:
        if europepmc is None:
            return CitationMetrics()
        sample = select_citation_sample(unique_a, unique_c, limit)
        if sample.side is None:
            return CitationMetrics()
        side = sample.side
        sample_truncated = sample.truncated
        fallback_pmids = list(sample.pmids)
        source = "europepmc_sample"

    opposite = set_c if side == "A" else set_a
    checked_set = set(checked)
    page_cap = page_size * max_pages
    try:
        for pmid in fallback_pmids:
            if cancel_token is not None:
                cancel_token.raise_if_cancelled(stage="retrieval")
            if pmid not in checked_set:
                checked.append(pmid)
                checked_set.add(pmid)
            citations = (
                europepmc.citations(pmid, page_size=page_size, max_pages=max_pages)
                if europepmc is not None
                else []
            )
            if len(citations) >= page_cap:
                may_be_truncated = True
            for record in citations:
                if record.pmid is not None and record.pmid in opposite:
                    links.append(
                        {
                            "sampled_pmid": pmid,
                            "direction": "cited_by",
                            "linked_pmid": record.pmid,
                        }
                    )
            references = (
                europepmc.references(pmid, page_size=page_size, max_pages=max_pages)
                if europepmc is not None
                else []
            )
            if len(references) >= page_cap:
                may_be_truncated = True
            for record in references:
                if record.pmid is not None and record.pmid in opposite:
                    links.append(
                        {
                            "sampled_pmid": pmid,
                            "direction": "cites",
                            "linked_pmid": record.pmid,
                        }
                    )
    except PipelineCancelledError:
        raise
    except SourceError as exc:
        unique_links = _dedupe_links(links)
        return CitationMetrics(
            sampled_side=side,
            checked_pmids=sorted(checked) if graph_available else checked,
            sample_truncated=sample_truncated,
            cross_links=unique_links,
            cross_link_count=len(unique_links),
            link_list_may_be_truncated=may_be_truncated,
            error=str(exc),
            source=source,
        )

    unique_links = _dedupe_links(links)
    return CitationMetrics(
        sampled_side=side,
        checked_pmids=sorted(checked) if graph_available else checked,
        sample_truncated=sample_truncated,
        cross_links=unique_links,
        cross_link_count=len(unique_links),
        link_list_may_be_truncated=may_be_truncated,
        source=source,
    )
