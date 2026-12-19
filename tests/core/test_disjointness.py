"""Tests for disjointness and citation-link metrics."""

from __future__ import annotations

from typing import Any

import pytest

from synapse.clients.base import SourceError
from synapse.clients.models import CitationRecord
from synapse.core.disjointness import (
    CitationMetrics,
    DisjointnessStatus,
    citation_metrics,
    classify_disjointness,
    direct_ratio,
    overlap_metrics,
    select_citation_sample,
)


class _FakeEuropePMC:
    def __init__(
        self,
        *,
        citations: dict[str, list[CitationRecord]] | None = None,
        references: dict[str, list[CitationRecord]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._citations = citations or {}
        self._references = references or {}
        self._error = error
        self.calls: list[tuple[str, str]] = []

    def citations(self, pmid: str, *, page_size: int = 100, max_pages: int = 10) -> Any:
        self.calls.append(("citations", pmid))
        if self._error is not None:
            raise self._error
        return self._citations.get(pmid, [])

    def references(self, pmid: str, *, page_size: int = 100, max_pages: int = 10) -> Any:
        self.calls.append(("references", pmid))
        if self._error is not None:
            raise self._error
        return self._references.get(pmid, [])


def _record(pmid: str) -> CitationRecord:
    return CitationRecord(source="MED", id=pmid, pmid=pmid, title=f"Paper {pmid}")


def test_overlap_metrics() -> None:
    metrics = overlap_metrics(["1", "2", "3"], ["2", "3", "4"])

    assert metrics.overlap_count == 2
    assert metrics.jaccard == pytest.approx(0.5)

    empty = overlap_metrics([], [])
    assert empty.overlap_count == 0
    assert empty.jaccard == 0.0


def test_direct_ratio() -> None:
    assert direct_ratio(0, 10, 20) == 0.0
    assert direct_ratio(5, 10, 100) == pytest.approx(0.5)
    assert direct_ratio(1, 0, 0) == 1.0


def test_classify_disjointness() -> None:
    assert (
        classify_disjointness(
            direct_count=0,
            overlap_count=0,
            total_a=100,
            total_c=100,
            max_direct_overlap_ratio=0.01,
        )
        is DisjointnessStatus.DISJOINT
    )
    assert (
        classify_disjointness(
            direct_count=0,
            overlap_count=2,
            total_a=100,
            total_c=100,
            max_direct_overlap_ratio=0.01,
        )
        is DisjointnessStatus.SEMI_DISJOINT
    )
    assert (
        classify_disjointness(
            direct_count=1,
            overlap_count=0,
            total_a=100,
            total_c=100,
            max_direct_overlap_ratio=0.01,
        )
        is DisjointnessStatus.SEMI_DISJOINT
    )
    assert (
        classify_disjointness(
            direct_count=5,
            overlap_count=0,
            total_a=100,
            total_c=100,
            max_direct_overlap_ratio=0.01,
        )
        is DisjointnessStatus.CONNECTED
    )


def test_select_citation_sample_chooses_smaller_side_deterministically() -> None:
    sample = select_citation_sample(["102", "101"], ["203", "201", "202"], limit=2)
    assert sample.side == "A"
    assert sample.pmids == ["101", "102"]
    assert sample.truncated is False

    limited = select_citation_sample(["101", "102", "103"], ["201"], limit=1)
    assert limited.side == "C"
    assert limited.pmids == ["201"]
    assert limited.truncated is False

    truncated = select_citation_sample(["101", "102"], ["201", "202"], limit=1)
    assert truncated.side == "A"
    assert truncated.pmids == ["101"]
    assert truncated.truncated is True

    assert select_citation_sample([], ["201"], limit=5).side is None
    assert select_citation_sample(["101"], ["201"], limit=0).side is None


def test_citation_metrics_finds_both_directions() -> None:
    fake = _FakeEuropePMC(
        citations={"101": [_record("201"), _record("201"), _record("999")]},
        references={"101": [_record("202")]},
    )

    metrics = citation_metrics(fake, ["101"], ["201", "202"], limit=5)

    assert metrics.sampled_side == "A"
    assert metrics.checked_pmids == ["101"]
    assert metrics.cross_link_count == 2
    assert metrics.cross_links == [
        {"sampled_pmid": "101", "direction": "cited_by", "linked_pmid": "201"},
        {"sampled_pmid": "101", "direction": "cites", "linked_pmid": "202"},
    ]
    assert metrics.error is None
    assert metrics.link_list_may_be_truncated is False


def test_citation_metrics_flags_truncated_link_lists() -> None:
    fake = _FakeEuropePMC(citations={"101": [_record("201"), _record("202")]})

    metrics = citation_metrics(
        fake,
        ["101"],
        ["201", "202"],
        limit=5,
        page_size=2,
        max_pages=1,
    )

    assert metrics.link_list_may_be_truncated is True


def test_citation_metrics_captures_source_errors() -> None:
    fake = _FakeEuropePMC(error=SourceError("source down"))

    metrics = citation_metrics(fake, ["101"], ["201"], limit=5)

    assert metrics.sampled_side == "A"
    assert metrics.checked_pmids == ["101"]
    assert metrics.error == "source down"
    assert metrics.cross_link_count == 0


def test_citation_metrics_disabled_or_no_client() -> None:
    assert citation_metrics(None, ["101"], ["201"], limit=5) == CitationMetrics()
    fake = _FakeEuropePMC(citations={"101": [_record("201")]})
    assert citation_metrics(fake, ["101"], ["201"], limit=0) == CitationMetrics()
    assert fake.calls == []
