"""Tests for bounded recursive citation chasing and discovery paths."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from pydantic import ValidationError

from synapse.cancellation import CancellationToken, PipelineCancelledError
from synapse.clients.base import SourceError
from synapse.clients.models import CitationRecord
from synapse.core.citation_chase import (
    CitationChaseConstraints,
    CitationChaser,
    CitationEdge,
    CitationStep,
    compute_path_hash,
    find_cross_corpus_paths,
)


class _FakeEuropePMC:
    def __init__(
        self,
        *,
        references: dict[str, list[CitationRecord]] | None = None,
        citations: dict[str, list[CitationRecord]] | None = None,
        errors: dict[tuple[str, str], Exception] | None = None,
        on_call: Callable[[str, str], None] | None = None,
    ) -> None:
        self._references = references or {}
        self._citations = citations or {}
        self._errors = errors or {}
        self._on_call = on_call
        self.calls: list[tuple[str, str, int | None]] = []

    def references(
        self,
        pmid: str,
        *,
        page_size: int = 100,
        max_pages: int = 10,
        limit: int | None = None,
    ) -> list[CitationRecord]:
        self.calls.append(("references", pmid, limit))
        if self._on_call is not None:
            self._on_call("references", pmid)
        error = self._errors.get(("references", pmid))
        if error is not None:
            raise error
        records = self._references.get(pmid, [])
        return records[:limit] if limit is not None else records

    def citations(
        self,
        pmid: str,
        *,
        page_size: int = 100,
        max_pages: int = 10,
        limit: int | None = None,
    ) -> list[CitationRecord]:
        self.calls.append(("citations", pmid, limit))
        if self._on_call is not None:
            self._on_call("citations", pmid)
        error = self._errors.get(("citations", pmid))
        if error is not None:
            raise error
        records = self._citations.get(pmid, [])
        return records[:limit] if limit is not None else records


def _record(
    pmid: str | None, *, year: int | None = 2020, title: str | None = None
) -> CitationRecord:
    normalized = pmid or "PPR1"
    return CitationRecord(
        source="MED" if pmid is not None else "PPR",
        id=normalized,
        pmid=pmid,
        title=title or f"Paper {normalized}",
        pub_year=year,
        doi=f"10.1000/{normalized}" if pmid is not None else None,
    )


def _chaser(
    fake: _FakeEuropePMC,
    *,
    token: CancellationToken | None = None,
) -> CitationChaser:
    return CitationChaser(fake, cancel_token=token)  # type: ignore[arg-type]


def test_constraints_defaults_and_validation() -> None:
    constraints = CitationChaseConstraints()

    assert constraints.directions == frozenset({"references", "citations"})
    assert constraints.max_hops == 1
    assert constraints.max_results_per_seed == 25
    assert constraints.max_nodes_per_hop == 50
    assert constraints.max_nodes_total == 500
    assert constraints.max_edges_total == 5000
    assert constraints.max_paths_per_target == 2
    assert constraints.max_paths_total == 1000
    assert constraints.max_lookups_total == 500
    assert constraints.chase_entity_roots is False
    assert constraints.entity_roots_per_side == 10

    with pytest.raises(ValidationError):
        CitationChaseConstraints(max_nodes_per_hop=0)
    with pytest.raises(ValidationError):
        CitationChaseConstraints(max_nodes_total=0)
    with pytest.raises(ValidationError):
        CitationChaseConstraints(max_paths_per_target=0)
    with pytest.raises(ValidationError):
        CitationChaseConstraints(max_lookups_total=0)


def test_chaser_traverses_both_directions_recursively_and_builds_paths() -> None:
    fake = _FakeEuropePMC(
        references={
            "101": [_record("102"), _record("103")],
            "102": [_record("104")],
        },
        citations={
            "101": [_record("106")],
            "106": [_record("107")],
        },
    )

    result = _chaser(fake).chase(
        ["101"],
        constraints=CitationChaseConstraints(max_hops=2, max_results_per_seed=10),
        side="A",
    )

    assert result.candidates == ["102", "103", "106", "104", "107"]
    assert result.root_support == {pmid: 1 for pmid in result.candidates}
    assert result.depth_by_pmid == {
        "102": 1,
        "103": 1,
        "106": 1,
        "104": 2,
        "107": 2,
    }
    assert result.hops == 2
    assert result.source_papers_expanded == 4
    assert result.lookups == 8
    assert result.raw_records == 5
    assert result.queried_pmids == ["101", "102", "103", "106"]
    assert result.truncated is False
    assert result.truncation_reasons == []
    assert result.errors == []

    edges = {(edge.citing_pmid, edge.cited_pmid): edge for edge in result.edges}
    assert set(edges) == {
        ("101", "102"),
        ("101", "103"),
        ("102", "104"),
        ("106", "101"),
        ("107", "106"),
    }
    assert edges[("101", "102")].discovered_via == "references"
    assert edges[("106", "101")].discovered_via == "citations"
    assert edges[("101", "102")].first_hop == 1
    assert edges[("101", "102")].first_root_pmid == "101"
    assert edges[("101", "102")].record_metadata["title"] == "Paper 102"
    assert edges[("101", "102")].record_metadata["doi"] == "10.1000/102"

    path_nodes = {(path.root_pmid, tuple(path.nodes), path.side) for path in result.paths}
    assert ("101", ("101", "102"), "A") in path_nodes
    assert ("101", ("101", "103"), "A") in path_nodes
    assert ("101", ("101", "106"), "A") in path_nodes
    assert ("101", ("101", "102", "104"), "A") in path_nodes
    assert ("101", ("101", "106", "107"), "A") in path_nodes
    deep = next(path for path in result.paths if path.target_pmid == "104")
    assert deep.depth == 2
    assert [step.direction for step in deep.steps] == ["references", "references"]
    assert deep.path_kind == "expansion"
    assert deep.path_hash == compute_path_hash(
        path_kind="expansion",
        side="A",
        root_pmid="101",
        nodes=deep.nodes,
        directions=[step.direction for step in deep.steps],
    )
    forward = next(path for path in result.paths if path.target_pmid == "107")
    assert [step.direction for step in forward.steps] == ["citations", "citations"]
    assert [step.citing_pmid for step in forward.steps] == ["106", "107"]
    assert [step.cited_pmid for step in forward.steps] == ["101", "106"]


def test_chaser_ranks_multi_root_support_and_keeps_independent_paths() -> None:
    fake = _FakeEuropePMC(
        references={
            "101": [_record("201"), _record("202"), _record("202")],
            "102": [_record("202"), _record("203")],
        }
    )

    result = _chaser(fake).chase(
        ["102", "101", "101"],
        constraints=CitationChaseConstraints(
            directions=frozenset({"references"}),
            max_hops=1,
            max_results_per_seed=10,
        ),
        side="C",
    )

    assert result.roots == ["101", "102"]
    assert result.candidates == ["202", "201", "203"]
    assert result.root_support == {"202": 2, "201": 1, "203": 1}
    assert result.parent_counts["202"] == 2
    assert result.parent_counts["201"] == 1
    paths_202 = [path for path in result.paths if path.target_pmid == "202"]
    assert len(paths_202) == 2
    assert {path.root_pmid for path in paths_202} == {"101", "102"}
    assert all(path.side == "C" for path in result.paths)


def test_chaser_skips_self_links_missing_pmids_and_handles_cycles() -> None:
    fake = _FakeEuropePMC(
        references={
            "101": [_record("101"), _record(None), _record("PPR123"), _record("102")],
            "102": [_record("101"), _record("103")],
        }
    )

    result = _chaser(fake).chase(
        ["101"],
        constraints=CitationChaseConstraints(
            directions=frozenset({"references"}),
            max_hops=2,
            max_results_per_seed=10,
        ),
        side="A",
    )

    assert result.candidates == ["102", "103"]
    assert result.skipped_self_edges == 1
    assert result.skipped_no_pmid == 2
    assert len(result.edges) == 3
    assert {(edge.citing_pmid, edge.cited_pmid) for edge in result.edges} == {
        ("101", "102"),
        ("102", "101"),
        ("102", "103"),
    }
    assert result.source_papers_expanded == 2
    assert len(result.paths) == 2


def test_chaser_applies_year_filter_but_preserves_edges() -> None:
    fake = _FakeEuropePMC(
        references={
            "101": [
                _record("102", year=2020),
                _record("103", year=1990),
                _record("104", year=None),
            ]
        }
    )

    result = _chaser(fake).chase(
        ["101"],
        constraints=CitationChaseConstraints(
            directions=frozenset({"references"}),
            max_hops=1,
            max_results_per_seed=10,
        ),
        side="A",
        year_allowed=lambda year: year is None or year < 2000,
    )

    assert result.candidates == ["103", "104"]
    assert result.filtered_by_date_bounds == 1
    assert len(result.edges) == 3
    assert result.root_support == {"103": 1, "104": 1}


def test_chaser_enforces_hop_breadth_node_edge_path_and_lookup_budgets() -> None:
    fake = _FakeEuropePMC(
        references={
            "101": [_record("102"), _record("103"), _record("104")],
            "102": [_record("105")],
            "103": [_record("106")],
            "104": [_record("107")],
        }
    )

    one_hop = _chaser(fake).chase(
        ["101"],
        constraints=CitationChaseConstraints(max_hops=1, max_results_per_seed=2),
        side="A",
    )
    assert one_hop.candidates == ["102", "103"]
    assert "per_lookup_limit" in one_hop.truncation_reasons
    assert one_hop.truncated is True

    frontier = _chaser(fake).chase(
        ["101"],
        constraints=CitationChaseConstraints(
            directions=frozenset({"references"}),
            max_hops=2,
            max_results_per_seed=10,
            max_nodes_per_hop=2,
        ),
        side="A",
    )
    assert frontier.candidates == ["102", "103", "104", "105", "106"]
    assert "max_nodes_per_hop" in frontier.truncation_reasons

    node_capped = _chaser(fake).chase(
        ["101"],
        constraints=CitationChaseConstraints(
            directions=frozenset({"references"}),
            max_hops=2,
            max_results_per_seed=10,
            max_nodes_total=2,
        ),
        side="A",
    )
    assert len(node_capped.candidates) == 2
    assert "max_nodes_total" in node_capped.truncation_reasons

    edge_capped = _chaser(fake).chase(
        ["101"],
        constraints=CitationChaseConstraints(
            directions=frozenset({"references"}),
            max_hops=1,
            max_results_per_seed=10,
            max_edges_total=1,
        ),
        side="A",
    )
    assert len(edge_capped.edges) == 1
    assert node_capped.truncation_reasons
    assert "max_edges_total" in edge_capped.truncation_reasons

    lookup_capped = _chaser(fake).chase(
        ["101"],
        constraints=CitationChaseConstraints(
            directions=frozenset({"references", "citations"}),
            max_hops=2,
            max_results_per_seed=10,
            max_lookups_total=1,
        ),
        side="A",
    )
    assert lookup_capped.lookups == 1
    assert "max_lookups_total" in lookup_capped.truncation_reasons

    path_capped = _chaser(fake).chase(
        ["101"],
        constraints=CitationChaseConstraints(
            directions=frozenset({"references"}),
            max_hops=2,
            max_results_per_seed=10,
            max_paths_total=1,
        ),
        side="A",
    )
    assert len(path_capped.paths) == 1
    assert "max_paths_total" in path_capped.truncation_reasons

    fake_paths = _FakeEuropePMC(
        references={
            "101": [_record("201")],
            "102": [_record("201")],
        }
    )
    per_target = _chaser(fake_paths).chase(
        ["101", "102"],
        constraints=CitationChaseConstraints(
            directions=frozenset({"references"}),
            max_hops=1,
            max_results_per_seed=10,
            max_paths_per_target=1,
        ),
        side="A",
    )
    assert len([path for path in per_target.paths if path.target_pmid == "201"]) == 1
    assert "max_paths_per_target" in per_target.truncation_reasons


def test_chaser_records_partial_results_on_source_error_and_cancellation() -> None:
    fake = _FakeEuropePMC(
        references={"101": [_record("102")]},
        citations={"106": [_record("107")]},
        errors={
            ("references", "101"): SourceError("references down"),
            ("citations", "101"): SourceError("citations down"),
        },
    )
    result = _chaser(fake).chase(
        ["101"],
        constraints=CitationChaseConstraints(directions=frozenset({"references", "citations"})),
        side="A",
    )
    assert result.candidates == []
    assert result.errors == [
        "citations:101:citations down",
        "references:101:references down",
    ]
    assert result.queried_pmids == []

    partial_fake = _FakeEuropePMC(
        references={"101": [_record("102")]},
        errors={("citations", "101"): SourceError("citations down")},
    )
    partial = _chaser(partial_fake).chase(["101"], constraints=CitationChaseConstraints())
    assert partial.candidates == ["102"]
    assert partial.errors == ["citations:101:citations down"]
    assert partial.queried_pmids == []

    token = CancellationToken()
    cancelled_fake = _FakeEuropePMC(
        references={"101": [_record("102")]},
        citations={"101": [_record("103")]},
        on_call=lambda _kind, _pmid: token.cancel(),
    )
    with pytest.raises(PipelineCancelledError):
        _chaser(cancelled_fake, token=token).chase(["101"], constraints=CitationChaseConstraints())
    assert len(cancelled_fake.calls) == 1


def test_chaser_with_no_roots_or_directions_returns_empty() -> None:
    fake = _FakeEuropePMC(references={"101": [_record("102")]})
    assert _chaser(fake).chase([], constraints=CitationChaseConstraints()).candidates == []
    disabled = _chaser(fake).chase(
        ["101"],
        constraints=CitationChaseConstraints(directions=frozenset(), chase_entity_roots=True),
    )
    assert disabled.candidates == []
    assert fake.calls == []


def test_find_cross_corpus_paths_connects_sides_with_traceable_steps() -> None:
    edges = [
        CitationEdge(
            citing_pmid="101",
            cited_pmid="301",
            discovered_via="references",
            queried_pmid="101",
            first_hop=1,
            first_root_pmid="101",
        ),
        CitationEdge(
            citing_pmid="301",
            cited_pmid="401",
            discovered_via="references",
            queried_pmid="301",
            first_hop=2,
            first_root_pmid="101",
        ),
        CitationEdge(
            citing_pmid="201",
            cited_pmid="101",
            discovered_via="citations",
            queried_pmid="101",
            first_hop=1,
            first_root_pmid="101",
        ),
        CitationEdge(
            citing_pmid="999",
            cited_pmid="998",
            discovered_via="references",
            queried_pmid="999",
            first_hop=1,
            first_root_pmid="999",
        ),
    ]

    paths = find_cross_corpus_paths(
        edges,
        pmids_a=["101"],
        pmids_c=["201", "401"],
        max_paths=10,
    )

    assert len(paths) == 2
    by_target = {path.target_pmid: path for path in paths}
    assert by_target["201"].depth == 1
    assert [step.direction for step in by_target["201"].steps] == ["citations"]
    assert by_target["201"].steps[0].citing_pmid == "201"
    assert by_target["201"].steps[0].cited_pmid == "101"
    assert by_target["401"].depth == 2
    assert by_target["401"].nodes == ["101", "301", "401"]
    assert [step.direction for step in by_target["401"].steps] == [
        "references",
        "references",
    ]
    assert all(path.path_kind == "cross_corpus" and path.side == "A" for path in paths)

    limited = find_cross_corpus_paths(
        edges,
        pmids_a=["101"],
        pmids_c=["201", "401"],
        max_paths=1,
        max_depth=1,
    )
    assert len(limited) == 1
    assert limited[0].target_pmid == "201"
    assert find_cross_corpus_paths(edges, pmids_a=[], pmids_c=["201"], max_paths=5) == []


def test_discovery_path_validation_and_step_model() -> None:
    step = CitationStep(
        from_pmid="101",
        to_pmid="102",
        direction="references",
        citing_pmid="101",
        cited_pmid="102",
    )
    assert step.direction == "references"
