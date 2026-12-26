"""Tests for co-citation, bibliographic-coupling, and embedding Similar Work."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from pydantic import ValidationError
from sqlalchemy.engine import Engine

from synapse.cancellation import CancellationToken, PipelineCancelledError
from synapse.clients.base import SourceError
from synapse.clients.models import CitationRecord
from synapse.core.embeddings import CachedEmbeddingService
from synapse.core.similar_work import (
    SimilarWorkConstraints,
    SimilarWorkFinder,
    fuse_similar_candidates,
    parse_similar_work_methods,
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


def _record(pmid: str | None, *, year: int | None = 2020) -> CitationRecord:
    normalized = pmid or "PPR1"
    return CitationRecord(
        source="MED" if pmid is not None else "PPR",
        id=normalized,
        pmid=pmid,
        title=f"Paper {normalized}",
        pub_year=year,
        doi=f"10.1000/{normalized}" if pmid is not None else None,
    )


def _finder(
    fake: _FakeEuropePMC | None = None,
    *,
    token: CancellationToken | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> SimilarWorkFinder:
    return SimilarWorkFinder(
        fake,  # type: ignore[arg-type]
        cancel_token=token,
        embed_fn=embed_fn,
    )


def test_constraints_defaults_validation_and_mode_enablement() -> None:
    constraints = SimilarWorkConstraints()
    assert constraints.enabled is None
    assert constraints.methods == frozenset({"bibliographic_coupling", "co_citation"})
    assert constraints.max_anchors_per_side == 10
    assert constraints.max_neighbors_per_anchor == 50
    assert constraints.max_two_hop_lookups_per_side == 100
    assert constraints.max_candidates_per_side == 100
    assert constraints.max_candidates_total == 200
    assert constraints.min_shared_neighbors == 1
    assert constraints.max_evidence_neighbors == 5
    assert constraints.embedding_weight == 0.5
    assert constraints.enabled_for_mode("seed_papers") is True
    assert constraints.enabled_for_mode("hybrid") is True
    assert constraints.enabled_for_mode("entity_pair") is False
    assert SimilarWorkConstraints(enabled=True).enabled_for_mode("entity_pair") is True
    assert SimilarWorkConstraints(enabled=False).enabled_for_mode("seed_papers") is False

    with pytest.raises(ValidationError):
        SimilarWorkConstraints(max_anchors_per_side=0)
    with pytest.raises(ValidationError):
        SimilarWorkConstraints(max_two_hop_lookups_per_side=-1)
    with pytest.raises(ValidationError):
        SimilarWorkConstraints(embedding_batch_size=0)


def test_parse_similar_work_methods() -> None:
    assert parse_similar_work_methods("both") == frozenset(
        {"bibliographic_coupling", "co_citation"}
    )
    assert parse_similar_work_methods("none") == frozenset()
    assert parse_similar_work_methods("") == frozenset()
    assert parse_similar_work_methods("all") == frozenset(
        {"bibliographic_coupling", "co_citation", "embedding"}
    )
    assert parse_similar_work_methods("co-citation,embedding") == frozenset(
        {"co_citation", "embedding"}
    )
    assert parse_similar_work_methods("bc,cc") == frozenset(
        {"bibliographic_coupling", "co_citation"}
    )
    with pytest.raises(ValueError, match="similar methods"):
        parse_similar_work_methods("unsupported")


def test_bibliographic_coupling_discovers_shared_reference_candidates() -> None:
    fake = _FakeEuropePMC(
        references={
            "101": [_record("201"), _record("202"), _record("201")],
        },
        citations={
            "201": [_record("103"), _record("104"), _record("101")],
            "202": [_record("103"), _record("105"), _record(None)],
        },
    )

    result = _finder(fake).find_citation(
        ["101"],
        constraints=SimilarWorkConstraints(
            methods=frozenset({"bibliographic_coupling"}),
            min_shared_neighbors=1,
        ),
        side="A",
    )

    assert result.anchors == ["101"]
    assert result.side == "A"
    assert result.lookups == 3
    assert result.raw_records == 9
    assert result.skipped_no_pmid == 1
    assert result.filtered_by_date_bounds == 0
    assert result.errors == []
    assert result.truncation_reasons == []
    assert result.truncated is False

    by_pmid = {candidate.candidate_pmid: candidate for candidate in result.candidates}
    assert list(by_pmid) == ["103", "104", "105"]
    top = by_pmid["103"]
    assert top.method == "bibliographic_coupling"
    assert top.anchor_pmid == "101"
    assert top.anchor_pmids == ["101"]
    assert top.score == pytest.approx(1.0)
    assert top.shared_neighbor_count == 2
    assert top.shared_neighbors == ["201", "202"]
    assert top.component_scores["raw_shared"] == 2.0
    assert top.component_scores["anchor_neighbor_count"] == 2.0
    assert top.component_scores["supporting_anchors"] == 1.0
    assert by_pmid["104"].shared_neighbors == ["201"]
    assert by_pmid["105"].shared_neighbors == ["202"]
    assert [candidate.rank for candidate in result.candidates] == [1, 2, 3]

    edges = {(edge.citing_pmid, edge.cited_pmid): edge for edge in result.edges}
    assert ("101", "201") in edges
    assert ("101", "202") in edges
    assert ("103", "201") in edges
    assert ("103", "202") in edges
    assert edges[("101", "201")].first_hop == 1
    assert edges[("103", "201")].first_hop == 2
    assert edges[("103", "201")].first_root_pmid == "101"
    assert edges[("103", "201")].record_metadata["title"] == "Paper 103"


def test_co_citation_discovers_papers_cited_together() -> None:
    fake = _FakeEuropePMC(
        citations={
            "101": [_record("301"), _record("302"), _record("301")],
        },
        references={
            "301": [_record("101"), _record("201"), _record("202")],
            "302": [_record("101"), _record("201"), _record("203")],
        },
    )

    result = _finder(fake).find_citation(
        ["101"],
        constraints=SimilarWorkConstraints(methods=frozenset({"co_citation"})),
        side="C",
    )

    by_pmid = {candidate.candidate_pmid: candidate for candidate in result.candidates}
    assert list(by_pmid) == ["201", "202", "203"]
    assert by_pmid["201"].method == "co_citation"
    assert by_pmid["201"].side == "C"
    assert by_pmid["201"].score == pytest.approx(1.0)
    assert by_pmid["201"].shared_neighbors == ["301", "302"]
    assert by_pmid["202"].score == pytest.approx(0.5)
    assert by_pmid["203"].score == pytest.approx(0.5)
    edges = {(edge.citing_pmid, edge.cited_pmid): edge for edge in result.edges}
    assert ("301", "101") in edges
    assert ("301", "201") in edges
    assert edges[("301", "201")].first_hop == 2


def test_multi_anchor_support_aggregation_and_fusion() -> None:
    fake = _FakeEuropePMC(
        references={
            "101": [_record("201")],
            "102": [_record("201"), _record("202")],
        },
        citations={
            "201": [_record("103"), _record("104")],
            "202": [_record("103")],
        },
    )
    constraints = SimilarWorkConstraints(
        methods=frozenset({"bibliographic_coupling"}),
        min_shared_neighbors=1,
    )
    result = _finder(fake).find_citation(
        ["102", "101"],
        constraints=constraints,
        side="A",
    )
    by_pmid = {candidate.candidate_pmid: candidate for candidate in result.candidates}
    # 103 is coupled to both anchors and keeps the best tie-broken anchor/support.
    assert by_pmid["103"].anchor_pmids == ["101", "102"]
    assert by_pmid["103"].anchor_pmid == "101"
    assert by_pmid["103"].score == pytest.approx(1.0)
    assert by_pmid["103"].component_scores["supporting_anchors"] == 2.0

    # Fusion adds per-method weighted scores into candidate-level ranking.
    from synapse.core.similar_work import SimilarWorkCandidate

    rows = [
        SimilarWorkCandidate(
            side="A",
            anchor_pmid="101",
            anchor_pmids=["101"],
            candidate_pmid="103",
            method="bibliographic_coupling",
            score=0.8,
            shared_neighbor_count=2,
            shared_neighbors=["201", "202"],
        ),
        SimilarWorkCandidate(
            side="A",
            anchor_pmid="101",
            anchor_pmids=["101"],
            candidate_pmid="103",
            method="co_citation",
            score=0.5,
            shared_neighbor_count=1,
            shared_neighbors=["301"],
        ),
        SimilarWorkCandidate(
            side="A",
            anchor_pmid="102",
            anchor_pmids=["102"],
            candidate_pmid="104",
            method="bibliographic_coupling",
            score=0.6,
            shared_neighbor_count=1,
            shared_neighbors=["201"],
        ),
    ]
    fused = fuse_similar_candidates(
        rows,
        constraints=SimilarWorkConstraints(
            methods=frozenset({"bibliographic_coupling", "co_citation"}),
            bibliographic_coupling_weight=1.0,
            co_citation_weight=0.5,
        ),
    )
    assert [candidate.candidate_pmid for candidate in fused] == ["103", "104"]
    assert fused[0].score == pytest.approx(1.05)
    assert fused[0].methods == ["bibliographic_coupling", "co_citation"]
    assert fused[0].component_scores == {
        "bibliographic_coupling": 0.8,
        "co_citation": 0.5,
    }
    assert fused[0].shared_neighbor_count == 3
    assert fused[0].shared_neighbors == ["201", "202", "301"]
    assert fused[1].methods == ["bibliographic_coupling"]


def test_lookup_candidate_date_and_error_budgets() -> None:
    fake = _FakeEuropePMC(
        references={
            "101": [_record("201"), _record("202")],
        },
        citations={
            "201": [_record("103", year=2010), _record("104", year=1990)],
            "202": [_record("105", year=1990)],
        },
    )
    date_filtered = _finder(fake).find_citation(
        ["101"],
        constraints=SimilarWorkConstraints(
            methods=frozenset({"bibliographic_coupling"}),
            max_two_hop_lookups_per_side=10,
        ),
        side="A",
        year_allowed=lambda year: year is None or year < 2000,
    )
    assert [c.candidate_pmid for c in date_filtered.candidates] == ["104", "105"]
    assert date_filtered.filtered_by_date_bounds == 1

    capped = _finder(fake).find_citation(
        ["101"],
        constraints=SimilarWorkConstraints(
            methods=frozenset({"bibliographic_coupling"}),
            max_neighbors_per_anchor=1,
            max_two_hop_lookups_per_side=1,
        ),
        side="A",
    )
    assert capped.lookups == 1
    assert "per_lookup_limit" in capped.truncation_reasons
    assert "max_two_hop_lookups_per_side" in capped.truncation_reasons
    assert capped.truncated is True

    small = _finder(fake).find_citation(
        ["101"],
        constraints=SimilarWorkConstraints(
            methods=frozenset({"bibliographic_coupling"}),
            max_candidates_per_side=1,
        ),
        side="A",
    )
    assert len(small.candidates) == 1
    assert "max_candidates_per_side" in small.truncation_reasons

    failing = _FakeEuropePMC(
        references={"101": [_record("201"), _record("202")]},
        citations={"201": [_record("103")], "202": [_record("104")]},
        errors={("citations", "201"): SourceError("boom")},
    )
    partial = _finder(failing).find_citation(
        ["101"],
        constraints=SimilarWorkConstraints(
            methods=frozenset({"bibliographic_coupling"}),
        ),
        side="A",
    )
    assert [c.candidate_pmid for c in partial.candidates] == ["104"]
    assert partial.errors == ["citations:201:boom"]

    token = CancellationToken()
    cancelling = _FakeEuropePMC(
        references={"101": [_record("201")]},
        on_call=lambda _kind, _pmid: token.cancel(),
    )
    with pytest.raises(PipelineCancelledError):
        _finder(cancelling, token=token).find_citation(
            ["101"],
            constraints=SimilarWorkConstraints(
                methods=frozenset({"bibliographic_coupling"}),
            ),
        )
    assert len(cancelling.calls) == 1


def test_embedding_similarity_and_combined_find() -> None:
    vector_map = {
        "alpha": [1.0, 0.0],
        "beta": [0.0, 1.0],
        "near alpha": [1.0, 0.0],
        "near beta": [0.0, 1.0],
        "partial alpha": [0.7, 0.7],
        "diagonal": [0.7, 0.7],
    }

    def fake_embed(texts: list[str]) -> list[list[float]]:
        return [vector_map[text] for text in texts]

    finder = _finder(embed_fn=fake_embed)
    constraints = SimilarWorkConstraints(
        methods=frozenset({"embedding"}),
        min_similarity_score=0.5,
        embedding_batch_size=2,
    )
    result = finder.find_embeddings(
        {"101": "alpha", "102": "beta"},
        {
            "201": "near alpha",
            "202": "near beta",
            "203": "diagonal",
            "101": "alpha",
        },
        constraints=constraints,
        side="A",
    )
    assert result.embedding_used is True
    assert result.errors == []
    by_pmid = {candidate.candidate_pmid: candidate for candidate in result.candidates}
    assert set(by_pmid) == {"201", "202", "203"}
    assert by_pmid["201"].score == pytest.approx(1.0)
    assert by_pmid["201"].anchor_pmid == "101"
    assert by_pmid["201"].anchor_pmids == ["101"]
    assert by_pmid["203"].score == pytest.approx(0.707107, abs=1e-6)
    assert by_pmid["203"].anchor_pmid == "101"
    assert by_pmid["203"].method == "embedding"

    no_embedder = _finder().find_embeddings(
        {"101": "alpha"},
        {"201": "near alpha"},
        constraints=constraints,
    )
    assert no_embedder.candidates == []

    bad_embedder = _finder(embed_fn=lambda texts: [[1.0]]).find_embeddings(
        {"101": "alpha"},
        {"201": "near alpha"},
        constraints=constraints,
    )
    assert bad_embedder.errors == [
        "embedding:embedding provider returned a mismatched number of vectors"
    ]

    fake = _FakeEuropePMC(
        references={"101": [_record("299")]},
        citations={"299": [_record("201"), _record("101")]},
    )
    combined = SimilarWorkFinder(
        fake,  # type: ignore[arg-type]
        embed_fn=fake_embed,
    ).find(
        ["101"],
        constraints=SimilarWorkConstraints(
            methods=frozenset({"bibliographic_coupling", "embedding"}),
            embedding_weight=0.25,
        ),
        side="A",
        anchor_texts={"101": "alpha"},
        candidate_texts={"201": "near alpha", "202": "partial alpha"},
    )
    fused = fuse_similar_candidates(
        combined.candidates,
        constraints=SimilarWorkConstraints(
            methods=frozenset({"bibliographic_coupling", "embedding"}),
            embedding_weight=0.25,
        ),
    )
    by_pmid = {candidate.candidate_pmid: candidate for candidate in fused}
    assert by_pmid["201"].methods == ["bibliographic_coupling", "embedding"]
    assert by_pmid["201"].score == pytest.approx(1.25)
    assert by_pmid["202"].methods == ["embedding"]
    assert by_pmid["202"].score == pytest.approx(0.25 * 0.707107, abs=1e-6)


def test_embedding_similarity_reuses_cached_service_vectors(engine: Engine) -> None:
    calls: list[list[str]] = []
    vector_map = {
        "alpha": [1.0, 0.0],
        "near alpha": [1.0, 0.0],
        "near alpha changed": [0.9, 0.1],
    }

    def fake_embed(texts: list[str]) -> list[list[float]]:
        calls.append(list(texts))
        return [vector_map[text] for text in texts]

    service = CachedEmbeddingService(embedder=fake_embed, engine=engine, model="embed-v1")
    constraints = SimilarWorkConstraints(
        methods=frozenset({"embedding"}),
        min_similarity_score=0.5,
    )
    first = SimilarWorkFinder(embedding_service=service).find_embeddings(
        {"101": "alpha"},
        {"201": "near alpha"},
        constraints=constraints,
        side="A",
    )
    assert first.errors == []
    assert first.embedding_used is True
    assert [candidate.candidate_pmid for candidate in first.candidates] == ["201"]
    assert calls == [["alpha", "near alpha"]]

    # A fresh finder/service sharing the DB cache makes no provider call.
    second = SimilarWorkFinder(
        embedding_service=CachedEmbeddingService(
            embedder=fake_embed,
            engine=engine,
            model="embed-v1",
        )
    ).find_embeddings(
        {"101": "alpha"},
        {"201": "near alpha"},
        constraints=constraints,
        side="A",
    )
    assert second.errors == []
    assert [candidate.candidate_pmid for candidate in second.candidates] == ["201"]
    assert calls == [["alpha", "near alpha"]]

    # Changed candidate content invalidates only that target's cache entry.
    third = SimilarWorkFinder(embedding_service=service).find_embeddings(
        {"101": "alpha"},
        {"201": "near alpha changed"},
        constraints=constraints,
        side="A",
    )
    assert third.errors == []
    assert [candidate.candidate_pmid for candidate in third.candidates] == ["201"]
    assert calls == [["alpha", "near alpha"], ["near alpha changed"]]

    failing_service = CachedEmbeddingService(
        embedder=lambda texts: (_ for _ in ()).throw(RuntimeError("provider down")),
        engine=engine,
        model="embed-failing",
    )
    failed = SimilarWorkFinder(embedding_service=failing_service).find_embeddings(
        {"101": "alpha"},
        {"201": "near alpha"},
        constraints=constraints,
    )
    assert failed.candidates == []
    assert failed.errors == ["embedding:provider down"]
    assert failed.embedding_used is False


def test_finder_skips_roots_self_invalid_and_handles_no_client() -> None:
    fake = _FakeEuropePMC(
        references={"101": [_record("101"), _record(None), _record("201")]},
        citations={"201": [_record("101"), _record("103")]},
    )
    result = _finder(fake).find_citation(
        ["101"],
        constraints=SimilarWorkConstraints(methods=frozenset({"bibliographic_coupling"})),
        side="A",
    )
    assert [c.candidate_pmid for c in result.candidates] == ["103"]
    assert result.skipped_no_pmid == 1

    empty = SimilarWorkFinder(None).find_citation(
        ["101"], constraints=SimilarWorkConstraints(), side="A"
    )
    assert empty.candidates == []
    assert empty.edges == []
    assert empty.anchors == ["101"]

    disabled = _finder(fake).find_citation(
        ["101"],
        constraints=SimilarWorkConstraints(methods=frozenset()),
    )
    assert disabled.candidates == []
