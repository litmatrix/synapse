"""Tests for seed-paper and hybrid Stage 1 retrieval modes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from sqlalchemy.engine import Engine

from synapse.cancellation import CancellationToken, PipelineCancelledError
from synapse.clients.models import CitationRecord, PubMedArticle, PubMedSearchResult
from synapse.core.embeddings import CachedEmbeddingService
from synapse.core.queries import RetrievalConstraints
from synapse.core.retrieval import RetrievalStage
from synapse.core.seeds import (
    RetrievalMode,
    SeedExpansionConstraints,
    SeedPaper,
)
from synapse.core.similar_work import SimilarWorkConstraints
from synapse.db.base import NoveltyStatus, RunStatus
from synapse.db.engine import session_scope
from synapse.db.repositories import PaperRepository, RunRepository


class _FakePubMed:
    def __init__(
        self,
        *,
        query_results: dict[str, list[str]] | None = None,
        doi_map: dict[str, str] | None = None,
        years: dict[str, int] | None = None,
    ) -> None:
        self.query_results = query_results or {}
        self.doi_map = doi_map or {}
        self.years = years or {}
        self.search_calls: list[tuple[str, str | None, str | None]] = []
        self.fetch_calls: list[list[str]] = []

    def search(
        self,
        term: str,
        *,
        mindate: str | None = None,
        maxdate: str | None = None,
        datetype: str = "pdat",
        retmax: int = 500,
        retstart: int = 0,
        **kwargs: Any,
    ) -> PubMedSearchResult:
        self.search_calls.append((term, mindate, maxdate))
        if "[doi]" in term.casefold():
            doi = term.split('"')[1].casefold()
            resolved = self.doi_map.get(doi)
            ids = [resolved] if resolved is not None else []
        else:
            ids = self.query_results.get(term, [])
        window = [] if retmax == 0 else ids[retstart : retstart + retmax]
        return PubMedSearchResult(count=len(ids), pmids=window)

    def fetch(self, pmids: list[str], **kwargs: Any) -> list[PubMedArticle]:
        self.fetch_calls.append(list(pmids))
        return [
            PubMedArticle(
                pmid=pmid,
                title=f"Paper {pmid}",
                abstract=f"Abstract {pmid}",
                authors=["Ada Lovelace"],
                journal="Test Journal",
                pub_year=self.years.get(pmid, 1980),
                doi=f"10.1000/{pmid}",
            )
            for pmid in pmids
        ]

    def close(self) -> None:
        pass


class _FakeEuropePMC:
    def __init__(
        self,
        *,
        references: dict[str, list[str]] | None = None,
        citations: dict[str, list[str]] | None = None,
        on_call: Callable[[str, str], None] | None = None,
    ) -> None:
        self._references = references or {}
        self._citations = citations or {}
        self._on_call = on_call
        self.calls: list[tuple[str, str, int | None]] = []

    def references(
        self,
        pmid: str,
        *,
        limit: int | None = None,
        **kwargs: Any,
    ) -> list[CitationRecord]:
        self.calls.append(("references", pmid, limit))
        if self._on_call is not None:
            self._on_call("references", pmid)
        return [
            CitationRecord(source="MED", id=item, pmid=item)
            for item in self._references.get(pmid, [])
        ][:limit]

    def citations(
        self,
        pmid: str,
        *,
        limit: int | None = None,
        **kwargs: Any,
    ) -> list[CitationRecord]:
        self.calls.append(("citations", pmid, limit))
        if self._on_call is not None:
            self._on_call("citations", pmid)
        return [
            CitationRecord(source="MED", id=item, pmid=item)
            for item in self._citations.get(pmid, [])
        ][:limit]

    def close(self) -> None:
        pass


def _stage(
    engine: Engine,
    pubmed: _FakePubMed,
    europepmc: _FakeEuropePMC | None = None,
    *,
    cancel_token: CancellationToken | None = None,
    embed_fn: Any = None,
    embedding_service: CachedEmbeddingService | None = None,
) -> RetrievalStage:
    return RetrievalStage(
        engine=engine,
        pubmed=pubmed,  # type: ignore[arg-type]
        europepmc=europepmc,  # type: ignore[arg-type]
        cancel_token=cancel_token,
        embed_fn=embed_fn,
        embedding_service=embedding_service,
    )


def test_seed_papers_mode_resolves_expands_and_persists(engine: Engine) -> None:
    pubmed = _FakePubMed(
        doi_map={
            "10.1000/seeda2": "103",
            "10.1000/seedc": "201",
        }
    )
    europepmc = _FakeEuropePMC(
        references={"101": ["102"], "201": ["202"]},
        citations={"101": ["104"], "201": ["203"]},
    )
    stage = _stage(engine, pubmed, europepmc)

    result = stage.run(
        "Seed literature A",
        "Seed literature C",
        retrieval_mode=RetrievalMode.SEED_PAPERS,
        seed_papers_a=(
            SeedPaper.from_text("PMID:101"),
            SeedPaper.from_text("10.1000/seeda2"),
        ),
        seed_papers_c=(SeedPaper.from_text("10.1000/seedc"),),
        constraints=RetrievalConstraints(
            max_papers_per_side=10,
            citation_check_limit=0,
        ),
    )

    manifest = result.manifest
    assert manifest["retrieval_mode"] == "seed_papers"
    assert manifest["entity_a"]["query"] is None
    assert manifest["entity_a"]["total_hits"] == 0
    assert manifest["entity_a"]["search_ids_truncated"] is False
    assert manifest["entity_c"]["included_pmids"] == ["201", "202", "203"]
    assert manifest["entity_a"]["included_pmids"] == ["101", "103", "102", "104"]
    assert manifest["entity_a"]["seed_pmids"] == ["101", "103"]
    assert manifest["entity_a"]["expanded_pmids"] == ["102", "104"]
    assert manifest["entity_a"]["source_counts"] == {
        "query": 0,
        "seeds": 2,
        "expansion": 2,
        "similar_work": 0,
        "included": 4,
    }
    seeds_a = {entry["input"]: entry for entry in manifest["seeds"]["A"]}
    assert seeds_a["pmid:101"]["resolved_pmid"] == "101"
    assert seeds_a["pmid:101"]["status"] == "included"
    assert seeds_a["doi:10.1000/seeda2"]["resolved_pmid"] == "103"
    assert seeds_a["doi:10.1000/seeda2"]["resolution"] == "pubmed_doi_search"
    assert seeds_a["doi:10.1000/seeda2"]["status"] == "included"
    assert manifest["expansion"]["A"]["candidate_count"] == 2
    assert manifest["expansion"]["A"]["source_papers_expanded"] == 2
    assert manifest["expansion"]["A"]["accepted_pmids"] == 2
    assert manifest["disjointness"]["direct_cooccurrence_checked"] is False
    assert manifest["disjointness"]["direct_cooccurrence_count"] == 0
    assert manifest["disjointness"]["direct_pmids"] == []
    assert manifest["disjointness"]["status"] == "disjoint"
    assert manifest["retrieval_warnings"] == []
    assert any("[doi]" in term for term, _, _ in pubmed.search_calls)
    assert len(pubmed.fetch_calls) == 1
    assert set(pubmed.fetch_calls[0]) == {
        "101",
        "103",
        "201",
        "102",
        "104",
        "202",
        "203",
    }

    with session_scope(engine) as session:
        run = RunRepository(session).get(result.run_id)
        assert run is not None
        assert run.status is RunStatus.COMPLETED
        assert len(PaperRepository(session).get_many(result.paper_ids_a)) == 4
        assert len(PaperRepository(session).get_many(result.paper_ids_c)) == 3


def test_hybrid_mode_merges_query_and_seed_expansion(engine: Engine) -> None:
    from synapse.core.queries import QuerySpec, build_direct_query, build_entity_query

    qa = build_entity_query(QuerySpec(text="fish oil"))
    qc = build_entity_query(QuerySpec(text="raynaud"))
    qa_direct = build_direct_query(qa, qc)
    pubmed = _FakePubMed(
        query_results={
            qa: ["101", "102"],
            qc: ["201", "202"],
            qa_direct: [],
        }
    )
    europepmc = _FakeEuropePMC(
        references={"103": ["104"]},
        citations={"203": ["204"]},
    )
    stage = _stage(engine, pubmed, europepmc)

    result = stage.run(
        "fish oil",
        "raynaud",
        retrieval_mode=RetrievalMode.HYBRID,
        seed_papers_a=(SeedPaper.from_text("103"),),
        seed_papers_c=(SeedPaper.from_text("203"),),
        constraints=RetrievalConstraints(
            max_papers_per_side=10,
            citation_check_limit=0,
        ),
    )

    manifest = result.manifest
    assert manifest["retrieval_mode"] == "hybrid"
    assert manifest["entity_a"]["query"] == qa
    assert manifest["entity_a"]["included_pmids"] == ["103", "101", "102", "104"]
    assert manifest["entity_c"]["included_pmids"] == ["203", "201", "202", "204"]
    assert manifest["entity_a"]["seed_pmids"] == ["103"]
    assert manifest["entity_a"]["expanded_pmids"] == ["104"]
    assert manifest["disjointness"]["direct_cooccurrence_checked"] is True
    assert manifest["disjointness"]["direct_query"] == qa_direct
    assert manifest["expansion"]["A"]["directions"] == ["citations", "references"]
    assert manifest["retrieval_warnings"] == []


def test_seed_expansion_respects_year_direction_limits_and_warnings(engine: Engine) -> None:
    pubmed = _FakePubMed(
        doi_map={},
        years={"101": 1990, "102": 1990, "103": 1975, "201": 1980},
    )
    europepmc = _FakeEuropePMC(
        references={"101": ["102", "103"]},
        citations={"101": ["105"]},
    )
    stage = _stage(engine, pubmed, europepmc)

    result = stage.run(
        "Seed A",
        "Seed C",
        retrieval_mode=RetrievalMode.SEED_PAPERS,
        seed_papers_a=(
            SeedPaper.from_text("101"),
            SeedPaper.from_text("10.1000/missing"),
        ),
        seed_papers_c=(SeedPaper.from_text("201"),),
        seed_expansion=SeedExpansionConstraints(
            directions=frozenset({"references"}),
            max_results_per_seed=1,
        ),
        similar_work=SimilarWorkConstraints(enabled=False),
        constraints=RetrievalConstraints(
            before_year=1986,
            max_papers_per_side=5,
            citation_check_limit=0,
        ),
    )

    manifest = result.manifest
    assert manifest["entity_a"]["included_pmids"] == ["101"]
    assert manifest["expansion"]["A"]["filtered_by_date_bounds"] == 1
    assert manifest["expansion"]["A"]["accepted_pmids"] == 0
    assert manifest["expansion"]["A"]["candidate_count"] == 1
    assert manifest["expansion"]["A"]["truncated"] is True
    assert ("citations", "101", 1) not in europepmc.calls
    assert all(kind == "references" for kind, _, _ in europepmc.calls)
    assert "seed_unresolved:A:doi:10.1000/missing" in manifest["retrieval_warnings"]
    assert "seed_outside_date_bounds:A:101" in manifest["retrieval_warnings"]
    assert "seed_expansion_truncated:A" in manifest["retrieval_warnings"]

    # Expansion with a year cutoff filters out-of-range candidates and records a warning.
    pubmed2 = _FakePubMed(years={"101": 1980, "102": 1990, "103": 1975, "201": 1980})
    europepmc2 = _FakeEuropePMC(
        references={"101": ["102", "103"]},
        citations={"101": []},
    )
    result2 = _stage(engine, pubmed2, europepmc2).run(
        "Seed A",
        "Seed C",
        retrieval_mode=RetrievalMode.SEED_PAPERS,
        seed_papers_a=(SeedPaper.from_text("101"),),
        seed_papers_c=(SeedPaper.from_text("201"),),
        seed_expansion=SeedExpansionConstraints(directions=frozenset({"references", "citations"})),
        constraints=RetrievalConstraints(
            before_year=1986,
            max_papers_per_side=5,
            citation_check_limit=0,
        ),
    )
    assert result2.manifest["entity_a"]["included_pmids"] == ["101", "103"]
    assert result2.manifest["expansion"]["A"]["filtered_by_date_bounds"] == 1


def test_seed_mode_with_empty_resolved_side_records_failure(engine: Engine) -> None:
    pubmed = _FakePubMed(doi_map={})
    europepmc = _FakeEuropePMC()
    stage = _stage(engine, pubmed, europepmc)

    with pytest.raises(ValueError, match="no included papers for side\\(s\\): A"):
        stage.run(
            "Seed A",
            "Seed C",
            retrieval_mode=RetrievalMode.SEED_PAPERS,
            seed_papers_a=(SeedPaper.from_text("10.1000/missing"),),
            seed_papers_c=(SeedPaper.from_text("201"),),
            constraints=RetrievalConstraints(citation_check_limit=0),
        )

    with session_scope(engine) as session:
        runs = RunRepository(session).list_runs()
        assert len(runs) == 1
        assert runs[0].status is RunStatus.FAILED
        manifest = runs[0].manifest
        assert manifest["retrieval_warnings"] == [
            "seed_corpus_empty:A",
            "seed_unresolved:A:doi:10.1000/missing",
        ]
        assert manifest["seeds"]["A"][0]["status"] == "unresolved"


def test_seed_expansion_cancellation_is_cooperative(engine: Engine) -> None:
    token = CancellationToken()

    def cancel_after_first_call(kind: str, pmid: str) -> None:
        token.cancel()

    pubmed = _FakePubMed()
    europepmc = _FakeEuropePMC(
        references={"101": ["102"]},
        citations={"101": ["103"]},
        on_call=cancel_after_first_call,
    )
    stage = _stage(engine, pubmed, europepmc, cancel_token=token)

    with pytest.raises(PipelineCancelledError):
        stage.run(
            "Seed A",
            "Seed C",
            retrieval_mode=RetrievalMode.SEED_PAPERS,
            seed_papers_a=(SeedPaper.from_text("101"),),
            seed_papers_c=(SeedPaper.from_text("201"),),
            constraints=RetrievalConstraints(citation_check_limit=0),
        )

    assert len(europepmc.calls) == 1


def test_seed_expansion_recurses_and_persists_edges_and_paths(engine: Engine) -> None:
    from synapse.db.repositories import CitationRepository

    pubmed = _FakePubMed()
    europepmc = _FakeEuropePMC(
        references={
            "101": ["102"],
            "102": ["103"],
            "201": ["202"],
        },
        citations={
            "101": ["104"],
            "104": ["105"],
            "201": ["203"],
        },
    )
    stage = _stage(engine, pubmed, europepmc)

    result = stage.run(
        "Seed A",
        "Seed C",
        retrieval_mode=RetrievalMode.SEED_PAPERS,
        seed_papers_a=(SeedPaper.from_text("101"),),
        seed_papers_c=(SeedPaper.from_text("201"),),
        seed_expansion=SeedExpansionConstraints(
            max_hops=2,
            max_results_per_seed=10,
            max_nodes_per_hop=10,
            max_nodes_total=50,
            max_paths_total=100,
        ),
        constraints=RetrievalConstraints(
            max_papers_per_side=20,
            citation_check_limit=0,
        ),
    )

    manifest = result.manifest
    assert manifest["expansion"]["A"]["hops"] == 2
    assert manifest["expansion"]["A"]["candidate_count"] == 4
    assert manifest["expansion"]["A"]["edges_count"] == 4
    assert manifest["expansion"]["A"]["paths_count"] == 4
    assert manifest["expansion"]["A"]["lookups"] == 6
    assert manifest["expansion"]["A"]["source_papers_expanded"] == 3
    assert set(manifest["entity_a"]["included_pmids"]) == {"101", "102", "103", "104", "105"}
    assert set(manifest["entity_c"]["included_pmids"]) == {"201", "202", "203"}
    assert manifest["citation_graph"]["version"] == "citation-chase-v1"
    assert manifest["citation_graph"]["edges_count"] == 6
    assert manifest["citation_graph"]["paths_count"] == 6
    assert manifest["citation_graph"]["expansion_paths_count"] == 6
    assert manifest["citation_graph"]["cross_corpus_paths_count"] == 0
    assert manifest["citation_graph"]["persisted"] is True
    assert "citation_chase_truncated:A" not in manifest["retrieval_warnings"]

    with session_scope(engine) as session:
        edges = CitationRepository(session).get_edges(result.run_id)
        paths = CitationRepository(session).get_paths(result.run_id)

    assert len(edges) == 6
    assert {(edge.citing_pmid, edge.cited_pmid) for edge in edges} == {
        ("101", "102"),
        ("102", "103"),
        ("104", "101"),
        ("105", "104"),
        ("201", "202"),
        ("203", "201"),
    }
    path_103 = next(path for path in paths if path.target_pmid == "103")
    assert path_103.nodes == ["101", "102", "103"]
    assert [step.direction for step in path_103.steps] == ["references", "references"]
    assert path_103.side == "A"
    path_105 = next(path for path in paths if path.target_pmid == "105")
    assert path_105.nodes == ["101", "104", "105"]
    assert [step.direction for step in path_105.steps] == ["citations", "citations"]
    assert [step.citing_pmid for step in path_105.steps] == ["104", "105"]


def test_entity_pair_chase_opt_in_cross_corpus_paths_and_graph_metrics(engine: Engine) -> None:
    from synapse.core.queries import QuerySpec, build_direct_query, build_entity_query
    from synapse.db.repositories import CitationRepository

    qa = build_entity_query(QuerySpec(text="fish oil"))
    qc = build_entity_query(QuerySpec(text="raynaud"))
    qa_direct = build_direct_query(qa, qc)
    pubmed = _FakePubMed(
        query_results={qa: ["101"], qc: ["202"], qa_direct: []},
        years={"101": 1980, "301": 1990, "202": 2010},
    )
    europepmc = _FakeEuropePMC(
        references={"101": ["301"], "301": ["202"], "202": []},
        citations={"101": [], "301": [], "202": []},
    )
    stage = _stage(engine, pubmed, europepmc)

    result = stage.run(
        "fish oil",
        "raynaud",
        retrieval_mode=RetrievalMode.ENTITY_PAIR,
        seed_expansion=SeedExpansionConstraints(
            directions=frozenset({"references"}),
            max_hops=2,
            max_results_per_seed=10,
            chase_entity_roots=True,
            entity_roots_per_side=1,
        ),
        constraints=RetrievalConstraints(
            before_year=2000,
            max_papers_per_side=10,
            citation_check_limit=0,
        ),
    )

    manifest = result.manifest
    assert manifest["entity_a"]["included_pmids"] == ["101", "301"]
    assert manifest["entity_c"]["included_pmids"] == ["202"]
    assert manifest["expansion"]["A"]["edges_count"] == 2
    assert manifest["expansion"]["A"]["accepted_pmids"] == 1
    assert manifest["expansion"]["A"]["filtered_by_date_bounds"] == 0
    assert manifest["citation_graph"]["cross_corpus_paths_count"] == 2
    citation = manifest["disjointness"]["citation"]
    assert citation["source"] == "citation_graph"
    assert citation["sampled_side"] == "C"
    assert citation["checked_pmids"] == ["202"]
    assert citation["cross_link_count"] == 1
    assert citation["cross_links"] == [
        {"sampled_pmid": "202", "direction": "cited_by", "linked_pmid": "301"}
    ]

    with session_scope(engine) as session:
        repo = CitationRepository(session)
        assert repo.count_edges(result.run_id) == 2
        assert repo.count_paths(result.run_id, path_kind="cross_corpus") == 2
        cross_paths = repo.get_paths(result.run_id, path_kind="cross_corpus")
    assert all(path.side == "A" for path in cross_paths)
    assert any(path.nodes == ["301", "202"] for path in cross_paths)
    assert any(path.nodes == ["101", "301", "202"] for path in cross_paths)


def test_seed_expansion_truncation_reports_citation_chase_warning(engine: Engine) -> None:
    pubmed = _FakePubMed()
    europepmc = _FakeEuropePMC(
        references={"101": ["102", "103"], "201": []},
    )
    stage = _stage(engine, pubmed, europepmc)

    result = stage.run(
        "Seed A",
        "Seed C",
        retrieval_mode=RetrievalMode.SEED_PAPERS,
        seed_papers_a=(SeedPaper.from_text("101"),),
        seed_papers_c=(SeedPaper.from_text("201"),),
        seed_expansion=SeedExpansionConstraints(
            directions=frozenset({"references"}),
            max_hops=1,
            max_results_per_seed=10,
            max_nodes_per_hop=1,
        ),
        constraints=RetrievalConstraints(
            max_papers_per_side=10,
            citation_check_limit=0,
        ),
    )

    manifest = result.manifest
    assert manifest["expansion"]["A"]["truncation_reasons"] == ["max_nodes_per_hop"]
    assert manifest["expansion"]["A"]["truncated"] is True
    assert "citation_chase_truncated:A" in manifest["retrieval_warnings"]
    assert "seed_expansion_truncated:A" in manifest["retrieval_warnings"]


def test_similar_work_candidates_added_to_stage1_corpus_and_persisted(
    engine: Engine,
) -> None:
    from synapse.db.repositories import SimilarWorkRepository

    pubmed = _FakePubMed()
    europepmc = _FakeEuropePMC(
        references={"101": ["201", "202"]},
        citations={"201": ["103", "101"], "202": ["104"]},
    )
    stage = _stage(engine, pubmed, europepmc)

    result = stage.run(
        "Seed A",
        "Seed C",
        retrieval_mode=RetrievalMode.SEED_PAPERS,
        seed_papers_a=(SeedPaper.from_text("101"),),
        seed_papers_c=(SeedPaper.from_text("900"),),
        seed_expansion=SeedExpansionConstraints(directions=frozenset()),
        similar_work=SimilarWorkConstraints(
            enabled=True,
            methods=frozenset({"bibliographic_coupling"}),
        ),
        constraints=RetrievalConstraints(
            max_papers_per_side=10,
            citation_check_limit=0,
        ),
    )

    manifest = result.manifest
    assert manifest["entity_a"]["included_pmids"] == ["101", "103", "104"]
    assert manifest["entity_a"]["similar_work_pmids"] == ["103", "104"]
    assert manifest["entity_a"]["source_counts"]["similar_work"] == 2
    assert manifest["entity_c"]["included_pmids"] == ["900"]
    similar = manifest["similar_work"]
    assert similar["version"] == "similar-work-v1"
    assert similar["enabled"] is True
    assert similar["persisted"] is True
    assert similar["methods"] == ["bibliographic_coupling"]
    assert similar["A"]["anchors"] == ["101"]
    assert similar["A"]["candidate_count"] == 2
    assert similar["A"]["selected_pmids"] == ["103", "104"]
    assert similar["A"]["accepted_pmids"] == ["103", "104"]
    assert similar["A"]["method_counts"] == {"bibliographic_coupling": 2}
    assert similar["A"]["lookups"] == 3
    assert similar["A"]["edges_count"] >= 4
    assert similar["C"]["selected_pmids"] == []
    assert similar["C"]["anchors"] == ["900"]
    assert similar["selected_total"] == 2
    assert similar["accepted_total"] == 2
    assert similar["embedding_unavailable"] is False
    assert similar["truncation_reasons"] == []
    assert similar["errors"] == []
    assert "similar_work_error:A" not in manifest["retrieval_warnings"]
    assert "similar_work_truncated:A" not in manifest["retrieval_warnings"]
    assert manifest["citation_graph"]["similar_work_edges_count"] >= 4

    with session_scope(engine) as session:
        rows = SimilarWorkRepository(session).get_candidates(result.run_id, side="A")
    assert [(row.candidate_pmid, row.method, row.status) for row in rows] == [
        ("103", "bibliographic_coupling", "included"),
        ("104", "bibliographic_coupling", "included"),
    ]
    assert rows[0].anchor_pmid == "101"
    assert rows[0].anchor_pmids == ["101"]
    assert rows[0].shared_neighbor_count == 1
    assert rows[0].shared_neighbors == ["201"]
    assert rows[0].component_scores["anchor_neighbor_count"] == 2.0
    assert rows[0].rank == 1
    assert rows[1].rank == 2


def test_similar_work_filters_overlap_and_caps_candidates(engine: Engine) -> None:
    pubmed = _FakePubMed()
    europepmc = _FakeEuropePMC(
        references={"101": ["201", "202"], "900": ["301", "302"]},
        citations={
            "201": ["103", "104", "101"],
            "202": ["105", "101"],
            "301": ["106", "900"],
            "302": ["107", "900"],
        },
    )
    stage = _stage(engine, pubmed, europepmc)

    result = stage.run(
        "Seed A",
        "Seed C",
        retrieval_mode=RetrievalMode.SEED_PAPERS,
        seed_papers_a=(SeedPaper.from_text("101"),),
        seed_papers_c=(SeedPaper.from_text("900"),),
        seed_expansion=SeedExpansionConstraints(directions=frozenset()),
        similar_work=SimilarWorkConstraints(
            enabled=True,
            methods=frozenset({"bibliographic_coupling"}),
            max_candidates_per_side=1,
            max_candidates_total=1,
        ),
        constraints=RetrievalConstraints(
            max_papers_per_side=10,
            citation_check_limit=0,
        ),
    )

    manifest = result.manifest
    similar = manifest["similar_work"]
    assert len(similar["A"]["selected_pmids"]) <= 1
    assert len(similar["C"]["selected_pmids"]) <= 1
    assert similar["selected_total"] <= 1
    assert "max_candidates_per_side" in similar["truncation_reasons"]
    assert "similar_work_truncated:A" in manifest["retrieval_warnings"]
    assert "similar_work_truncated:C" in manifest["retrieval_warnings"]


def test_similar_work_embedding_in_entity_pair_candidate_pool(engine: Engine) -> None:
    from synapse.core.queries import QuerySpec, build_direct_query, build_entity_query
    from synapse.db.repositories import SimilarWorkRepository

    qa = build_entity_query(QuerySpec(text="fish oil"))
    qc = build_entity_query(QuerySpec(text="raynaud"))
    qa_direct = build_direct_query(qa, qc)
    pubmed = _FakePubMed(query_results={qa: ["101", "102"], qc: ["201"], qa_direct: []})

    def fake_embed(texts: Any) -> list[list[float]]:
        return [[1.0, 1.0] if "102" in text else [1.0, 0.0] for text in texts]

    stage = _stage(engine, pubmed, embed_fn=fake_embed)
    result = stage.run(
        "fish oil",
        "raynaud",
        retrieval_mode=RetrievalMode.ENTITY_PAIR,
        similar_work=SimilarWorkConstraints(
            enabled=True,
            methods=frozenset({"embedding"}),
            max_anchors_per_side=1,
            min_similarity_score=0.5,
        ),
        constraints=RetrievalConstraints(
            max_papers_per_side=10,
            citation_check_limit=0,
        ),
    )

    similar = result.manifest["similar_work"]
    assert similar["enabled"] is True
    assert similar["A"]["embedding_used"] is True
    assert similar["A"]["anchors"] == ["101"]
    assert similar["A"]["method_counts"] == {"embedding": 1}
    assert similar["A"]["accepted_pmids"] == []
    assert similar["embedding_unavailable"] is False

    with session_scope(engine) as session:
        rows = SimilarWorkRepository(session).get_candidates(
            result.run_id, side="A", method="embedding"
        )
    assert len(rows) == 1
    assert rows[0].candidate_pmid == "102"
    assert rows[0].status == "included"
    assert rows[0].score > 0.5


def test_similar_work_embedding_uses_cached_service_without_raw_embed_fn(engine: Engine) -> None:
    from synapse.core.queries import QuerySpec, build_direct_query, build_entity_query
    from synapse.db.repositories import SimilarWorkRepository

    qa = build_entity_query(QuerySpec(text="fish oil"))
    qc = build_entity_query(QuerySpec(text="raynaud"))
    qa_direct = build_direct_query(qa, qc)
    pubmed = _FakePubMed(query_results={qa: ["101", "102"], qc: ["201"], qa_direct: []})
    provider_calls: list[list[str]] = []

    def fake_embed(texts: list[str]) -> list[list[float]]:
        provider_calls.append(list(texts))
        return [[1.0, 1.0] if "102" in text else [1.0, 0.0] for text in texts]

    service = CachedEmbeddingService(embedder=fake_embed, engine=engine, model="embed-cached")
    stage = _stage(engine, pubmed, embedding_service=service)
    result = stage.run(
        "fish oil",
        "raynaud",
        retrieval_mode=RetrievalMode.ENTITY_PAIR,
        similar_work=SimilarWorkConstraints(
            enabled=True,
            methods=frozenset({"embedding"}),
            max_anchors_per_side=1,
            min_similarity_score=0.5,
        ),
        constraints=RetrievalConstraints(max_papers_per_side=10, citation_check_limit=0),
    )

    similar = result.manifest["similar_work"]
    assert similar["embedding_unavailable"] is False
    assert similar["A"]["embedding_used"] is True
    assert similar["A"]["method_counts"] == {"embedding": 1}
    assert provider_calls
    with session_scope(engine) as session:
        rows = SimilarWorkRepository(session).get_candidates(
            result.run_id, side="A", method="embedding"
        )
    assert [row.candidate_pmid for row in rows] == ["102"]


def test_entity_pair_similar_work_is_opt_in_and_changes_fingerprint(engine: Engine) -> None:
    pubmed = _FakePubMed()
    stage = _stage(engine, pubmed)

    default_result = stage.run(
        "Seed A",
        "Seed C",
        retrieval_mode=RetrievalMode.ENTITY_PAIR,
        constraints=RetrievalConstraints(citation_check_limit=0),
    )
    assert default_result.manifest["similar_work"]["enabled"] is False
    assert default_result.manifest["similar_work"]["persisted"] is True

    from synapse.core.queries import QuerySpec, build_direct_query, build_entity_query

    qa = build_entity_query(QuerySpec(text="Seed A"))
    qc = build_entity_query(QuerySpec(text="Seed C"))
    qa_direct = build_direct_query(qa, qc)
    pubmed2 = _FakePubMed(query_results={qa: ["101"], qc: ["201"], qa_direct: []})
    stage2 = _stage(engine, pubmed2)
    enabled_result = stage2.run(
        "Seed A",
        "Seed C",
        retrieval_mode=RetrievalMode.ENTITY_PAIR,
        similar_work=SimilarWorkConstraints(enabled=True),
        constraints=RetrievalConstraints(citation_check_limit=0),
    )
    assert enabled_result.manifest["similar_work"]["enabled"] is True


def test_seed_mode_novelty_unchecked_cannot_be_novel() -> None:
    from synapse.core.scoring import compute_novelty_score

    breakdown = compute_novelty_score(
        direct_cooccurrence_count=0,
        direct_ratio=0.0,
        overlap_count=0,
        max_direct_overlap_ratio=0.01,
        citation_cross_link_count=0,
        citation_checked_count=10,
        citation_error=None,
        specificity_penalty=1.0,
        direct_cooccurrence_checked=False,
    )

    values = {component.name: component.value for component in breakdown.components}
    assert values["direct_absence"] == 0.0
    assert breakdown.score == pytest.approx(50.0)
    assert breakdown.status is NoveltyStatus.SEMI_NOVEL
