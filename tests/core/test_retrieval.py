"""Tests for Stage 1 retrieval and disjointness persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from sqlalchemy.engine import Engine

from synapse.clients.base import CachedHttpClient, SourceUnavailableError
from synapse.clients.europepmc import EuropePMCClient
from synapse.clients.pubmed import PUBMED_BASE_URL, PubMedClient
from synapse.config import EuropePMCSettings, PubMedSettings
from synapse.core.queries import (
    QuerySpec,
    RetrievalConstraints,
    build_direct_query,
    build_entity_query,
)
from synapse.core.retrieval import RetrievalStage
from synapse.db.base import PaperSource, RunPaperSide, RunStatus
from synapse.db.engine import create_db_engine, create_session_factory, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.repositories import DocumentRepository, PaperRepository, RunRepository
from synapse.db.repositories.cache import HttpCacheRepository

QA = build_entity_query(QuerySpec(text="fish oil"))
QC = build_entity_query(QuerySpec(text="raynaud"))
DIRECT = build_direct_query(QA, QC)
EPMC_BASE_URL = EuropePMCSettings().base_url


def _pubmed_xml(pmids: list[str]) -> bytes:
    items = "".join(
        f"<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID>"
        "<Article>"
        f"<ArticleTitle>Paper {pmid}</ArticleTitle>"
        f"<Abstract><AbstractText>Abstract for {pmid}</AbstractText></Abstract>"
        "<Journal><JournalIssue><PubDate><Year>1980</Year></PubDate></JournalIssue>"
        "<Title>Test Journal</Title></Journal>"
        "</Article></MedlineCitation></PubmedArticle>"
        for pmid in pmids
    )
    return f"<PubmedArticleSet>{items}</PubmedArticleSet>".encode()


def _install_pubmed(
    mock: Any,
    *,
    queries: dict[str, list[str]],
    counts: dict[str, int] | None = None,
    missing: set[str] | None = None,
) -> dict[str, Any]:
    seen: dict[str, list[dict[str, str]]] = {}
    fetched: list[list[str]] = []
    missing_ids = missing or set()

    def esearch_handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        term = params["term"]
        seen.setdefault(term, []).append(params)
        ids = queries.get(term, [])
        count = counts.get(term, len(ids)) if counts else len(ids)
        retmax = int(params["retmax"])
        retstart = int(params["retstart"])
        window = [] if retmax == 0 else ids[retstart : retstart + retmax]
        return httpx.Response(200, json={"esearchresult": {"count": str(count), "idlist": window}})

    def efetch_handler(request: httpx.Request) -> httpx.Response:
        raw_ids = request.url.params.get("id", "")
        ids = raw_ids.split(",") if raw_ids else []
        fetched.append(ids)
        return httpx.Response(
            200, content=_pubmed_xml([pmid for pmid in ids if pmid not in missing_ids])
        )

    mock.get(f"{PUBMED_BASE_URL}/esearch.fcgi").mock(side_effect=esearch_handler)
    mock.get(f"{PUBMED_BASE_URL}/efetch.fcgi").mock(side_effect=efetch_handler)
    return {"seen": seen, "fetched": fetched}


def _make_stage(
    engine: Engine,
    *,
    cache: HttpCacheRepository | None = None,
    europepmc: EuropePMCClient | None = None,
    max_retries: int = 4,
) -> RetrievalStage:
    http = CachedHttpClient(
        source="pubmed",
        base_url=PUBMED_BASE_URL,
        cache=cache,
        max_retries=max_retries,
    )
    pubmed = PubMedClient(PubMedSettings(), http=http)
    return RetrievalStage(engine=engine, pubmed=pubmed, europepmc=europepmc)


def _epmc_client() -> EuropePMCClient:
    http = CachedHttpClient(source="europepmc", base_url=EPMC_BASE_URL)
    return EuropePMCClient(EuropePMCSettings(), http=http)


def _citation_payload(kind: str, pmids: list[str]) -> dict[str, Any]:
    if kind == "citation":
        container_key, item_key = "citationList", "citation"
    else:
        container_key, item_key = "referenceList", "reference"
    return {
        "hitCount": len(pmids),
        container_key: {
            item_key: [
                {"source": "MED", "id": pmid, "title": f"Paper {pmid}", "pubYear": 2020}
                for pmid in pmids
            ]
        },
    }


def test_disjoint_retrieval_persists_corpus_and_manifest(engine: Engine) -> None:
    with respx.mock(assert_all_called=False) as mock:
        calls = _install_pubmed(mock, queries={QA: ["101", "102"], QC: ["201", "202"]})
        stage = _make_stage(engine)
        result = stage.run(
            "fish oil",
            "raynaud",
            constraints=RetrievalConstraints(
                before_year=1986,
                max_papers_per_side=10,
                citation_check_limit=0,
            ),
            config_snapshot={"pipeline": "test", "pubmed": {"api_key": "secret-key"}},
        )

    manifest = result.manifest
    assert manifest["stage"] == "retrieval"
    assert manifest["pipeline_version"] == "0.1.0"
    assert manifest["entity_a"]["total_hits"] == 2
    assert manifest["entity_a"]["included_pmids"] == ["101", "102"]
    assert manifest["entity_a"]["retrieved_count"] == 2
    assert manifest["entity_a"]["truncated"] is False
    assert manifest["entity_a"]["search_ids_truncated"] is False
    assert manifest["entity_c"]["included_pmids"] == ["201", "202"]
    assert manifest["disjointness"]["direct_cooccurrence_count"] == 0
    assert manifest["disjointness"]["overlap_count"] == 0
    assert manifest["disjointness"]["jaccard"] == 0.0
    assert manifest["disjointness"]["direct_ratio"] == 0.0
    assert manifest["disjointness"]["status"] == "disjoint"
    assert manifest["disjointness"]["excluded_pmids"] == []
    assert manifest["disjointness"]["citation"]["sampled_side"] is None
    assert manifest["corpus"]["pmids_a"] == ["101", "102"]
    assert manifest["corpus"]["pmids_c"] == ["201", "202"]
    assert len(result.corpus_hash) == 64
    assert manifest["corpus"]["scope_key"] == f"corpus:{result.corpus_hash[:16]}"
    assert manifest["missing_pmids"] == []

    assert len(calls["seen"][QA]) == 1
    assert calls["seen"][QA][0]["mindate"] == "1800/01/01"
    assert calls["seen"][QA][0]["maxdate"] == "1985/12/31"
    assert calls["seen"][QA][0]["datetype"] == "pdat"
    assert calls["seen"][QA][0]["db"] == "pubmed"
    assert calls["seen"][QA][0]["retmode"] == "json"
    assert calls["seen"][QA][0]["tool"] == "synapse"
    assert calls["fetched"] == [["101", "102", "201", "202"]]

    factory = create_session_factory(engine)
    with factory() as session:
        runs = RunRepository(session)
        run = runs.get(result.run_id)
        assert run is not None
        assert run.status is RunStatus.COMPLETED
        assert run.started_at is not None
        assert run.finished_at is not None
        assert run.manifest == manifest
        assert "secret-key" not in str(run.config_snapshot)
        assert run.config_snapshot["pipeline"] == "test"
        assert runs.get_paper_ids(run.id, RunPaperSide.A) == result.paper_ids_a
        assert runs.get_paper_ids(run.id, RunPaperSide.C) == result.paper_ids_c
        assert runs.get_paper_ids(run.id, RunPaperSide.EXCLUDED) == []

        papers = PaperRepository(session)
        first = papers.get_by_source_id(PaperSource.PUBMED, "101")
        assert first is not None
        assert first.title == "Paper 101"
        assert first.abstract == "Abstract for 101"
        assert first.pub_year == 1980
        assert papers.count() == 4
        document = DocumentRepository(session).get_source_document(first.id)
        assert document is not None
        assert document.source == "pubmed"
        assert document.sections[0].title == "Abstract"
        assert document.chunks[0].text == "Abstract for 101"


def test_co_mention_exclusion_and_overlap_metrics(engine: Engine) -> None:
    with respx.mock(assert_all_called=False) as mock:
        _install_pubmed(
            mock,
            queries={QA: ["101", "102"], QC: ["102", "103"], DIRECT: ["102"]},
        )
        result = _make_stage(engine).run(
            "fish oil",
            "raynaud",
            constraints=RetrievalConstraints(citation_check_limit=0),
        )

    manifest = result.manifest
    assert manifest["entity_a"]["included_pmids"] == ["101"]
    assert manifest["entity_c"]["included_pmids"] == ["103"]
    assert manifest["disjointness"]["overlap_count"] == 1
    assert manifest["disjointness"]["jaccard"] == pytest.approx(1 / 3)
    assert manifest["disjointness"]["direct_cooccurrence_count"] == 1
    assert manifest["disjointness"]["direct_ratio"] == pytest.approx(0.5)
    assert manifest["disjointness"]["status"] == "connected"
    assert manifest["disjointness"]["direct_pmids"] == ["102"]
    assert manifest["disjointness"]["direct_pmids_truncated"] is False
    assert manifest["disjointness"]["excluded_pmids"] == ["102"]
    assert len(result.excluded_paper_ids) == 1

    factory = create_session_factory(engine)
    with factory() as session:
        runs = RunRepository(session)
        assert runs.get_paper_ids(result.run_id, RunPaperSide.EXCLUDED) == [
            result.excluded_paper_ids[0]
        ]
        assert PaperRepository(session).count() == 3


def test_breadth_limits_and_sorted_selection(engine: Engine) -> None:
    with respx.mock(assert_all_called=False) as mock:
        calls = _install_pubmed(
            mock,
            queries={QA: ["105", "103", "101", "104", "102"], QC: ["201"]},
        )
        stage = _make_stage(engine)
        result = stage.run(
            "fish oil",
            "raynaud",
            constraints=RetrievalConstraints(
                max_papers_per_side=2,
                max_search_ids=100,
                max_direct_ids=0,
                citation_check_limit=0,
            ),
        )
        second = stage.run(
            "fish oil",
            "raynaud",
            constraints=RetrievalConstraints(
                max_papers_per_side=2,
                max_search_ids=100,
                max_direct_ids=0,
                citation_check_limit=0,
            ),
        )

    manifest = result.manifest
    assert manifest["entity_a"]["included_pmids"] == ["101", "102"]
    assert manifest["entity_a"]["retrieved_count"] == 5
    assert manifest["entity_a"]["total_hits"] == 5
    assert manifest["entity_a"]["truncated"] is True
    assert manifest["entity_c"]["included_pmids"] == ["201"]
    assert manifest["entity_c"]["truncated"] is False
    assert result.corpus_hash == second.corpus_hash
    assert result.manifest["corpus"] == second.manifest["corpus"]
    assert calls["fetched"] == [["101", "102", "201"], ["101", "102", "201"]]
    assert calls["seen"][DIRECT][0]["retmax"] == "0"


def test_search_ids_truncation(engine: Engine) -> None:
    a_ids = [str(100 + index) for index in range(1, 11)]
    with respx.mock(assert_all_called=False) as mock:
        _install_pubmed(mock, queries={QA: a_ids, QC: ["201"]})
        result = _make_stage(engine).run(
            "fish oil",
            "raynaud",
            constraints=RetrievalConstraints(
                max_search_ids=3,
                max_papers_per_side=10,
                citation_check_limit=0,
            ),
        )

    entity_a = result.manifest["entity_a"]
    assert entity_a["total_hits"] == 10
    assert entity_a["retrieved_count"] == 3
    assert entity_a["included_pmids"] == ["101", "102", "103"]
    assert entity_a["search_ids_truncated"] is True
    assert entity_a["truncated"] is False


def test_direct_cooccurrence_truncation(engine: Engine) -> None:
    with respx.mock(assert_all_called=False) as mock:
        _install_pubmed(
            mock,
            queries={QA: ["101", "102", "103"], QC: ["103", "104"], DIRECT: ["102", "103"]},
            counts={DIRECT: 50},
        )
        result = _make_stage(engine).run(
            "fish oil",
            "raynaud",
            constraints=RetrievalConstraints(
                max_direct_ids=2,
                citation_check_limit=0,
            ),
        )

    disjointness = result.manifest["disjointness"]
    assert disjointness["direct_cooccurrence_count"] == 50
    assert disjointness["direct_pmids"] == ["102", "103"]
    assert disjointness["direct_pmids_truncated"] is True
    assert disjointness["excluded_pmids"] == ["102", "103"]
    assert result.manifest["entity_a"]["included_pmids"] == ["101"]
    assert result.manifest["entity_c"]["included_pmids"] == ["104"]
    assert disjointness["status"] == "connected"
    assert len(result.excluded_paper_ids) == 2


def test_citation_metric_finds_cross_links(engine: Engine) -> None:
    with respx.mock(assert_all_called=False) as mock:
        _install_pubmed(mock, queries={QA: ["101", "102"], QC: ["201", "202"]})
        mock.get(f"{EPMC_BASE_URL}/MED/101/citations").mock(
            return_value=httpx.Response(200, json=_citation_payload("citation", ["201"]))
        )
        mock.get(f"{EPMC_BASE_URL}/MED/101/references").mock(
            return_value=httpx.Response(200, json=_citation_payload("reference", ["202"]))
        )
        mock.get(f"{EPMC_BASE_URL}/MED/102/citations").mock(
            return_value=httpx.Response(200, json={"hitCount": 0})
        )
        mock.get(f"{EPMC_BASE_URL}/MED/102/references").mock(
            return_value=httpx.Response(200, json={"hitCount": 0})
        )
        result = _make_stage(engine, europepmc=_epmc_client()).run(
            "fish oil",
            "raynaud",
            constraints=RetrievalConstraints(citation_check_limit=2),
        )

    citation = result.manifest["disjointness"]["citation"]
    assert citation["sampled_side"] == "A"
    assert citation["checked_pmids"] == ["101", "102"]
    assert citation["sample_truncated"] is False
    assert citation["cross_link_count"] == 2
    assert citation["cross_links"] == [
        {"sampled_pmid": "101", "direction": "cited_by", "linked_pmid": "201"},
        {"sampled_pmid": "101", "direction": "cites", "linked_pmid": "202"},
    ]
    assert citation["error"] is None
    assert citation["link_list_may_be_truncated"] is False


def test_citation_error_does_not_fail_retrieval(engine: Engine) -> None:
    with respx.mock(assert_all_called=False) as mock:
        _install_pubmed(mock, queries={QA: ["101"], QC: ["201"]})
        mock.get(f"{EPMC_BASE_URL}/MED/101/citations").mock(
            return_value=httpx.Response(404, content=b"not found")
        )
        result = _make_stage(engine, europepmc=_epmc_client()).run(
            "fish oil",
            "raynaud",
            constraints=RetrievalConstraints(citation_check_limit=1),
        )

    citation = result.manifest["disjointness"]["citation"]
    assert citation["sampled_side"] == "A"
    assert citation["checked_pmids"] == ["101"]
    assert citation["error"] is not None
    assert "404" in citation["error"]
    assert result.manifest["disjointness"]["status"] == "disjoint"

    with create_session_factory(engine)() as session:
        run = RunRepository(session).get(result.run_id)
        assert run is not None
        assert run.status is RunStatus.COMPLETED


def test_failure_marks_run_failed(engine: Engine) -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.get(f"{PUBMED_BASE_URL}/esearch.fcgi").mock(
            return_value=httpx.Response(500, content=b"server error")
        )
        with pytest.raises(SourceUnavailableError):
            _make_stage(engine, max_retries=0).run("fish oil", "raynaud")

    factory = create_session_factory(engine)
    with factory() as session:
        runs = RunRepository(session)
        all_runs = runs.list_runs()
        assert len(all_runs) == 1
        run = all_runs[0]
        assert run.status is RunStatus.FAILED
        assert run.error is not None
        assert "500" in run.error
        assert run.finished_at is not None
        assert run.manifest == {}


def test_repeat_run_uses_cache_and_same_corpus_hash(engine: Engine, tmp_path: Path) -> None:
    cache_url = f"sqlite:///{tmp_path / 'cache.db'}"
    run_migrations(cache_url)
    cache_engine = create_db_engine(cache_url)
    cache_session = create_session_factory(cache_engine)()
    cache_repo = HttpCacheRepository(cache_session)
    try:
        with respx.mock(assert_all_called=False) as mock:
            calls = _install_pubmed(mock, queries={QA: ["101", "102"], QC: ["201", "202"]})
            stage = _make_stage(engine, cache=cache_repo)
            constraints = RetrievalConstraints(citation_check_limit=0)
            first = stage.run("fish oil", "raynaud", constraints=constraints)
            cache_session.commit()
            esearch_calls = (
                len(calls["seen"][QA]) + len(calls["seen"][QC]) + len(calls["seen"][DIRECT])
            )
            efetch_calls = len(calls["fetched"])

            second = stage.run("fish oil", "raynaud", constraints=constraints)
            assert first.corpus_hash == second.corpus_hash
            assert second.manifest["corpus"] == first.manifest["corpus"]
            assert (
                len(calls["seen"][QA]) + len(calls["seen"][QC]) + len(calls["seen"][DIRECT])
                == esearch_calls
            )
            assert len(calls["fetched"]) == efetch_calls
    finally:
        cache_session.close()
        cache_engine.dispose()


def test_missing_fetched_pmid_is_recorded(engine: Engine) -> None:
    with respx.mock(assert_all_called=False) as mock:
        _install_pubmed(
            mock,
            queries={QA: ["101", "102"], QC: ["201"]},
            missing={"102"},
        )
        result = _make_stage(engine).run(
            "fish oil",
            "raynaud",
            constraints=RetrievalConstraints(citation_check_limit=0),
        )

    assert result.manifest["entity_a"]["included_pmids"] == ["101"]
    assert result.manifest["missing_pmids"] == ["102"]
    assert len(result.paper_ids_a) == 1


def test_run_in_run_merges_manifest_and_preserves_status(engine: Engine) -> None:
    with session_scope(engine) as session:
        run_repo = RunRepository(session)
        run = run_repo.create_run(
            "fish oil",
            "raynaud",
            config_snapshot={"pipeline": "test", "model": "gpt-test"},
            config_hash="hash-123",
        )
        run_repo.update_status(run.id, RunStatus.RUNNING)
        run_repo.set_manifest(
            run.id,
            {
                "pipeline": {"status": "running", "stages": {"retrieval": {"status": "pending"}}},
                "run_config": {"entity_a": "fish oil"},
            },
        )
        # A stale membership row should be replaced by the existing-run mode.
        stale_paper = PaperRepository(session).upsert(
            source=PaperSource.PUBMED, source_id="999", title="Stale", abstract=None
        )
        run_repo.add_papers(run.id, [stale_paper.id], RunPaperSide.A)
        run_id = run.id

    with respx.mock(assert_all_called=False) as mock:
        _install_pubmed(mock, queries={QA: ["101"], QC: ["201"]})
        result = _make_stage(engine).run_in_run(
            run_id,
            "fish oil",
            "raynaud",
            constraints=RetrievalConstraints(citation_check_limit=0),
        )

    assert result.manifest["pipeline"]["status"] == "running"
    assert result.manifest["run_config"] == {"entity_a": "fish oil"}
    assert result.manifest["corpus"]["pmids_a"] == ["101"]
    assert result.manifest["corpus"]["pmids_c"] == ["201"]

    with session_scope(engine) as session:
        run = RunRepository(session).get(run_id)
        assert run is not None
        assert run.status is RunStatus.RUNNING
        assert run.config_hash == "hash-123"
        assert run.config_snapshot == {"pipeline": "test", "model": "gpt-test"}
        assert run.manifest["pipeline"]["status"] == "running"
        assert run.manifest["corpus"]["pmids_a"] == ["101"]
        runs = RunRepository(session)
        assert runs.get_paper_ids(run_id, RunPaperSide.A) == result.paper_ids_a
        assert runs.get_paper_ids(run_id, RunPaperSide.C) == result.paper_ids_c
        assert stale_paper.id not in runs.get_paper_ids(run_id)

    with pytest.raises(LookupError):
        _make_stage(engine).run_in_run("missing", "fish oil", "raynaud")
