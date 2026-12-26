"""Tests for the PubMed E-utilities client and XML parser."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from synapse.clients.base import CachedHttpClient, SourceError
from synapse.clients.pubmed import PUBMED_BASE_URL, PubMedClient, parse_pubmed_xml
from synapse.config import PubMedSettings


def _client(settings: PubMedSettings | None = None, cache: Any = None) -> PubMedClient:
    http = CachedHttpClient(source="pubmed", base_url=PUBMED_BASE_URL, cache=cache)
    return PubMedClient(settings or PubMedSettings(), http=http)


def test_search_parses_esearch_fixture(fixtures_dir: Path) -> None:
    fixture = fixtures_dir / "pubmed" / "esearch_fish_oil.json"
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{PUBMED_BASE_URL}/esearch.fcgi").mock(
            return_value=httpx.Response(
                200,
                content=fixture.read_bytes(),
                headers={"content-type": "application/json"},
            )
        )
        result = _client().search(
            "fish oil raynaud",
            mindate="1980",
            maxdate="1985",
            retmax=5,
        )

        assert result.count == 10
        assert result.pmids == ["35888663", "31259013", "23026233", "11080015", "10477036"]
        assert result.query_translation is not None

        params = dict(route.calls.last.request.url.params)
        assert params["db"] == "pubmed"
        assert params["term"] == "fish oil raynaud"
        assert params["retmode"] == "json"
        assert params["retmax"] == "5"
        assert params["retstart"] == "0"
        assert params["mindate"] == "1980"
        assert params["maxdate"] == "1985"
        assert params["datetype"] == "pdat"
        assert params["tool"] == "synapse"
        assert "email" not in params
        assert "api_key" not in params


def test_count_uses_retmax_zero(fixtures_dir: Path) -> None:
    fixture = fixtures_dir / "pubmed" / "esearch_fish_oil.json"
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{PUBMED_BASE_URL}/esearch.fcgi").mock(
            return_value=httpx.Response(200, content=fixture.read_bytes())
        )
        count = _client().count('"fish oil"[tiab]')

        assert count == 10
        assert route.calls.last.request.url.params["retmax"] == "0"


def test_search_includes_api_key_email_and_tool(fixtures_dir: Path) -> None:
    fixture = fixtures_dir / "pubmed" / "esearch_fish_oil.json"
    settings = PubMedSettings(api_key="secret-key", email="dev@example.org", tool="my-tool")
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{PUBMED_BASE_URL}/esearch.fcgi").mock(
            return_value=httpx.Response(200, content=fixture.read_bytes())
        )
        _client(settings).search("fish oil")

        params = dict(route.calls.last.request.url.params)
        assert params["api_key"] == "secret-key"
        assert params["email"] == "dev@example.org"
        assert params["tool"] == "my-tool"


def test_search_caches_raw_response(fixtures_dir: Path, cache_repo: Any) -> None:
    fixture = fixtures_dir / "pubmed" / "esearch_fish_oil.json"
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{PUBMED_BASE_URL}/esearch.fcgi").mock(
            return_value=httpx.Response(200, content=fixture.read_bytes())
        )
        first = _client(cache=cache_repo).search("fish oil")
        second = _client(cache=cache_repo).search("fish oil")

        assert first == second
        assert route.call_count == 1


def test_search_invalid_json_raises_source_error() -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.get(f"{PUBMED_BASE_URL}/esearch.fcgi").mock(
            return_value=httpx.Response(200, content=b"<html>oops</html>")
        )
        with pytest.raises(SourceError):
            _client().search("fish oil")


def test_fetch_parses_efetch_fixture(fixtures_dir: Path) -> None:
    fixture = fixtures_dir / "pubmed" / "efetch_sample.xml"
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{PUBMED_BASE_URL}/efetch.fcgi").mock(
            return_value=httpx.Response(
                200,
                content=fixture.read_bytes(),
                headers={"content-type": "application/xml"},
            )
        )
        articles = _client().fetch(["11080015", "10092065"])

        assert [article.pmid for article in articles] == ["11080015", "10092065"]
        first = articles[0]
        assert first.title.startswith("Text-based discovery in biomedicine")
        assert first.abstract is not None
        assert "fish oil" in first.abstract.lower()
        assert first.authors[0] == "Weeber M"
        assert first.journal == "Proceedings. AMIA Symposium"
        assert first.pub_year == 2000
        assert first.pmcid == "PMC2243779"
        assert first.doi is None
        assert "Fish Oils" in first.mesh_terms
        assert first.publication_types == ["Journal Article"]

        second = articles[1]
        assert second.pub_year == 1999
        assert second.abstract is not None
        assert len(second.abstract) > 500

        params = dict(route.calls.last.request.url.params)
        assert params["db"] == "pubmed"
        assert params["id"] == "11080015,10092065"
        assert params["retmode"] == "xml"


def test_fetch_handles_edge_cases(fixtures_dir: Path) -> None:
    fixture = fixtures_dir / "pubmed" / "efetch_edge_cases.xml"
    articles = parse_pubmed_xml(fixture.read_bytes())

    assert len(articles) == 2
    first, second = articles
    assert first.pmid == "90000001"
    assert first.title == "Fish oil and blood viscosity in Raynaud's syndrome"
    assert first.abstract is None
    assert first.authors == ["Doe J", "Synapse Consortium"]
    assert first.pub_year == 1985
    assert first.doi == "10.1000/edge"
    assert first.pmcid == "PMC999"
    assert first.mesh_terms == ["Blood Viscosity", "Fish Oils"]
    assert first.publication_types == ["Journal Article", "Review"]

    assert second.pmid == "90000002"
    assert second.abstract == "BACKGROUND: Some background text. RESULTS: Some results text."
    assert second.pub_year == 2020
    assert second.doi == "10.1000/loc"
    assert second.authors == []
    assert second.mesh_terms == []


def test_fetch_chunks_pmids() -> None:
    requests_seen: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ids = request.url.params["id"].split(",")
        requests_seen.append(ids)
        items = "".join(
            f"<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID>"
            f"<Article><ArticleTitle>Title {pmid}</ArticleTitle></Article>"
            "</MedlineCitation></PubmedArticle>"
            for pmid in ids
        )
        return httpx.Response(200, content=f"<PubmedArticleSet>{items}</PubmedArticleSet>".encode())

    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{PUBMED_BASE_URL}/efetch.fcgi").mock(side_effect=handler)
        articles = _client().fetch(["1", "2", "3", "4", "5", "5"], chunk_size=2)

        assert [article.pmid for article in articles] == ["1", "2", "3", "4", "5"]
        assert requests_seen == [["1", "2"], ["3", "4"], ["5"]]
        assert route.call_count == 3


def test_fetch_empty_pmids_makes_no_request() -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{PUBMED_BASE_URL}/efetch.fcgi").mock(
            return_value=httpx.Response(200, content=b"<PubmedArticleSet/>")
        )
        assert _client().fetch([]) == []
        assert route.call_count == 0


def test_fetch_invalid_xml_raises_source_error() -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.get(f"{PUBMED_BASE_URL}/efetch.fcgi").mock(
            return_value=httpx.Response(200, content=b"not xml")
        )
        with pytest.raises(SourceError):
            _client().fetch(["1"])


def test_parse_pubmed_xml_rejects_dtd_and_entity_expansion() -> None:
    payload = (
        b'<?xml version="1.0"?>'
        b'<!DOCTYPE PubmedArticleSet [<!ENTITY xxe "unsafe">]>'
        b"<PubmedArticleSet><PubmedArticle><MedlineCitation>"
        b"<PMID>&xxe;</PMID>"
        b"</MedlineCitation></PubmedArticle></PubmedArticleSet>"
    )
    with pytest.raises(SourceError, match="unsafe XML"):
        parse_pubmed_xml(payload)


def test_fetch_rejects_invalid_chunk_size() -> None:
    with pytest.raises(ValueError):
        _client().fetch(["1"], chunk_size=0)
