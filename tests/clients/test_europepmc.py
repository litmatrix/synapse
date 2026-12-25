"""Tests for the Europe PMC citations/references client."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from synapse.clients.base import CachedHttpClient, SourceError
from synapse.clients.europepmc import EuropePMCClient
from synapse.config import EuropePMCSettings

BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"


def _client(cache: Any = None) -> EuropePMCClient:
    http = CachedHttpClient(source="europepmc", base_url=BASE_URL, cache=cache)
    return EuropePMCClient(EuropePMCSettings(), http=http)


def test_citations_parses_fixture(fixtures_dir: Path, cache_repo: Any) -> None:
    fixture = fixtures_dir / "europepmc" / "citations_sample.json"
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/MED/11080015/citations").mock(
            return_value=httpx.Response(
                200,
                content=fixture.read_bytes(),
                headers={"content-type": "application/json"},
            )
        )
        records = _client(cache=cache_repo).citations("11080015", page_size=5, max_pages=1)
        cached_records = _client(cache=cache_repo).citations("11080015", page_size=5, max_pages=1)

        assert records == cached_records
        assert route.call_count == 1
        params = dict(route.calls.last.request.url.params)
        assert params == {"format": "json", "pageSize": "5", "page": "1"}

    assert len(records) == 5
    first = records[0]
    assert first.source == "MED"
    assert first.id == "39609506"
    assert first.pmid == "39609506"
    assert first.title is not None
    assert first.title.startswith("Exploration and practice of potential association")
    assert first.author_string == "Lv Y, Yuan Y, Zhong X, Yu Q, Lu X, Qu B, Zhao H."
    assert first.journal == "Sci Rep"
    assert first.pub_year == 2024
    assert first.cited_by_count == 1


def test_references_parses_fixture(fixtures_dir: Path) -> None:
    fixture = fixtures_dir / "europepmc" / "references_sample.json"
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/MED/11080015/references").mock(
            return_value=httpx.Response(200, content=fixture.read_bytes())
        )
        records = _client().references("11080015", page_size=5, max_pages=1)

        assert dict(route.calls.last.request.url.params) == {
            "format": "json",
            "pageSize": "5",
            "page": "1",
        }

    assert len(records) == 5
    first = records[0]
    assert first.id == "3797213"
    assert first.pmid == "3797213"
    assert first.title == "Fish oil, Raynaud's syndrome, and undiscovered public knowledge."
    assert first.author_string == "Swanson DR."
    assert first.journal == "Perspect Biol Med"
    assert first.pub_year == 1986


def test_citations_paginate_and_map_non_med_sources() -> None:
    pages_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        page = request.url.params["page"]
        pages_seen.append(page)
        if page == "1":
            return httpx.Response(
                200,
                json={
                    "hitCount": 3,
                    "citationList": {
                        "citation": [
                            {
                                "source": "MED",
                                "id": "111",
                                "title": "First",
                                "authorString": "A B.",
                                "journalAbbreviation": "J One",
                                "pubYear": "2020",
                            },
                            {
                                "source": "PPR",
                                "id": "PPR123",
                                "title": "Preprint",
                                "pubYear": 2021,
                            },
                        ]
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "hitCount": 3,
                "citationList": {
                    "citation": [
                        {
                            "source": "MED",
                            "id": "333",
                            "title": "Third",
                            "pubYear": 2019,
                        }
                    ]
                },
            },
        )

    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/MED/123/citations").mock(side_effect=handler)
        records = _client().citations("123", page_size=2, max_pages=5)

        assert pages_seen == ["1", "2"]
        assert route.call_count == 2

    assert [(record.source, record.id, record.pmid) for record in records] == [
        ("MED", "111", "111"),
        ("PPR", "PPR123", None),
        ("MED", "333", "333"),
    ]
    assert records[0].journal == "J One"
    assert records[0].pub_year == 2020
    assert records[1].pub_year == 2021
    assert records[2].pub_year == 2019


def test_citations_empty_result() -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.get(f"{BASE_URL}/MED/999/citations").mock(
            return_value=httpx.Response(200, json={"hitCount": 0})
        )
        assert _client().citations("999") == []


def test_citations_invalid_json_raises_source_error() -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.get(f"{BASE_URL}/MED/1/citations").mock(
            return_value=httpx.Response(200, content=b"not json")
        )
        with pytest.raises(SourceError):
            _client().citations("1")


def test_citations_blank_pmid_makes_no_request() -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(url__regex=rf"{BASE_URL}/.*").mock(
            return_value=httpx.Response(200, json={"hitCount": 0})
        )
        assert _client().citations("   ") == []
        assert route.call_count == 0


@pytest.mark.parametrize(("page_size", "max_pages"), [(0, 1), (1, 0), (-1, 1)])
def test_invalid_pagination_arguments(page_size: int, max_pages: int) -> None:
    with pytest.raises(ValueError):
        _client().citations("1", page_size=page_size, max_pages=max_pages)


def test_limit_caps_records_and_page_size() -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/MED/123/citations").mock(
            return_value=httpx.Response(
                200,
                json={
                    "hitCount": 4,
                    "citationList": {
                        "citation": [{"source": "MED", "id": str(100 + i)} for i in range(4)]
                    },
                },
            )
        )
        records = _client().citations("123", page_size=100, max_pages=5, limit=2)

        assert [record.pmid for record in records] == ["100", "101"]
        params = dict(route.calls.last.request.url.params)
        assert params["pageSize"] == "2"
        assert params["page"] == "1"
        assert route.call_count == 1

    with pytest.raises(ValueError):
        _client().citations("1", limit=0)
