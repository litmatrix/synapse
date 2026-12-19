"""Tests for the PubTator3 annotation client."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from synapse.clients.base import CachedHttpClient, SourceError, SourceRequestError
from synapse.clients.models import EntityMention
from synapse.clients.pubtator3 import (
    PubTator3Client,
    normalize_identifier,
    parse_biocjson,
)
from synapse.config import PubTatorSettings
from synapse.db.base import EntityType

BASE_URL = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api"


def _client(cache: Any = None) -> PubTator3Client:
    http = CachedHttpClient(source="pubtator3", base_url=BASE_URL, cache=cache)
    return PubTator3Client(PubTatorSettings(), http=http)


def _by_id(mentions: list[EntityMention]) -> dict[str, EntityMention]:
    return {mention.entity_id: mention for mention in mentions}


def test_fetch_annotations_parses_fixture(fixtures_dir: Path) -> None:
    fixture = fixtures_dir / "pubtator3" / "biocjson_sample.json"
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/publications/export/biocjson").mock(
            return_value=httpx.Response(
                200,
                content=fixture.read_bytes(),
                headers={"content-type": "application/json"},
            )
        )
        result = _client().fetch_annotations(["11080015", "10092065"])

        assert set(result) == {"11080015", "10092065"}
        assert dict(route.calls.last.request.url.params) == {"pmids": "11080015,10092065"}

    first = _by_id(result["11080015"])
    assert list(first) == ["MESH:D005395", "MESH:D011928"]
    fish_oil = first["MESH:D005395"]
    assert fish_oil.entity_type is EntityType.CHEMICAL
    assert fish_oil.name == "Fish Oils"
    assert fish_oil.mention_count == 1
    assert fish_oil.sample_text == "fish oil"
    raynaud = first["MESH:D011928"]
    assert raynaud.entity_type is EntityType.DISEASE
    assert raynaud.name == "Raynaud Disease"

    second = _by_id(result["10092065"])
    assert "NCBIGene:18700" in second
    assert all(mention.entity_type is not EntityType.OTHER for mention in second.values())
    gene = second["NCBIGene:18700"]
    assert gene.entity_type is EntityType.GENE
    assert gene.name == "Piga"
    assert gene.mention_count == 6
    assert gene.sample_text == "Pig-a"
    gpi = second["MESH:D017261"]
    assert gpi.entity_type is EntityType.CHEMICAL
    assert gpi.mention_count == 4
    assert gpi.name == "Glycosylphosphatidylinositols"
    assert gpi.sample_text == "glycosylphosphatidylinositol"
    assert gpi.surface_forms == ["glycosylphosphatidylinositol", "GPI"]
    assert gene.surface_forms == ["Pig-a"]
    assert fish_oil.surface_forms == ["fish oil"]
    assert len(second) == 6
    # Species annotations (e.g. mouse, patients) are filtered out.
    assert not any(
        mention.name in {"10090", "9606"} or mention.sample_text in {"mouse", "patients"}
        for mention in result["10092065"] + result["11080015"]
    )


def test_normalize_identifier() -> None:
    assert normalize_identifier("Chemical", "MESH:D005395") == "MESH:D005395"
    assert normalize_identifier("Gene", "18700") == "NCBIGene:18700"
    assert normalize_identifier("Protein", "UniProt:P12345") == "UniProt:P12345"
    assert normalize_identifier("Gene", "unknown") is None
    assert normalize_identifier("Chemical", "  ") is None


def test_parse_biocjson_filters_and_deduplicates() -> None:
    payload = {
        "PubTator3": [
            {
                "id": "123",
                "passages": [
                    {
                        "annotations": [
                            {
                                "text": "aspirin",
                                "infons": {
                                    "type": "Chemical",
                                    "identifier": "MESH:D001241",
                                    "name": "Aspirin",
                                },
                            },
                            {
                                "text": "aspirin",
                                "infons": {
                                    "type": "Chemical",
                                    "identifier": "MESH:D001241",
                                    "name": "Aspirin",
                                },
                            },
                            {
                                "text": "mouse",
                                "infons": {
                                    "type": "Species",
                                    "identifier": "10090",
                                    "name": "mouse",
                                },
                            },
                            {
                                "text": "HeLa",
                                "infons": {
                                    "type": "CellLine",
                                    "identifier": "C0001",
                                    "name": "HeLa",
                                },
                            },
                            {
                                "text": "no id",
                                "infons": {"type": "Disease", "name": "Unknown"},
                            },
                        ]
                    }
                ],
            },
            {"id": "456", "passages": []},
        ]
    }

    result = parse_biocjson(payload)

    assert result["456"] == []
    mentions = result["123"]
    assert len(mentions) == 1
    assert mentions[0].entity_id == "MESH:D001241"
    assert mentions[0].mention_count == 2
    assert mentions[0].sample_text == "aspirin"
    assert mentions[0].surface_forms == ["aspirin"]


def test_fetch_annotations_chunks_pmids() -> None:
    requests_seen: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        pmids = request.url.params["pmids"].split(",")
        requests_seen.append(pmids)
        return httpx.Response(
            200,
            json={
                "PubTator3": [{"id": pmid, "passages": []} for pmid in pmids],
            },
        )

    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/publications/export/biocjson").mock(side_effect=handler)
        result = _client().fetch_annotations(["1", "2", "3", "4", "5", "5"], chunk_size=2)

        assert set(result) == {"1", "2", "3", "4", "5"}
        assert requests_seen == [["1", "2"], ["3", "4"], ["5"]]
        assert route.call_count == 3


def test_fetch_annotations_splits_batch_on_400() -> None:
    requests_seen: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        pmids = request.url.params["pmids"].split(",")
        requests_seen.append(pmids)
        return httpx.Response(400, json={"detail": "Could not retrieve publications"})

    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(f"{BASE_URL}/publications/export/biocjson").mock(side_effect=handler)
        result = _client().fetch_annotations(["bad1", "bad2"], chunk_size=2)

        assert result == {}
        assert requests_seen == [["bad1", "bad2"], ["bad1"], ["bad2"]]
        assert route.call_count == 3


def test_fetch_annotations_keeps_known_pmids_after_split() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        pmids = request.url.params["pmids"].split(",")
        if "bad" in pmids:
            return httpx.Response(400, json={"detail": "Could not retrieve publications"})
        return httpx.Response(
            200,
            json={"PubTator3": [{"id": pmids[0], "passages": []}]},
        )

    with respx.mock(assert_all_called=False) as mock:
        mock.get(f"{BASE_URL}/publications/export/biocjson").mock(side_effect=handler)
        result = _client().fetch_annotations(["good", "bad"], chunk_size=2)

        assert result == {"good": []}


def test_fetch_annotations_propagates_non_400_errors() -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.get(f"{BASE_URL}/publications/export/biocjson").mock(
            return_value=httpx.Response(404, content=b"not found")
        )
        with pytest.raises(SourceRequestError):
            _client().fetch_annotations(["123"])


def test_fetch_annotations_invalid_json_raises_source_error() -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.get(f"{BASE_URL}/publications/export/biocjson").mock(
            return_value=httpx.Response(200, content=b"not json")
        )
        with pytest.raises(SourceError):
            _client().fetch_annotations(["123"])


def test_fetch_annotations_invalid_chunk_size() -> None:
    with pytest.raises(ValueError):
        _client().fetch_annotations(["123"], chunk_size=0)
