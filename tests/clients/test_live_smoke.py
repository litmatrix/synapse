"""Opt-in live smoke tests against external biomedical APIs.

Run with ``uv run pytest -m live``. These tests make real network requests and
are excluded from the default test run and CI.
"""

from __future__ import annotations

import pytest

from synapse.clients.europepmc import EuropePMCClient
from synapse.clients.pubmed import PubMedClient
from synapse.clients.pubtator3 import PubTator3Client
from synapse.config import Settings

pytestmark = pytest.mark.live


def _settings() -> Settings:
    return Settings(_env_file=None)


def test_pubmed_live_smoke() -> None:
    client = PubMedClient.from_settings(_settings())
    try:
        result = client.search('"fish oil"[tiab]', maxdate="1985", retmax=1)
        assert result.count > 0
        assert result.pmids

        articles = client.fetch(result.pmids[:1])
        assert len(articles) == 1
        assert articles[0].pmid == result.pmids[0]
        assert articles[0].title
    finally:
        client.close()


def test_pubtator3_live_smoke() -> None:
    client = PubTator3Client.from_settings(_settings())
    try:
        annotations = client.fetch_annotations(["11080015"])
        assert "11080015" in annotations
        entity_ids = {mention.entity_id for mention in annotations["11080015"]}
        assert "MESH:D005395" in entity_ids
        assert "MESH:D011928" in entity_ids
    finally:
        client.close()


def test_europepmc_live_smoke() -> None:
    client = EuropePMCClient.from_settings(_settings())
    try:
        citations = client.citations("11080015", page_size=2, max_pages=1)
        assert len(citations) >= 1
        assert citations[0].source == "MED"
        assert citations[0].pmid == citations[0].id
    finally:
        client.close()
