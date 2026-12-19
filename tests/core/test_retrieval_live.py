"""Opt-in live smoke test for Stage 1 retrieval.

Run with ``uv run pytest -m live``. Makes a handful of real requests to PubMed
and is excluded from the default test run and CI.
"""

from __future__ import annotations

import pytest
from sqlalchemy.engine import Engine

from synapse.clients.europepmc import EuropePMCClient
from synapse.clients.pubmed import PubMedClient
from synapse.config import Settings
from synapse.core.queries import QuerySpec, RetrievalConstraints
from synapse.core.retrieval import RetrievalStage

pytestmark = pytest.mark.live


def test_retrieval_stage_live_swanson_smoke(engine: Engine) -> None:
    settings = Settings(_env_file=None)
    pubmed = PubMedClient.from_settings(settings)
    europepmc = EuropePMCClient.from_settings(settings)
    try:
        stage = RetrievalStage(engine=engine, pubmed=pubmed, europepmc=europepmc)
        result = stage.run(
            "fish oil",
            "raynaud",
            constraints=RetrievalConstraints(
                before_year=1986,
                max_search_ids=100,
                max_papers_per_side=5,
                max_direct_ids=0,
                citation_check_limit=0,
            ),
            query_a=QuerySpec(text="fish oil", synonyms=("fish oils",)),
            query_c=QuerySpec(text="raynaud"),
        )

        manifest = result.manifest
        assert manifest["entity_a"]["total_hits"] > 0
        assert manifest["entity_c"]["total_hits"] > 0
        assert manifest["disjointness"]["direct_cooccurrence_count"] == 0
        assert manifest["disjointness"]["status"] == "disjoint"
        assert 1 <= len(manifest["corpus"]["pmids_a"]) <= 5
        assert 1 <= len(manifest["corpus"]["pmids_c"]) <= 5
        assert manifest["missing_pmids"] == []
    finally:
        pubmed.close()
        europepmc.close()
