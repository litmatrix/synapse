"""Opt-in live smoke test for retrieval -> extraction -> bridge scoring.

Run with ``uv run pytest -m live``. Excluded from the default test run and CI.
"""

from __future__ import annotations

import pytest
from sqlalchemy.engine import Engine

from synapse.clients.europepmc import EuropePMCClient
from synapse.clients.pubmed import PubMedClient
from synapse.clients.pubtator3 import PubTator3Client
from synapse.config import Settings
from synapse.core.bridges import BridgeScoringStage
from synapse.core.extraction import EntityExtractionStage
from synapse.core.queries import QuerySpec, RetrievalConstraints
from synapse.core.retrieval import RetrievalStage

pytestmark = pytest.mark.live


def test_retrieval_to_bridge_live_smoke(engine: Engine) -> None:
    settings = Settings(_env_file=None)
    pubmed = PubMedClient.from_settings(settings)
    pubtator = PubTator3Client.from_settings(settings)
    europepmc = EuropePMCClient.from_settings(settings)
    try:
        retrieval = RetrievalStage(engine=engine, pubmed=pubmed, europepmc=europepmc)
        retrieval_result = retrieval.run(
            "fish oil",
            "raynaud",
            constraints=RetrievalConstraints(
                before_year=1986,
                max_search_ids=50,
                max_papers_per_side=10,
                max_direct_ids=0,
                citation_check_limit=0,
            ),
            query_a=QuerySpec(text="fish oil", synonyms=("fish oils",)),
            query_c=QuerySpec(text="raynaud"),
        )
        EntityExtractionStage(engine=engine, pubtator=pubtator).run(retrieval_result.run_id)
        bridge_result = BridgeScoringStage(engine=engine).run(retrieval_result.run_id)

        assert bridge_result.stage_manifest["status"] == "completed"
        assert bridge_result.stage_manifest["scoring_version"] == "bridge-score-v1"
        assert bridge_result.stage_manifest["corpus"]["papers_a"] <= 10
        assert bridge_result.stage_manifest["corpus"]["papers_c"] <= 10
        assert bridge_result.stage_manifest["novelty"]["strictly_novel"] is True
        for bridge in bridge_result.bridges:
            assert bridge.rank >= 1
            assert bridge.details is not None
            assert bridge.details["pmids_a"]
            assert bridge.details["pmids_c"]
    finally:
        pubmed.close()
        pubtator.close()
        europepmc.close()
