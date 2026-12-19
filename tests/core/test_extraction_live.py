"""Opt-in live smoke test for Stage 2 entity extraction.

Run with ``uv run pytest -m live``. Fetches annotations from PubTator3 for two
known PMIDs and is excluded from the default test run and CI.
"""

from __future__ import annotations

import pytest
from sqlalchemy.engine import Engine

from synapse.clients.pubtator3 import PubTator3Client
from synapse.config import Settings
from synapse.core.extraction import EntityExtractionStage
from synapse.db.base import PaperSource, RunPaperSide, RunStatus
from synapse.db.engine import session_scope
from synapse.db.repositories import (
    CooccurrenceRepository,
    EntityRepository,
    PaperRepository,
    RunRepository,
)

pytestmark = pytest.mark.live


def test_entity_extraction_live_smoke(engine: Engine) -> None:
    with session_scope(engine) as session:
        papers = PaperRepository(session)
        paper_a = papers.upsert(
            source=PaperSource.PUBMED,
            source_id="11080015",
            pmid="11080015",
            title="Text-based discovery in biomedicine",
            abstract="fish oil and Raynaud's disease",
        )
        paper_c = papers.upsert(
            source=PaperSource.PUBMED,
            source_id="10092065",
            pmid="10092065",
            title="Developmental abnormalities of glycosylphosphatidylinositol-anchor-deficient",
            abstract="Pig-a, GPI, glycosylphosphatidylinositol",
        )
        runs = RunRepository(session)
        run = runs.create_run("fish oil", "raynaud")
        runs.add_papers(run.id, [paper_a.id], RunPaperSide.A)
        runs.add_papers(run.id, [paper_c.id], RunPaperSide.C)
        runs.set_manifest(
            run.id,
            {"stage": "retrieval", "corpus": {"scope_key": "corpus:live-extraction"}},
        )
        runs.update_status(run.id, RunStatus.RUNNING)
        runs.update_status(run.id, RunStatus.COMPLETED)
        run_id = run.id

    settings = Settings(_env_file=None)
    client = PubTator3Client.from_settings(settings)
    try:
        stage = EntityExtractionStage(engine=engine, pubtator=client)
        result = stage.run(run_id)

        assert result.stage_manifest["status"] == "completed"
        assert result.mention_count >= 8
        with session_scope(engine) as session:
            entities = EntityRepository(session)
            for entity_id in ["MESH:D005395", "MESH:D011928", "MESH:D017261", "NCBIGene:18700"]:
                assert entities.get(entity_id) is not None
            assert [e.entity_id for e in entities.resolve_alias("GPI")] == ["MESH:D017261"]
            assert [
                e.entity_id for e in entities.resolve_alias("glycosylphosphatidylinositol")
            ] == ["MESH:D017261"]
            assert (
                CooccurrenceRepository(session).lookup(
                    "corpus:live-extraction", "MESH:D017261", "NCBIGene:18700"
                )
                == 1
            )
    finally:
        client.close()
