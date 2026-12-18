"""End-to-end persistence test across the repository layer."""

from __future__ import annotations

from sqlalchemy.engine import Engine

from synapse.db.base import (
    EntityType,
    MentionSource,
    NoveltyStatus,
    PaperSource,
    RunPaperSide,
    RunStatus,
)
from synapse.db.engine import create_session_factory, session_scope
from synapse.db.repositories import (
    BridgeRecord,
    BridgeRepository,
    CooccurrenceRepository,
    EntityRepository,
    HttpCacheRepository,
    HypothesisRepository,
    LLMCallRepository,
    MentionRepository,
    PaperRepository,
    RunRepository,
)


def test_miniature_run_persists_end_to_end(engine: Engine) -> None:
    scope_key = "corpus:before_year=1986"
    with session_scope(engine) as session:
        papers = PaperRepository(session)
        entities = EntityRepository(session)
        mentions = MentionRepository(session)
        runs = RunRepository(session)

        run = runs.create_run(
            "fish oil",
            "Raynaud's syndrome",
            constraints={"before_year": 1986},
            config_snapshot={"model": "gpt-4o-mini", "prompt_template_version": "v1"},
            pipeline_version="0.1.0",
        )
        runs.update_status(run.id, RunStatus.RUNNING)

        fish_oil = entities.upsert(
            entity_id="MESH:D005395",
            name="Fish Oils",
            entity_type=EntityType.CHEMICAL,
            source_db="pubtator3",
        )
        viscosity = entities.upsert(
            entity_id="MESH:D014783",
            name="Blood Viscosity",
            entity_type=EntityType.PHENOTYPE,
            source_db="pubtator3",
        )
        raynaud = entities.upsert(
            entity_id="MESH:D011928",
            name="Raynaud Disease",
            entity_type=EntityType.DISEASE,
            source_db="pubtator3",
        )
        entities.add_alias(fish_oil.entity_id, "fish oil", "pubtator3")
        entities.add_alias(viscosity.entity_id, "blood viscosity", "pubtator3")
        entities.add_alias(raynaud.entity_id, "Raynaud's syndrome", "pubtator3")

        paper_a = papers.upsert(
            source=PaperSource.PUBMED,
            source_id="1001",
            pmid="1001",
            title="Dietary fish oil lowers blood viscosity",
            abstract="Fish oil supplementation reduced blood viscosity.",
            pub_year=1985,
        )
        paper_c = papers.upsert(
            source=PaperSource.PUBMED,
            source_id="1002",
            pmid="1002",
            title="Blood viscosity in Raynaud's disease",
            abstract="Raised blood viscosity was observed in Raynaud disease.",
            pub_year=1984,
        )
        direct = papers.upsert(
            source=PaperSource.PUBMED,
            source_id="1003",
            pmid="1003",
            title="Fish oil for Raynaud's syndrome",
            abstract="Direct co-mention paper excluded from the bridge corpus.",
            pub_year=1984,
        )

        for paper, entity_id in [
            (paper_a, fish_oil.entity_id),
            (paper_a, viscosity.entity_id),
            (paper_c, viscosity.entity_id),
            (paper_c, raynaud.entity_id),
            (direct, fish_oil.entity_id),
            (direct, raynaud.entity_id),
        ]:
            mentions.upsert_mention(
                paper_id=paper.id,
                entity_id=entity_id,
                source=MentionSource.PUBTATOR3,
                mention_count=1,
            )

        runs.add_papers(run.id, [paper_a.id], RunPaperSide.A)
        runs.add_papers(run.id, [paper_c.id], RunPaperSide.C)
        runs.add_papers(run.id, [direct.id], RunPaperSide.EXCLUDED)

        cooccurrence = CooccurrenceRepository(session)
        cooccurrence.rebuild(scope_key, [paper_a.id, paper_c.id])

        BridgeRepository(session).replace_bridges(
            run.id,
            [
                BridgeRecord(
                    entity_id=viscosity.entity_id,
                    rank=1,
                    score=0.83,
                    paper_count_a=1,
                    paper_count_c=1,
                    novelty_flag=True,
                    details={"pmids_a": ["1001"], "pmids_c": ["1002"]},
                )
            ],
        )

        llm_calls = LLMCallRepository(session)
        llm_calls.record_call(
            run_id=run.id,
            stage="synthesis",
            model="gpt-4o-mini",
            prompt_template_version="v1",
            messages=[{"role": "user", "content": "synthesize"}],
            response_text="Fish oil lowers blood viscosity, which worsens Raynaud's.",
            cost_usd=0.004,
        )
        http_cache = HttpCacheRepository(session)
        http_cache.put_response(
            source="pubmed",
            method="GET",
            url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "pubmed", "id": "1001,1002"},
            body=b"<PubmedArticleSet/>",
            status_code=200,
            content_type="application/xml",
        )

        HypothesisRepository(session).save(
            run_id=run.id,
            hypothesis_text="Fish oil may improve Raynaud's syndrome by reducing blood viscosity.",
            causal_chain=[
                {
                    "step": 1,
                    "from": "fish oil",
                    "to": "blood viscosity",
                    "effect": "decreases",
                    "pmids": ["1001"],
                },
                {
                    "step": 2,
                    "from": "blood viscosity",
                    "to": "Raynaud's syndrome",
                    "effect": "decreases",
                    "pmids": ["1002"],
                },
            ],
            confidence_score=0.7,
            novelty_score=0.9,
            novelty_status=NoveltyStatus.NOVEL,
            model="gpt-4o-mini",
            prompt_template_version="v1",
            pipeline_version="0.1.0",
        )
        runs.update_status(run.id, RunStatus.COMPLETED)
        run_id = run.id

    factory = create_session_factory(engine)
    with factory() as session:
        runs = RunRepository(session)
        loaded_run = runs.get(run_id)
        assert loaded_run is not None
        assert loaded_run.status is RunStatus.COMPLETED
        assert loaded_run.started_at is not None
        assert loaded_run.finished_at is not None
        assert runs.get_paper_ids(run_id, RunPaperSide.EXCLUDED) == [direct.id]
        assert (
            CooccurrenceRepository(session).lookup(
                scope_key, fish_oil.entity_id, viscosity.entity_id
            )
            == 1
        )
        assert (
            CooccurrenceRepository(session).lookup(scope_key, fish_oil.entity_id, raynaud.entity_id)
            == 0
        )
        assert (
            CooccurrenceRepository(session).lookup(
                scope_key, viscosity.entity_id, raynaud.entity_id
            )
            == 1
        )
        bridges = BridgeRepository(session).list_ranked(run_id)
        assert [bridge.entity_id for bridge in bridges] == [viscosity.entity_id]
        assert [h.run_id for h in HypothesisRepository(session).list_for_run(run_id)] == [run_id]
        assert LLMCallRepository(session).total_cost(run_id) == 0.004
        assert (
            HttpCacheRepository(session)
            .get_response(
                source="pubmed",
                method="GET",
                url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                params={"db": "pubmed", "id": "1001,1002"},
            )
            .body
            == b"<PubmedArticleSet/>"
        )
