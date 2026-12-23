"""Tests for Stage 2 entity extraction and normalization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from synapse.clients.base import SourceError
from synapse.clients.models import EntityMention
from synapse.clients.pubtator3 import parse_biocjson
from synapse.core.extraction import (
    EntityExtractionStage,
    ExtractionConstraints,
    is_valid_curie,
)
from synapse.db.base import EntityType, PaperSource, RunPaperSide, RunStatus
from synapse.db.engine import session_scope
from synapse.db.models import Entity, EntityAlias, Mention, Paper, Run
from synapse.db.repositories import (
    CooccurrenceRepository,
    EntityRepository,
    MentionRepository,
    PaperRepository,
    RunRepository,
)
from synapse.domains.biomedical import BIOMEDICAL_PROFILE

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1] / "fixtures" / "pubtator3" / "biocjson_sample.json"
)


class _FakePubTator:
    def __init__(
        self,
        annotations: dict[str, list[EntityMention]] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.annotations = annotations or {}
        self.error = error
        self.calls: list[list[str]] = []

    def fetch_annotations(
        self, pmids: list[str], *, chunk_size: int = 100
    ) -> dict[str, list[EntityMention]]:
        self.calls.append(list(pmids))
        if self.error is not None:
            raise self.error
        return {pmid: self.annotations[pmid] for pmid in pmids if pmid in self.annotations}


def _fixture_annotations() -> dict[str, list[EntityMention]]:
    payload = json.loads(FIXTURE_PATH.read_text())
    return parse_biocjson(payload)


def _mention(
    entity_id: str,
    name: str,
    entity_type: EntityType,
    *,
    count: int = 1,
    forms: list[str] | None = None,
) -> EntityMention:
    surface_forms = forms if forms is not None else [name]
    return EntityMention(
        entity_id=entity_id,
        name=name,
        entity_type=entity_type,
        mention_count=count,
        sample_text=surface_forms[0] if surface_forms else None,
        surface_forms=surface_forms,
    )


def _seed_run(
    engine: Engine,
    *,
    a: list[str],
    c: list[str],
    excluded: list[str] | None = None,
    scope_key: str = "corpus:testscope",
    completed: bool = True,
) -> tuple[str, dict[str, int]]:
    excluded_ids = excluded or []
    with session_scope(engine) as session:
        paper_repo = PaperRepository(session)
        paper_ids: dict[str, int] = {}
        for pmid in [*a, *c, *excluded_ids]:
            if pmid in paper_ids:
                continue
            paper = paper_repo.upsert(
                source=PaperSource.PUBMED,
                source_id=pmid,
                pmid=pmid,
                title=f"Title {pmid}",
                abstract=f"Abstract {pmid}",
                pub_year=1980,
            )
            paper_ids[pmid] = paper.id
        run_repo = RunRepository(session)
        run = run_repo.create_run("fish oil", "raynaud")
        run_repo.add_papers(run.id, [paper_ids[pmid] for pmid in a], RunPaperSide.A)
        run_repo.add_papers(run.id, [paper_ids[pmid] for pmid in c], RunPaperSide.C)
        if excluded_ids:
            run_repo.add_papers(
                run.id, [paper_ids[pmid] for pmid in excluded_ids], RunPaperSide.EXCLUDED
            )
        run_repo.set_manifest(
            run.id,
            {"stage": "retrieval", "corpus": {"scope_key": scope_key}},
        )
        if completed:
            run_repo.update_status(run.id, RunStatus.RUNNING)
            run_repo.update_status(run.id, RunStatus.COMPLETED)
        return run.id, paper_ids


def test_extraction_persists_entities_aliases_mentions_and_manifest(engine: Engine) -> None:
    run_id, paper_ids = _seed_run(engine, a=["11080015"], c=["10092065"])
    fake = _FakePubTator(_fixture_annotations())
    stage = EntityExtractionStage(engine=engine, pubtator=fake)  # type: ignore[arg-type]

    result = stage.run(run_id)

    assert fake.calls == [["10092065", "11080015"]]
    assert result.mention_count == 8
    assert result.cooccurrence_pair_count == 16
    counts = result.stage_manifest["counts"]
    assert counts["raw_mentions"] == 8
    assert counts["filtered_mentions"] == 8
    assert counts["skipped_by_type"] == {}
    assert counts["skipped_invalid_identifiers"] == 0
    assert counts["entities_upserted"] == 8
    assert counts["mentions_upserted"] == 8
    assert counts["cooccurrence_pairs"] == 16
    assert result.stage_manifest["annotated_pmids"] == ["10092065", "11080015"]
    assert result.stage_manifest["papers_without_annotations"] == []
    assert result.stage_manifest["status"] == "completed"
    assert result.stage_manifest["cooccurrence"] == {
        "scope_key": "corpus:testscope",
        "paper_count": 2,
        "pair_count": 16,
    }

    with session_scope(engine) as session:
        entities = EntityRepository(session)
        mentions = MentionRepository(session)
        aliases = entities.list_aliases("MESH:D017261")
        assert counts["aliases_added"] == session.scalar(
            select(func.count()).select_from(EntityAlias)
        )
        assert {alias.normalized_alias for alias in aliases} >= {
            "glycosylphosphatidylinositols",
            "glycosylphosphatidylinositol",
            "gpi",
        }
        assert all(alias.source == "pubtator3" for alias in aliases)

        fish_oil = entities.get("MESH:D005395")
        assert fish_oil is not None
        assert fish_oil.name == "Fish Oils"
        assert fish_oil.entity_type is EntityType.CHEMICAL
        assert fish_oil.source_db == "pubtator3"
        gene = entities.get("NCBIGene:18700")
        assert gene is not None
        assert gene.entity_type is EntityType.GENE
        assert gene.name == "Piga"

        for alias, expected_id in [
            ("GPI", "MESH:D017261"),
            ("glycosylphosphatidylinositol", "MESH:D017261"),
            ("  gpi ", "MESH:D017261"),
            ("fish oil", "MESH:D005395"),
            ("Fish Oils", "MESH:D005395"),
            ("Pig-a", "NCBIGene:18700"),
            ("Piga", "NCBIGene:18700"),
        ]:
            assert [entity.entity_id for entity in entities.resolve_alias(alias)] == [expected_id]

        assert [e.entity_id for e in mentions.entities_for_paper(paper_ids["11080015"])] == [
            "MESH:D005395",
            "MESH:D011928",
        ]
        paper_mentions = mentions.entities_for_paper(paper_ids["10092065"])
        assert [entity.entity_id for entity in paper_mentions] == [
            "MESH:C537277",
            "MESH:D002972",
            "MESH:D006017",
            "MESH:D006130",
            "MESH:D017261",
            "NCBIGene:18700",
        ]
        gpi_mention = session.scalar(
            select(Mention).where(
                Mention.paper_id == paper_ids["10092065"],
                Mention.entity_id == "MESH:D017261",
            )
        )
        assert gpi_mention is not None
        assert gpi_mention.mention_count == 4
        assert gpi_mention.sample_text == "glycosylphosphatidylinositol"
        assert gpi_mention.source.value == "pubtator3"
        assert gpi_mention.confidence == 1.0

        cooccurrence = CooccurrenceRepository(session)
        assert cooccurrence.lookup("corpus:testscope", "MESH:D017261", "NCBIGene:18700") == 1
        assert cooccurrence.lookup("corpus:testscope", "MESH:D005395", "MESH:D011928") == 1
        assert cooccurrence.lookup("corpus:testscope", "MESH:D005395", "MESH:D017261") == 0
        assert len(cooccurrence.top_pairs("corpus:testscope", limit=100)) == 16

        run = session.get(Run, run_id)
        assert run is not None
        assert run.status is RunStatus.COMPLETED
        assert run.manifest["corpus"]["scope_key"] == "corpus:testscope"
        assert run.manifest["stage"] == "retrieval"
        assert run.manifest["entity_extraction"] == result.stage_manifest
        assert session.scalar(select(func.count()).select_from(Entity)) == 8
        assert session.scalar(select(func.count()).select_from(Mention)) == 8


def test_type_filtering_and_custom_allowed_types(engine: Engine) -> None:
    run_id, paper_ids = _seed_run(engine, a=["1"], c=[])
    annotations = {
        "1": [
            _mention("MESH:C1", "Chemical", EntityType.CHEMICAL, forms=["chemical"]),
            _mention("UniProt:P1", "Protein", EntityType.PROTEIN, forms=["protein"]),
            _mention("Reactome:R1", "Pathway", EntityType.PATHWAY, forms=["pathway"]),
            _mention("X:OTHER", "Other", EntityType.OTHER, forms=["other"]),
        ]
    }
    stage = EntityExtractionStage(
        engine=engine,
        pubtator=_FakePubTator(annotations),  # type: ignore[arg-type]
    )

    result = stage.run(run_id)

    counts = result.stage_manifest["counts"]
    assert counts["raw_mentions"] == 4
    assert counts["filtered_mentions"] == 2
    assert counts["skipped_by_type"] == {"OTHER": 1, "PROTEIN": 1}
    assert counts["entities_upserted"] == 2
    assert result.cooccurrence_pair_count == 1
    with session_scope(engine) as session:
        entities = EntityRepository(session)
        assert entities.get("MESH:C1") is not None
        pathway = entities.get("Reactome:R1")
        assert pathway is not None
        assert pathway.entity_type is EntityType.PATHWAY
        assert entities.get("UniProt:P1") is None
        assert entities.get("X:OTHER") is None
        assert MentionRepository(session).count_for_entity("MESH:C1") == 1

    custom_run_id, _ = _seed_run(engine, a=["2"], c=[])
    custom_stage = EntityExtractionStage(
        engine=engine,
        pubtator=_FakePubTator(
            {
                "2": [
                    _mention("MESH:C2", "Chemical", EntityType.CHEMICAL),
                    _mention("UniProt:P2", "Protein", EntityType.PROTEIN),
                ]
            }
        ),  # type: ignore[arg-type]
    )
    custom_result = custom_stage.run(
        custom_run_id,
        constraints=ExtractionConstraints(allowed_entity_types=frozenset({EntityType.PROTEIN})),
    )
    assert custom_result.stage_manifest["counts"]["filtered_mentions"] == 1
    assert custom_result.stage_manifest["counts"]["skipped_by_type"] == {"CHEMICAL": 1}
    assert custom_result.stage_manifest["allowed_entity_types"] == ["PROTEIN"]
    with session_scope(engine) as session:
        entities = EntityRepository(session)
        assert entities.get("UniProt:P2") is not None
        assert entities.get("MESH:C2") is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("MESH:D005395", True),
        ("NCBIGene:18700", True),
        ("  MESH:D1  ", True),
        ("-", False),
        ("no-colon", False),
        ("MESH:", False),
        ("MESH:D 1", False),
        ("", False),
    ],
)
def test_is_valid_curie(value: str, expected: bool) -> None:
    assert is_valid_curie(value) is expected


def test_invalid_identifiers_are_skipped_and_counted(engine: Engine) -> None:
    run_id, _ = _seed_run(engine, a=["3"], c=[])
    annotations = {
        "3": [
            _mention("-", "Unknown", EntityType.CHEMICAL, forms=["unknown"]),
            _mention("no-colon", "Broken", EntityType.DISEASE, forms=["broken"]),
            _mention(" MESH:D9 ", "Valid", EntityType.CHEMICAL, forms=["valid"]),
        ]
    }
    stage = EntityExtractionStage(
        engine=engine,
        pubtator=_FakePubTator(annotations),  # type: ignore[arg-type]
    )

    result = stage.run(run_id)

    counts = result.stage_manifest["counts"]
    assert counts["raw_mentions"] == 3
    assert counts["filtered_mentions"] == 1
    assert counts["skipped_invalid_identifiers"] == 2
    with session_scope(engine) as session:
        entities = EntityRepository(session)
        assert entities.get("MESH:D9") is not None
        assert entities.get("-") is None
        assert entities.get("no-colon") is None
        assert session.scalar(select(func.count()).select_from(Mention)) == 1


def test_excluded_papers_are_not_annotated(engine: Engine) -> None:
    run_id, paper_ids = _seed_run(
        engine, a=["101"], c=["201"], excluded=["301"], scope_key="corpus:excluded"
    )
    annotations = {
        "101": [
            _mention("MESH:A1", "A one", EntityType.CHEMICAL),
            _mention("MESH:A2", "A two", EntityType.DISEASE),
        ],
        "201": [
            _mention("MESH:C1", "C one", EntityType.CHEMICAL),
            _mention("MESH:C2", "C two", EntityType.DISEASE),
        ],
        "301": [
            _mention("MESH:X1", "X one", EntityType.CHEMICAL),
            _mention("MESH:X2", "X two", EntityType.DISEASE),
        ],
    }
    fake = _FakePubTator(annotations)
    stage = EntityExtractionStage(engine=engine, pubtator=fake)  # type: ignore[arg-type]

    result = stage.run(run_id)

    assert fake.calls == [["101", "201"]]
    assert result.stage_manifest["requested_pmids"] == ["101", "201"]
    assert result.cooccurrence_pair_count == 2
    with session_scope(engine) as session:
        entities = EntityRepository(session)
        assert entities.get("MESH:X1") is None
        assert MentionRepository(session).entities_for_paper(paper_ids["301"]) == []
        cooccurrence = CooccurrenceRepository(session)
        assert cooccurrence.lookup("corpus:excluded", "MESH:A1", "MESH:A2") == 1
        assert cooccurrence.lookup("corpus:excluded", "MESH:C1", "MESH:C2") == 1
        assert cooccurrence.lookup("corpus:excluded", "MESH:X1", "MESH:X2") == 0


def test_rerun_is_idempotent(engine: Engine) -> None:
    run_id, _ = _seed_run(engine, a=["11080015"], c=["10092065"])
    annotations = _fixture_annotations()
    stage = EntityExtractionStage(
        engine=engine,
        pubtator=_FakePubTator(annotations),  # type: ignore[arg-type]
    )

    first = stage.run(run_id)
    with session_scope(engine) as session:
        counts_after_first = {
            "entities": session.scalar(select(func.count()).select_from(Entity)),
            "aliases": session.scalar(select(func.count()).select_from(EntityAlias)),
            "mentions": session.scalar(select(func.count()).select_from(Mention)),
            "papers": session.scalar(select(func.count()).select_from(Paper)),
        }
    second = stage.run(run_id)

    assert second.stage_manifest["counts"] == first.stage_manifest["counts"]
    assert second.stage_manifest["cooccurrence"] == first.stage_manifest["cooccurrence"]
    with session_scope(engine) as session:
        counts_after_second = {
            "entities": session.scalar(select(func.count()).select_from(Entity)),
            "aliases": session.scalar(select(func.count()).select_from(EntityAlias)),
            "mentions": session.scalar(select(func.count()).select_from(Mention)),
            "papers": session.scalar(select(func.count()).select_from(Paper)),
        }
        assert counts_after_second == counts_after_first
        assert len(CooccurrenceRepository(session).top_pairs("corpus:testscope", limit=100)) == 16


def test_papers_without_annotations_are_reported(engine: Engine) -> None:
    run_id, _ = _seed_run(engine, a=["101", "102"], c=["201"])
    annotations = {"101": [_mention("MESH:D1", "Entity one", EntityType.CHEMICAL, forms=["one"])]}
    fake = _FakePubTator(annotations)
    stage = EntityExtractionStage(engine=engine, pubtator=fake)  # type: ignore[arg-type]

    result = stage.run(run_id)

    assert fake.calls == [["101", "102", "201"]]
    assert result.stage_manifest["annotated_pmids"] == ["101"]
    assert result.stage_manifest["papers_without_annotations"] == ["102", "201"]
    assert result.stage_manifest["counts"]["raw_mentions"] == 1
    assert result.stage_manifest["counts"]["filtered_mentions"] == 1


def test_failure_records_stage_error_and_preserves_manifest(engine: Engine) -> None:
    run_id, _ = _seed_run(engine, a=["101"], c=["201"])
    stage = EntityExtractionStage(
        engine=engine,
        pubtator=_FakePubTator(error=SourceError("pubtator down")),  # type: ignore[arg-type]
    )

    with pytest.raises(SourceError):
        stage.run(run_id)

    with session_scope(engine) as session:
        run = session.get(Run, run_id)
        assert run is not None
        assert run.status is RunStatus.COMPLETED
        assert run.manifest["stage"] == "retrieval"
        assert run.manifest["corpus"]["scope_key"] == "corpus:testscope"
        entity_extraction = run.manifest["entity_extraction"]
        assert entity_extraction["status"] == "failed"
        assert "pubtator down" in entity_extraction["error"]
        assert session.scalar(select(func.count()).select_from(Entity)) == 0
        assert session.scalar(select(func.count()).select_from(Mention)) == 0


def test_stage_validates_run_and_manifest(engine: Engine) -> None:
    stage = EntityExtractionStage(
        engine=engine,
        pubtator=_FakePubTator(),  # type: ignore[arg-type]
    )

    with pytest.raises(LookupError):
        stage.run("missing-run")

    with session_scope(engine) as session:
        run = RunRepository(session).create_run("fish oil", "raynaud")
        run_id = run.id

    with pytest.raises(ValueError):
        stage.run(run_id)


def test_domain_profile_concept_schema_drives_default_filtering(engine: Engine) -> None:
    run_id, _ = _seed_run(engine, a=["101"], c=["201"])
    annotations = {
        "101": [
            _mention("MESH:D1", "Chemical one", EntityType.CHEMICAL),
            _mention("NCBIGene:1", "Gene one", EntityType.GENE),
        ],
        "201": [_mention("NCBIGene:2", "Gene two", EntityType.GENE)],
    }
    profile = BIOMEDICAL_PROFILE.model_copy(
        update={
            "name": "custom-concepts",
            "concepts": BIOMEDICAL_PROFILE.concepts.model_copy(
                update={
                    "id": "custom-concepts",
                    "version": "2",
                    "default_allowed_types": ("GENE",),
                }
            ),
        }
    )
    stage = EntityExtractionStage(
        engine=engine,
        pubtator=_FakePubTator(annotations),  # type: ignore[arg-type]
        domain_profile=profile,
    )

    result = stage.run(run_id)

    assert result.stage_manifest["allowed_entity_types"] == ["GENE"]
    assert result.stage_manifest["concept_schema"] == {
        "id": "custom-concepts",
        "version": "2",
        "allowed_types": ["GENE"],
    }
    assert result.stage_manifest["counts"]["raw_mentions"] == 3
    assert result.stage_manifest["counts"]["filtered_mentions"] == 2
    assert result.stage_manifest["counts"]["skipped_by_type"] == {"CHEMICAL": 1}
    with session_scope(engine) as session:
        repo = EntityRepository(session)
        assert repo.get("MESH:D1") is None
        assert repo.get("NCBIGene:1") is not None
        assert repo.get("NCBIGene:2") is not None

    # Explicit concept types override the profile defaults.
    stage_override = EntityExtractionStage(
        engine=engine,
        pubtator=_FakePubTator(annotations),  # type: ignore[arg-type]
        domain_profile=profile,
    )
    override_result = stage_override.run(
        run_id,
        constraints=ExtractionConstraints(allowed_concept_types=frozenset({"CHEMICAL"})),
    )
    assert override_result.stage_manifest["allowed_entity_types"] == ["CHEMICAL"]
    assert override_result.stage_manifest["counts"]["filtered_mentions"] == 1


def test_fixture_surface_forms_are_grounded_in_passages() -> None:
    payload = json.loads(FIXTURE_PATH.read_text())
    mentions = parse_biocjson(payload)
    total_forms = 0

    for document in payload["PubTator3"]:
        pmid = str(document["id"])
        passage_text = " ".join(
            str(passage.get("text", "")) for passage in document.get("passages", [])
        ).lower()
        for mention in mentions.get(pmid, []):
            assert mention.surface_forms
            for form in mention.surface_forms:
                total_forms += 1
                assert form.lower() in passage_text

    assert total_forms == 9
