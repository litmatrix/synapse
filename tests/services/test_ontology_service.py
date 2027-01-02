"""Service tests for ontology catalog persistence, mapping, validation, and archive integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from synapse.db.base import EntityType, PaperSource
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import (
    DocumentClaim,
    DocumentConcept,
    Entity,
    EntityAlias,
    Mention,
    OntologyAlias,
    OntologyMapping,
    OntologyTerm,
    Paper,
)
from synapse.db.repositories import LocalRunRepository, PaperRepository
from synapse.services import (
    LibraryService,
    OntologyMappingError,
    OntologyService,
    export_library,
    import_export,
)

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "ontology"


def _seed(engine: Engine) -> dict[str, Any]:
    with session_scope(engine) as session:
        paper = PaperRepository(session).upsert(
            source=PaperSource.PUBMED,
            source_id="101",
            pmid="101",
            title="Fish Oil and Raynaud Study",
            abstract="Fish oil improves Raynaud symptoms.",
            mesh_terms=["Fish Oil", "DHA"],
        )
        paper_id = int(paper.id)
        session.add_all(
            [
                DocumentConcept(
                    document_id=paper_id,
                    normalized_name="fish oil",
                    name="Fish Oil",
                    concept_type="CHEMICAL",
                    mention_count=1,
                    confidence=0.9,
                    evidence_quotes=[{"chunk_index": 0, "quote": "Fish oil"}],
                ),
                DocumentConcept(
                    document_id=paper_id,
                    normalized_name="unknown molecule",
                    name="Unknown Molecule",
                    concept_type="CHEMICAL",
                    mention_count=1,
                    confidence=0.7,
                    evidence_quotes=[{"chunk_index": 0, "quote": "Unknown molecule"}],
                ),
            ]
        )
        session.add(
            DocumentClaim(
                document_id=paper_id,
                subject="DHA",
                predicate="improves",
                object="Raynaud phenomenon",
                subject_normalized="dha",
                object_normalized="raynaud phenomenon",
                confidence=0.85,
                chunk_index=0,
                evidence_quote="DHA improves Raynaud phenomenon.",
                claim_key="claim-1",
                polarity="positive",
                qualifiers=[],
            )
        )
        entity = Entity(
            entity_id="MESH:D005395",
            name="Fish Oil",
            entity_type=EntityType.CHEMICAL,
            source_db="pubmed",
        )
        session.add(entity)
        session.flush()
        session.add(
            EntityAlias(
                entity_id=entity.entity_id,
                alias="omega-3 fatty acids",
                normalized_alias="omega 3 fatty acids",
                source="pubtator3",
            )
        )
        session.flush()
        session.add(
            Mention(
                paper_id=paper_id,
                entity_id=entity.entity_id,
                mention_count=2,
                sample_text="fish oil",
                source="pubtator3",
                confidence=0.9,
            )
        )
        local_run = LocalRunRepository(session).create_run(
            query="How does coolant flow prevent thermal runaway?",
            domain_profile="engineering",
            document_ids=[paper_id],
        )
        run_id = local_run.id
        local_run.status = "completed"
        local_run.report = {
            "query": local_run.query,
            "patterns": [
                {
                    "pattern_id": "cross_domain_transfer:fixture",
                    "kind": "cross_domain_transfer",
                    "subject": "Coolant Flow",
                    "object": "Thermal Runaway",
                }
            ],
            "hypotheses": [],
        }
    return {"paper_id": paper_id, "local_run_id": run_id}


def _count(engine: Engine, model: Any) -> int:
    with session_scope(engine) as session:
        return int(session.scalar(select(func.count()).select_from(model)) or 0)


def test_sync_catalog_validate_list_and_errors(engine: Engine) -> None:
    service = OntologyService(engine=engine)
    validation = service.sync_profile_terms("biomedical")
    assert validation.valid is True
    assert validation.term_count >= 4
    assert validation.alias_count >= 5
    assert _count(engine, OntologyTerm) >= 4
    assert _count(engine, OntologyAlias) >= 5
    assert (
        service.sync_profile_terms("biomedical").mapping_profile_hash
        == validation.mapping_profile_hash
    )
    assert _count(engine, OntologyTerm) == validation.term_count

    all_terms = service.list_catalog(profile_name="biomedical")
    assert {term.canonical_id for term in all_terms} >= {
        "MESH:D005395",
        "CHEBI:28125",
        "HP:0001041",
        "MESH:D012805",
    }
    chebi = service.list_catalog(profile_name="biomedical", ontology="chebi")
    assert [term.canonical_id for term in chebi] == ["CHEBI:28125"]
    active = service.list_catalog(profile_name="biomedical", status="active")
    assert all(term.status == "active" for term in active)
    with pytest.raises(OntologyMappingError) as bad_status:
        service.list_catalog(profile_name="biomedical", status="bogus")
    assert bad_status.value.code == "invalid_argument"

    valid_file = service.validate_mapping_file(
        FIXTURE_DIR / "biomedical_mapping.json", profile_name="biomedical"
    )
    assert valid_file.valid is True
    assert valid_file.term_count == 3
    assert valid_file.alias_count == 3
    assert valid_file.override_count == 1
    invalid_file = service.validate_mapping_file(
        FIXTURE_DIR / "invalid_mapping.json", profile_name="biomedical"
    )
    assert invalid_file.valid is False
    assert any("invalid_canonical_prefix" in error for error in invalid_file.errors)
    assert any("override_missing_term" in error for error in invalid_file.errors)

    with pytest.raises(OntologyMappingError) as missing_file:
        service.validate_mapping_file(FIXTURE_DIR / "missing.json")
    assert missing_file.value.code == "ontology_mapping_invalid"
    with pytest.raises(OntologyMappingError) as bad_profile:
        service.resolve_surface("fish oil", profile_name="missing-profile")
    assert bad_profile.value.code == "ontology_profile_incompatible"


def test_map_paper_and_run_persist_idempotently_and_filter(engine: Engine) -> None:
    ids = _seed(engine)
    paper_id = ids["paper_id"]
    run_id = ids["local_run_id"]
    service = OntologyService(engine=engine)
    service.sync_profile_terms("biomedical")
    mappings = service.map_paper(paper_id, domain_profile="biomedical")
    by_target = {(item.target_kind, item.target_ref): item for item in mappings}
    assert by_target[("concept", "mesh:0:fish oil")].canonical_id == "MESH:D005395"
    assert by_target[("concept", "mesh:0:fish oil")].status == "mapped_exact"
    assert by_target[("concept", "mesh:1:dha")].canonical_id == "CHEBI:28125"
    assert by_target[("concept", "mesh:1:dha")].status == "mapped_synonym"
    assert by_target[("claim_subject", "1")].canonical_id == "CHEBI:28125"
    assert by_target[("claim_object", "1")].canonical_id == "HP:0001041"
    assert by_target[("entity", "entity:MESH:D005395")].canonical_id == "MESH:D005395"
    assert by_target[("entity", "entity:MESH:D005395:alias:1")].canonical_id == "MESH:D005395"
    unknown = next(item for item in mappings if item.surface_form == "Unknown Molecule")
    assert unknown.status == "unmapped"
    assert unknown.canonical_id is None
    assert unknown.candidates == []
    assert unknown.surface_form == "Unknown Molecule"

    total_before = _count(engine, OntologyMapping)
    repeated = service.map_paper(paper_id, domain_profile="biomedical")
    assert len(repeated) == len(mappings)
    assert _count(engine, OntologyMapping) == total_before

    filtered = service.list_mappings(paper_id=paper_id, ontology="chebi")
    assert {item.canonical_id for item in filtered} == {"CHEBI:28125"}
    filtered = service.list_mappings(paper_id=paper_id, status="unmapped")
    assert {item.surface_form for item in filtered} == {"Unknown Molecule"}
    filtered = service.list_mappings(paper_id=paper_id, profile_name="biomedical")
    assert len(filtered) == len(mappings)
    with pytest.raises(OntologyMappingError) as bad_status:
        service.list_mappings(status="bogus")
    assert bad_status.value.code == "invalid_argument"

    engineering_service = service
    engineering_service.sync_profile_terms("engineering")
    run_mappings = service.map_run(run_id, local=True, domain_profile="engineering")
    pattern_mappings = {
        (item.target_kind, item.target_ref): item
        for item in run_mappings
        if item.target_kind == "pattern_concept"
    }
    assert (
        pattern_mappings[("pattern_concept", "cross_domain_transfer:fixture:subject")].canonical_id
        == "CUSTOM:COOLANT_FLOW"
    )
    assert (
        pattern_mappings[("pattern_concept", "cross_domain_transfer:fixture:object")].canonical_id
        == "CUSTOM:THERMAL_RUNAWAY"
    )
    assert all(item.scope_kind == "local_run" for item in run_mappings)
    assert all(item.scope_id == run_id for item in run_mappings)
    run_total = _count(engine, OntologyMapping)
    service.map_run(run_id, local=True, domain_profile="engineering")
    assert _count(engine, OntologyMapping) == run_total

    with pytest.raises(OntologyMappingError) as missing_paper:
        service.map_paper(9999)
    assert missing_paper.value.code == "ontology_mapping_failed"
    with pytest.raises(OntologyMappingError) as missing_run:
        service.map_run("missing-run", local=True)
    assert missing_run.value.code == "run_not_found"


def test_ontology_archive_roundtrip_and_paper_cascade(engine: Engine, tmp_path: Path) -> None:
    ids = _seed(engine)
    service = OntologyService(engine=engine)
    service.sync_profile_terms("biomedical")
    mappings = service.map_paper(ids["paper_id"], domain_profile="biomedical")
    LibraryService(engine=engine).save_paper(ids["paper_id"])
    archive = tmp_path / "ontology-library.zip"
    exported = export_library(engine, archive)
    assert exported.manifest.counts["ontology_terms"] >= 4
    assert exported.manifest.counts["ontology_aliases"] >= 5
    assert exported.manifest.counts["ontology_mappings"] == len(mappings)

    target_url = f"sqlite:///{tmp_path / 'ontology-target.db'}"
    run_migrations(target_url)
    target_engine = create_db_engine(target_url)
    try:
        imported = import_export(target_engine, archive)
        assert imported.imported_counts["ontology_mappings"] == len(mappings)
        assert _count(target_engine, OntologyMapping) == len(mappings)
        imported_service = OntologyService(engine=target_engine)
        listed = imported_service.list_mappings(paper_id=ids["paper_id"])
        assert len(listed) == len(mappings)
    finally:
        target_engine.dispose()

    with session_scope(engine) as session:
        paper = session.get(Paper, ids["paper_id"])
        assert paper is not None
        PaperRepository(session).delete(ids["paper_id"])
    assert _count(engine, OntologyMapping) == 0
    assert _count(engine, OntologyTerm) >= 4
