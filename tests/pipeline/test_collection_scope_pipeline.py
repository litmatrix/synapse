"""Opt-in collection/project corpus scoping for pipeline runs and fingerprints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from synapse.config import Settings
from synapse.core.audit import verify_pipeline_run_audit
from synapse.core.corpus_scope import (
    CollectionScopeMember,
    build_collection_scope_snapshot,
    compute_membership_hash,
)
from synapse.core.queries import RetrievalConstraints
from synapse.db.base import CollectionKind, PaperSource, RunPaperSide
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.repositories import PaperRepository, RunRepository
from synapse.pipeline.config import RunConfig
from synapse.pipeline.runner import PipelineRunner
from synapse.services import (
    CollectionCreate,
    CollectionUpdate,
    LibraryService,
    resolve_collection_scope,
)


def _scope_member(paper_id: int, pmid: str, content_hash: str) -> CollectionScopeMember:
    return CollectionScopeMember(
        paper_id=paper_id,
        source="pubmed",
        source_id=pmid,
        pmid=pmid,
        content_hash=content_hash,
    )


def test_scoped_config_fingerprint_and_snapshot_roundtrip() -> None:
    base = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        a_synonyms=["fish oils"],
        c_synonyms=["raynaud's disease"],
        retrieval=RetrievalConstraints(before_year=1986),
    )
    assert "collection_scope" not in base._fingerprint_payload()
    assert base.fingerprint() == (
        "88da7fd9276e593d6b9db804f273a8af632f146b2cb9025ced8b2ea5b0ffcbbe"
    )

    scope = build_collection_scope_snapshot(
        entry_point="collection_id",
        collection_id="c1",
        collection_kind="project",
        collection_name="Battery",
        members=[_scope_member(1, "101", "a" * 64), _scope_member(2, "201", "b" * 64)],
        eligible_pmids=["101", "201"],
        local_document_ids=[],
        excluded_paper_ids=[],
    )
    scoped = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        collection_scope=scope,
    )
    assert scoped.fingerprint() != base.fingerprint()
    payload = scoped._fingerprint_payload()
    assert payload["collection_scope"]["collection_id"] == "c1"
    assert payload["collection_scope"]["scope_extension_version"] == "collection-scope-v1"
    snapshot = scoped.to_snapshot()
    reloaded = RunConfig.model_validate(snapshot["config"])
    assert reloaded.fingerprint() == scoped.fingerprint()
    assert reloaded.collection_scope is not None
    assert reloaded.collection_scope.scope_fingerprint == scope.scope_fingerprint

    changed = build_collection_scope_snapshot(
        entry_point="collection_id",
        collection_id="c1",
        collection_kind="project",
        collection_name="Battery renamed",
        members=[_scope_member(1, "101", "a" * 64)],
        eligible_pmids=["101"],
        local_document_ids=[],
        excluded_paper_ids=[],
    )
    renamed = build_collection_scope_snapshot(
        entry_point="collection_id",
        collection_id="c1",
        collection_kind="project",
        collection_name="Battery",
        members=[_scope_member(1, "101", "a" * 64), _scope_member(2, "201", "b" * 64)],
        eligible_pmids=["101", "201"],
        local_document_ids=[],
        excluded_paper_ids=[],
    )
    assert renamed.scope_fingerprint == scope.scope_fingerprint
    assert changed.scope_fingerprint != scope.scope_fingerprint
    assert compute_membership_hash(scope.members) == scope.membership_hash
    changed_config = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        collection_scope=changed,
    )
    assert changed_config.fingerprint() != scoped.fingerprint()
    assert changed.scope_fingerprint != scope.scope_fingerprint


def test_resolve_collection_scope_pipeline_and_local_modes(engine: Any, tmp_path: Path) -> None:
    library = LibraryService(engine=engine)
    project = library.create_collection(
        CollectionCreate(name="Battery Project", kind=CollectionKind.PROJECT)
    )
    plain = library.create_collection(
        CollectionCreate(name="Plain Collection", kind=CollectionKind.COLLECTION)
    )
    with session_scope(engine) as session:
        papers = PaperRepository(session)
        p1 = papers.upsert(
            source=PaperSource.PUBMED,
            source_id="101",
            pmid="101",
            title="Paper 101",
        )
        p2 = papers.upsert(
            source=PaperSource.MANUAL,
            source_id="upload-1",
            title="Local Doc",
        )
        p3 = papers.upsert(
            source=PaperSource.PUBMED,
            source_id="201",
            pmid="201",
            title="Paper 201",
        )
        p1_id, p2_id, p3_id = p1.id, p2.id, p3.id
    library.add_paper_to_collection(project.id, p1_id)
    library.add_paper_to_collection(project.id, p2_id)
    library.add_paper_to_collection(project.id, p3_id)
    library.add_paper_to_collection(plain.id, p1_id)

    pipeline_scope = resolve_collection_scope(engine, project_id=project.id, purpose="pipeline")
    assert pipeline_scope.collection_id == project.id
    assert pipeline_scope.collection_kind == "project"
    assert pipeline_scope.entry_point == "project_id"
    assert pipeline_scope.eligible_pmids == ["101", "201"]
    assert pipeline_scope.excluded_paper_ids == [p2_id]
    assert "collection_scope_missing_pmid_papers_excluded:1" in pipeline_scope.warnings

    # No uploaded documents yet for local mode.
    with pytest.raises(ValueError, match="no completed uploaded documents"):
        resolve_collection_scope(engine, collection_id=project.id, purpose="local")

    # Mark local doc as a completed uploaded ingestion job.
    from synapse.db.repositories import IngestionRepository

    with session_scope(engine) as session:
        ingestion = IngestionRepository(session)
        job = ingestion.create_job(
            filename="local.md",
            media_type="text/markdown",
            content_sha256="d" * 64,
            byte_size=10,
            file_path=str(tmp_path / "local.md"),
        )
        ingestion.mark_completed(
            job.id,
            document_id=p2_id,
            parsed_metadata={},
            warnings=[],
            pages_processed=1,
            total_pages=1,
            ocr_used=False,
        )
    local_scope = resolve_collection_scope(engine, collection_id=project.id, purpose="local")
    assert local_scope.local_document_ids == [p2_id]
    assert local_scope.eligible_pmids == ["101", "201"]
    assert local_scope.excluded_paper_ids == [p1_id, p3_id]
    assert "collection_scope_non_local_papers_ignored:2" in local_scope.warnings

    # Name/tag changes do not affect fingerprint; membership/content changes do.
    original_fp = local_scope.scope_fingerprint
    library.update_collection(project.id, CollectionUpdate(name="Renamed"))
    renamed_scope = resolve_collection_scope(engine, collection_id=project.id, purpose="local")
    assert renamed_scope.scope_fingerprint == original_fp
    # Remove p2 local doc via membership deletion? Add another local doc changes fingerprint.
    with session_scope(engine) as session:
        papers = PaperRepository(session)
        p4 = papers.upsert(
            source=PaperSource.MANUAL,
            source_id="upload-2",
            title="Local Doc 2",
        )
        p4_id = p4.id
    library.add_paper_to_collection(project.id, p4_id)
    changed_scope = resolve_collection_scope(engine, collection_id=project.id, purpose="local")
    assert changed_scope.scope_fingerprint != original_fp

    with pytest.raises(ValueError, match="project_id does not reference a project"):
        resolve_collection_scope(engine, project_id=plain.id, purpose="pipeline")
    with pytest.raises(ValueError, match="exactly one"):
        resolve_collection_scope(
            engine, collection_id=project.id, project_id=project.id, purpose="pipeline"
        )
    library.archive_collection(project.id)
    with pytest.raises(ValueError, match="archived"):
        resolve_collection_scope(engine, collection_id=project.id, purpose="pipeline")


def test_scoped_pipeline_filters_corpus_links_and_records_provenance(
    tmp_path: Path, pipeline_fakes: Any
) -> None:
    db_url = f"sqlite:///{tmp_path / 'scoped.db'}"
    run_migrations(db_url)
    settings = Settings(
        _env_file=None,
        db={"url": db_url},
        report_dir=tmp_path / "reports",
        raw_cache_dir=tmp_path / "raw",
    )
    engine = create_db_engine(db_url)
    try:
        library = LibraryService(engine=engine)
        collection = library.create_collection(
            CollectionCreate(name="Scoped Project", kind=CollectionKind.PROJECT)
        )
        with session_scope(engine) as session:
            papers = PaperRepository(session)
            p101 = papers.upsert(
                source=PaperSource.PUBMED,
                source_id="101",
                pmid="101",
                title="Paper 101",
            )
            p201 = papers.upsert(
                source=PaperSource.PUBMED,
                source_id="201",
                pmid="201",
                title="Paper 201",
            )
            p101_id, p201_id = p101.id, p201.id
        library.add_paper_to_collection(collection.id, p101_id)
        library.add_paper_to_collection(collection.id, p201_id)
        scope = resolve_collection_scope(engine, project_id=collection.id, purpose="pipeline")
        config = RunConfig(
            entity_a_text="fish oil",
            entity_c_text="raynaud",
            retrieval=RetrievalConstraints(before_year=1986),
            collection_scope=scope,
            output_dir=tmp_path / "reports",
        )
        fakes = pipeline_fakes()
        runner = PipelineRunner(engine=engine, settings=settings, clients_factory=fakes.factory)
        result = runner.run(config)
        assert result.status == "completed"
        assert result.collection_scope is not None
        assert result.collection_scope.collection_id == collection.id
        with session_scope(engine) as session:
            run = RunRepository(session).get(result.run_id)
            assert run is not None
            assert run.config_hash == config.fingerprint()
            run_papers = RunRepository(session).get_papers(result.run_id)
            included = {
                row.paper_id for row in run_papers if row.side in {RunPaperSide.A, RunPaperSide.C}
            }
            assert included == {p101_id, p201_id}
            manifest_scope = run.manifest["collection_scope"]
            assert manifest_scope["collection_id"] == collection.id
            assert manifest_scope["matched_pmids_a"] == ["101"]
            assert manifest_scope["matched_pmids_c"] == ["201"]
            assert manifest_scope["membership_hash"] == scope.membership_hash
            from synapse.db.repositories import HypothesisRepository

            hypothesis = HypothesisRepository(session).list_for_run(result.run_id)[-1]
            assert hypothesis.dossier is not None
            assert (
                hypothesis.dossier["query"]["corpus"]["collection_scope"]["collection_id"]
                == collection.id
            )
        audit_report = verify_pipeline_run_audit(engine, result.run_id)
        assert audit_report.verified is True
        detail = library.get_collection(collection.id)
        assert [run.run_id for run in detail.runs] == [result.run_id]

        # Adding a member changes scope fingerprint; old cached config hash no longer matches.
        with session_scope(engine) as session:
            p202 = PaperRepository(session).upsert(
                source=PaperSource.PUBMED,
                source_id="202",
                pmid="202",
                title="Paper 202",
            )
            p202_id = p202.id
        library.add_paper_to_collection(collection.id, p202_id)
        changed_scope = resolve_collection_scope(
            engine, project_id=collection.id, purpose="pipeline"
        )
        changed_config = config.model_copy(update={"collection_scope": changed_scope})
        assert changed_config.fingerprint() != config.fingerprint()
        second = runner.run(changed_config)
        assert second.run_id != result.run_id
        detail = library.get_collection(collection.id)
        assert {run.run_id for run in detail.runs} == {result.run_id, second.run_id}
    finally:
        engine.dispose()
