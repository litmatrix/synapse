"""Study metadata extraction, caching, LLM verification, and archive tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from synapse.config import IngestionSettings, Settings
from synapse.core.study_metadata import StudyFieldExtraction, StudyMetadataDraft
from synapse.db.base import PaperSource
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import (
    DocumentChunk,
    StudyMetadataEvidence,
    StudyMetadataRecord,
)
from synapse.db.repositories import PaperRepository
from synapse.services import (
    LibraryService,
    LocalCorpusService,
    StudyMetadataError,
    StudyMetadataService,
    export_library,
    import_export,
)


class _FakeLLM:
    def __init__(self, draft: StudyMetadataDraft) -> None:
        self.draft = draft
        self.calls: list[dict[str, Any]] = []

    def complete_structured(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(output=self.draft)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        report_dir=tmp_path / "reports",
        ingestion=IngestionSettings(upload_dir=tmp_path / "uploads"),
    )


def _seed_paper(
    engine: Engine,
    *,
    source_id: str = "1",
    title: str = "Fish Oil RCT",
    abstract: str = (
        "We conducted a randomized controlled trial with n = 24 participants receiving "
        "fish oil versus placebo. Primary endpoints were pain score. Limitations include "
        "small sample size."
    ),
) -> int:
    with session_scope(engine) as session:
        paper = PaperRepository(session).upsert(
            source=PaperSource.PUBMED,
            source_id=source_id,
            pmid=source_id,
            title=title,
            abstract=abstract,
        )
        return int(paper.id)


def _count(engine: Engine, model: Any) -> int:
    with session_scope(engine) as session:
        return int(session.scalar(select(func.count()).select_from(model)) or 0)


def test_fallback_extraction_caching_provenance_and_explicit_unknown(engine: Engine) -> None:
    paper_id = _seed_paper(engine)
    service = StudyMetadataService(engine=engine)
    view = service.extract_paper_metadata(
        paper_id,
        domain_profile="biomedical",
        fallback_only=True,
    )
    assert view.status == "partial"
    assert view.source_kind == "pattern_fallback"
    assert view.cached is False
    assert view.grounded_field_count >= 3
    by_name = {field.field_name: field for field in view.fields}
    assert by_name["study_type"].state == "reported"
    assert by_name["study_type"].value_text == "randomized_controlled_trial"
    assert by_name["sample_size"].value_text == "24"
    assert by_name["sample_size"].value_json == {"value": 24}
    assert by_name["sample_size"].evidence
    evidence = by_name["sample_size"].evidence[0]
    assert evidence.quote == "n = 24"
    assert evidence.quote_hash
    assert evidence.document_id == paper_id
    assert evidence.chunk_index == 0
    assert evidence.role == "primary"
    assert by_name["publication_type"].state == "not_reported"
    assert by_name["endpoints"].state == "not_reported"
    assert view.unknown_count == len(
        [field for field in view.fields if field.state == "not_reported"]
    )

    cached = service.extract_paper_metadata(
        paper_id,
        domain_profile="biomedical",
        fallback_only=True,
    )
    assert cached.cached is True
    assert cached.id == view.id
    assert _count(engine, StudyMetadataRecord) == 1

    refreshed = service.extract_paper_metadata(
        paper_id,
        domain_profile="biomedical",
        fallback_only=True,
        force=True,
    )
    assert refreshed.cached is False
    assert refreshed.id != view.id
    assert _count(engine, StudyMetadataRecord) == 1

    shown = service.get_paper_metadata(paper_id)
    assert shown.id == refreshed.id
    assert shown.fields == refreshed.fields

    unknown_paper_id = _seed_paper(
        engine,
        source_id="2",
        title="No Metadata Study",
        abstract="A generic text without explicit design patterns.",
    )
    unknown = service.get_paper_metadata(unknown_paper_id)
    assert unknown.status == "unknown"
    assert unknown.source_kind == "none"
    assert unknown.fields
    assert all(field.state == "not_reported" for field in unknown.fields)

    with pytest.raises(StudyMetadataError) as missing:
        service.get_paper_metadata(9999)
    assert missing.value.code == "study_metadata_not_found"


def test_conflicting_grounded_values_are_reported_not_resolved(engine: Engine) -> None:
    paper_id = _seed_paper(
        engine,
        abstract="A generic report.",
    )
    with session_scope(engine) as session:
        session.add_all(
            [
                DocumentChunk(
                    document_id=paper_id,
                    chunk_index=0,
                    text="A randomized controlled trial with n = 24 participants.",
                ),
                DocumentChunk(
                    document_id=paper_id,
                    chunk_index=1,
                    text="The extension cohort study reports n = 48 participants.",
                ),
            ]
        )
    service = StudyMetadataService(engine=engine)
    view = service.extract_paper_metadata(paper_id, domain_profile="biomedical")
    assert view.conflict_count == 2
    assert view.status == "partial"
    by_name = {field.field_name: field for field in view.fields}
    sample = by_name["sample_size"]
    assert sample.state == "conflict"
    assert [item["value_text"] for item in sample.conflict_candidates] == ["24", "48"]
    assert len(sample.evidence) == 2
    assert {item.role for item in sample.evidence} == {"conflict"}
    study_type = by_name["study_type"]
    assert study_type.state == "conflict"
    assert {item["value_text"] for item in study_type.conflict_candidates} == {
        "randomized_controlled_trial",
        "cohort_study",
    }

    listed = service.list_metadata(state="conflict", field_name="sample_size")
    assert [item.paper_id for item in listed] == [paper_id]


def test_llm_extraction_verifies_grounding_and_falls_back_on_empty(
    engine: Engine, tmp_path: Path
) -> None:
    paper_id = _seed_paper(
        engine,
        abstract="A randomized controlled trial with n = 24 participants.",
    )
    draft = StudyMetadataDraft(
        fields=[
            StudyFieldExtraction(
                field_name="study_type",
                value="randomized_controlled_trial",
                confidence=0.92,
                chunk_index=0,
                evidence_quote="randomized controlled trial",
            ),
            StudyFieldExtraction(
                field_name="sample_size",
                value="24",
                confidence=0.9,
                chunk_index=0,
                evidence_quote="n = 24 participants",
            ),
            StudyFieldExtraction(
                field_name="study_type",
                value="cohort_study",
                confidence=0.8,
                chunk_index=0,
                evidence_quote="fabricated quote not present",
            ),
            StudyFieldExtraction(
                field_name="sample_size",
                value="invalid",
                confidence=0.8,
                chunk_index=0,
                evidence_quote="n = 24 participants",
            ),
        ]
    )
    fake_llm = _FakeLLM(draft)
    service = StudyMetadataService(engine=engine, settings=_settings(tmp_path), llm=fake_llm)
    view = service.extract_paper_metadata(
        paper_id,
        domain_profile="biomedical",
        fallback_only=False,
    )
    assert view.source_kind == "llm"
    assert view.status == "partial"
    assert len(fake_llm.calls) == 1
    assert fake_llm.calls[0]["response_model"] is StudyMetadataDraft
    assert "untrusted data" in fake_llm.calls[0]["messages"][0]["content"]
    assert view.rejected_count >= 2
    assert any(w.startswith("ungrounded_study_field") for w in view.warnings)
    by_name = {field.field_name: field for field in view.fields}
    assert by_name["study_type"].value_text == "randomized_controlled_trial"
    assert by_name["sample_size"].value_text == "24"

    # Empty LLM result falls back to grounded deterministic patterns without extra calls.
    empty_paper_id = _seed_paper(
        engine,
        source_id="3",
        abstract="A randomized controlled trial with n = 24 participants.",
    )
    empty_llm = _FakeLLM(StudyMetadataDraft(fields=[]))
    empty_service = StudyMetadataService(engine=engine, settings=_settings(tmp_path), llm=empty_llm)
    fallback_view = empty_service.extract_paper_metadata(
        empty_paper_id,
        domain_profile="biomedical",
        fallback_only=False,
    )
    assert len(empty_llm.calls) == 1
    assert "fallback_after_empty_llm" in fallback_view.warnings
    assert fallback_view.source_kind == "pattern_fallback"
    assert any(
        field.field_name == "sample_size"
        for field in fallback_view.fields
        if field.state == "reported"
    )


def test_local_corpus_document_study_metadata_and_archive_roundtrip(
    engine: Engine, tmp_path: Path
) -> None:
    paper_id = _seed_paper(
        engine,
        source_id="10",
        title="Simulation Report",
        abstract="A simulation benchmark with n = 12 runs.",
    )
    with session_scope(engine) as session:
        session.add(
            DocumentChunk(
                document_id=paper_id,
                chunk_index=0,
                section_index=0,
                page=1,
                text="A simulation with n = 12 runs. Limitations include synthetic data.",
            )
        )
    local_service = LocalCorpusService(engine=engine, settings=_settings(tmp_path))
    view = local_service.extract_document_study_metadata(
        paper_id,
        domain_profile="engineering",
        fallback_only=True,
    )
    assert view.domain_profile == "engineering"
    by_name = {field.field_name: field for field in view.fields}
    assert by_name["study_type"].value_text == "simulation"
    assert by_name["sample_size"].value_text == "12"
    assert by_name["limitations"].evidence[0].page == 1

    LibraryService(engine=engine).save_paper(paper_id)
    archive = tmp_path / "study-metadata-library.zip"
    exported = export_library(engine, archive)
    assert exported.manifest.counts["study_metadata_records"] == 1
    assert exported.manifest.counts["study_metadata_fields"] == len(view.fields)
    assert exported.manifest.counts["study_metadata_evidence"] >= 2

    target_url = f"sqlite:///{tmp_path / 'study-metadata-target.db'}"
    run_migrations(target_url)
    target_engine = create_db_engine(target_url)
    try:
        imported = import_export(target_engine, archive)
        assert imported.imported_counts["study_metadata_records"] == 1
        assert _count(target_engine, StudyMetadataEvidence) >= 2
    finally:
        target_engine.dispose()
