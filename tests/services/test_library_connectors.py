"""Library connector parser, dedupe, idempotency, PDF folder, and roundtrip tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf
import pytest
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from synapse.config import IngestionSettings, Settings
from synapse.db.base import PaperSource
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import (
    LibraryImportEntry,
    LibraryImportJob,
    Paper,
    PaperBibliographicMetadata,
    SavedPaper,
)
from synapse.db.repositories import PaperRepository
from synapse.services import (
    DeletionService,
    LibraryConnectorError,
    LibraryConnectorService,
    LibraryService,
    NoteCreate,
    export_library,
    import_export,
)
from synapse.services.library_connectors import create_library_connector_service

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "library"


def _pdf_bytes(text: str, *, title: str = "Document") -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    document.set_metadata({"title": title})
    data = document.tobytes()
    document.close()
    return bytes(data)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        report_dir=tmp_path / "reports",
        ingestion=IngestionSettings(upload_dir=tmp_path / "uploads"),
    )


def _count(engine: Engine, model: Any) -> int:
    with session_scope(engine) as session:
        return int(session.scalar(select(func.count()).select_from(model)) or 0)


def test_bibtex_import_dedupe_idempotency_dry_run_and_provenance(engine: Engine) -> None:
    service = LibraryConnectorService(engine=engine)
    dry_run = service.import_file(
        FIXTURE_DIR / "sample.bib",
        format="bibtex",
        collection_name="Imported",
        dry_run=True,
    )
    assert dry_run.dry_run is True
    assert dry_run.job.created_count == 2
    assert dry_run.job.skipped_count == 1
    assert _count(engine, Paper) == 0
    assert _count(engine, LibraryImportJob) == 0
    assert _count(engine, LibraryImportEntry) == 0
    library = LibraryService(engine=engine)
    assert library.list_collections() == []

    first = service.import_file(
        FIXTURE_DIR / "sample.bib",
        format="bibtex",
        collection_name="Imported",
        on_conflict="skip",
    )
    assert first.job.status == "completed_with_warnings"
    assert first.job.created_count == 2
    assert first.job.skipped_count == 1
    assert first.job.warning_count >= 1
    statuses = {entry.source_key: entry.status for entry in first.entries}
    assert statuses == {
        "smith2024coolant": "created",
        "muller2021heat": "created",
        "malformed2020": "skipped",
    }
    malformed = next(entry for entry in first.entries if entry.source_key == "malformed2020")
    assert "missing_title" in malformed.warnings
    assert malformed.paper_id is None

    collections = library.list_collections()
    assert len(collections) == 1
    detail = library.get_collection(collections[0].id)
    assert detail.collection.name == "Imported"
    assert detail.collection.paper_count == 2
    saved = library.list_saved_papers()
    assert len(saved) == 2
    first_saved = next(item for item in saved if item.title.startswith("Coolant Flow"))
    assert {tag.name for tag in first_saved.tags} == {"thermal", "safety"}
    assert first_saved.doi == "10.1000/cool.2024"
    assert first_saved.pmid == "12345678"
    assert first_saved.pub_year == 2024
    with session_scope(engine) as session:
        metadata = session.get(PaperBibliographicMetadata, first_saved.paper_id)
        assert metadata is not None
        assert metadata.source_format == "bibtex"
        assert metadata.source_key == "smith2024coolant"
        assert metadata.fields["volume"] == "12"
        assert metadata.fields["issue"] == "3"
        assert metadata.fields["pages"] == "101-118"
        assert metadata.raw_entry_sha256

    repeated = service.import_file(
        FIXTURE_DIR / "sample.bib",
        format="bibtex",
        collection_name="Imported",
    )
    assert repeated.job.created_count == 0
    assert repeated.job.deduplicated_count == 2
    assert repeated.job.skipped_count == 1
    assert _count(engine, Paper) == 2
    assert _count(engine, SavedPaper) == 2
    assert library.get_collection(collections[0].id).collection.paper_count == 2
    refreshed_saved = next(
        item for item in library.list_saved_papers() if item.title.startswith("Coolant Flow")
    )
    assert {tag.name for tag in refreshed_saved.tags} == {"thermal", "safety"}

    jobs = service.list_import_jobs()
    assert len(jobs) == 2
    shown = service.get_import_job(first.job.id)
    assert shown.job.id == first.job.id
    assert len(shown.entries) == 3


def test_duplicate_doi_conflict_reporting_and_identifier_dedupe(engine: Engine) -> None:
    service = LibraryConnectorService(engine=engine)
    duplicate = service.import_file(
        FIXTURE_DIR / "duplicate.bib",
        format="bibtex",
        collection_name="Duplicates",
    )
    assert duplicate.job.created_count == 1
    assert duplicate.job.deduplicated_count == 1
    assert _count(engine, Paper) == 1

    conflicting = engine.url.database
    assert conflicting is not None
    tmp_bib = Path(conflicting).parent / "conflict.bib"
    tmp_bib.write_text(
        """@article{conflict,
  title = {Completely Different Work},
  author = {Other, Person},
  year = {2020},
  doi = {10.1000/dup}
}
""",
        encoding="utf-8",
    )
    conflict = service.import_file(
        tmp_bib,
        format="bibtex",
        collection_name="Duplicates",
        on_conflict="skip",
    )
    assert conflict.job.conflict_count == 1
    assert conflict.entries[0].status == "conflict"
    assert "title_mismatch" in (conflict.entries[0].reason or "")
    assert _count(engine, Paper) == 1

    with session_scope(engine) as session:
        papers = PaperRepository(session)
        papers.upsert(
            source=PaperSource.PUBMED,
            source_id="101",
            pmid="222",
            title="PMID Match",
            abstract="Abstract two.",
        )
        papers.upsert(
            source=PaperSource.MANUAL,
            source_id="doi-paper",
            doi="10.1000/doi-match",
            title="DOI Match",
            abstract="Abstract one.",
        )
        papers.upsert(
            source=PaperSource.MANUAL,
            source_id="hash-paper",
            title="Hash Match",
            abstract="Abstract three.",
        )
    id_bib = Path(conflicting).parent / "identifiers.bib"
    id_bib.write_text(
        """@article{one,
  title = {DOI Match},
  abstract = {Abstract one.},
  doi = {10.1000/DOI-MATCH}
}

@article{two,
  title = {PMID Match},
  abstract = {Abstract two.},
  pmid = {222}
}

@article{three,
  title = {Hash Match},
  abstract = {Abstract three.}
}
""",
        encoding="utf-8",
    )
    matched = service.import_file(id_bib, format="bibtex", collection_name="Matched")
    assert matched.job.created_count == 0
    assert matched.job.deduplicated_count == 3
    by_key = {entry.source_key: entry for entry in matched.entries}
    assert by_key["one"].matched_by == "doi"
    assert by_key["two"].matched_by == "pmid"
    assert by_key["three"].matched_by == "content_hash"
    assert _count(engine, Paper) == 4


def test_ris_and_zotero_import_and_export_roundtrip_preserves_library(
    engine: Engine, tmp_path: Path
) -> None:
    service = LibraryConnectorService(engine=engine)
    library = LibraryService(engine=engine)
    ris_result = service.import_file(
        FIXTURE_DIR / "sample.ris",
        format="auto",
        collection_name="RIS Project",
    )
    assert ris_result.job.created_count == 2
    ris_collection = next(item for item in library.list_collections() if item.name == "RIS Project")
    ris_detail = library.get_collection(ris_collection.id)
    paper_saved = next(
        item for item in ris_detail.papers if item.title == "Pump Pressure Regulation"
    )
    library.add_tag_to_saved_paper(paper_saved.saved_paper_id, "roundtrip-paper")
    library.add_tag_to_collection(ris_collection.id, "roundtrip-collection")
    library.create_note(
        NoteCreate(title="Collection note", body="RIS note", collection_id=ris_collection.id)
    )
    library.create_note(
        NoteCreate(
            title="Paper note", body="Paper RIS note", saved_paper_id=paper_saved.saved_paper_id
        )
    )

    zotero_result = service.import_file(
        FIXTURE_DIR / "sample.zotero.json",
        format="zotero",
    )
    assert zotero_result.job.created_count == 1
    assert zotero_result.job.deduplicated_count == 0
    zotero_collection = next(
        item for item in library.list_collections() if item.name == "Zotero Cooling"
    )
    zotero_detail = library.get_collection(zotero_collection.id)
    assert zotero_detail.collection.paper_count == 1
    assert [tag.name for tag in zotero_detail.tags] == ["zotero-tag"]
    assert [note.body for note in zotero_detail.notes] == ["Check cited evidence."]

    for export_format in ("bibtex", "ris", "zotero"):
        output = tmp_path / f"library.{export_format if export_format != 'bibtex' else 'bib'}"
        if export_format == "ris":
            output = tmp_path / "library.ris"
        elif export_format == "zotero":
            output = tmp_path / "library.zotero.json"
        exported = service.export_collection(
            ris_collection.id,
            format=export_format,
            output_path=output,
            include_sidecar=True,
            include_notes=True,
        )
        assert exported.entry_count == 2
        assert output.is_file()
        if export_format in {"bibtex", "ris"}:
            assert exported.sidecar_path is not None
            assert exported.sidecar_sha256
        else:
            assert exported.sidecar_path is None

        fresh_url = f"sqlite:///{tmp_path / f'fresh-{export_format}.db'}"
        run_migrations(fresh_url)
        fresh_engine = create_db_engine(fresh_url)
        try:
            fresh_service = LibraryConnectorService(engine=fresh_engine)
            imported = fresh_service.import_file(output)
            assert imported.job.created_count == 2
            fresh_library = LibraryService(engine=fresh_engine)
            fresh_collection = fresh_library.list_collections()[0]
            assert fresh_collection.name == "RIS Project"
            fresh_detail = fresh_library.get_collection(fresh_collection.id)
            assert fresh_detail.collection.paper_count == 2
            assert {tag.name for tag in fresh_detail.tags} == {"roundtrip-collection"}
            assert {note.title for note in fresh_detail.notes} == {"Collection note"}
            fresh_paper = next(
                item for item in fresh_detail.papers if item.title == "Pump Pressure Regulation"
            )
            assert {tag.name for tag in fresh_paper.tags} >= {
                "pump",
                "coolant",
                "roundtrip-paper",
            }
            assert fresh_paper.doi == "10.1000/ris.2023"
            fresh_saved = next(
                item
                for item in fresh_library.list_saved_papers()
                if item.title == "Pump Pressure Regulation"
            )
            assert fresh_saved.note_count == 1
            repeated = fresh_service.import_file(output)
            assert repeated.job.created_count == 0
            assert repeated.job.deduplicated_count == 2
            assert len(fresh_library.list_saved_papers()) == 2
        finally:
            fresh_engine.dispose()


def test_pdf_folder_import_recursive_dedupe_and_identifier_merge(
    engine: Engine, tmp_path: Path
) -> None:
    settings = _settings(tmp_path)
    service = LibraryConnectorService(engine=engine, settings=settings)
    folder = tmp_path / "documents"
    (folder / "nested").mkdir(parents=True)
    (folder / "a.pdf").write_bytes(
        _pdf_bytes(
            "Coolant flow prevents thermal runaway. doi:10.1000/pdf.one",
            title="Coolant PDF",
        )
    )
    (folder / "nested" / "b.pdf").write_bytes(
        _pdf_bytes(
            "Pump pressure stabilizes coolant. doi:10.1000/pdf.two",
            title="Pump PDF",
        )
    )
    (folder / ".hidden.pdf").write_bytes(_pdf_bytes("Hidden"))
    (folder / "notes.xyz").write_text("unsupported placeholder", encoding="utf-8")

    dry = service.import_pdf_folder(
        folder,
        collection_name="PDF Docs",
        recursive=True,
        dry_run=True,
    )
    assert dry.dry_run is True
    assert dry.job.created_count == 2
    assert _count(engine, LibraryImportJob) == 0
    assert _count(engine, Paper) == 0

    imported = service.import_pdf_folder(
        folder,
        collection_name="PDF Docs",
        recursive=True,
    )
    assert imported.job.source_format == "pdf_folder"
    assert imported.job.created_count == 2
    assert imported.job.failed_count == 0
    assert [entry.source_key for entry in imported.entries] == ["a.pdf", "nested/b.pdf"]
    assert any(w.startswith("unsupported_file:") for w in imported.job.warnings)
    library = LibraryService(engine=engine)
    collection = library.list_collections()[0]
    assert library.get_collection(collection.id).collection.paper_count == 2

    repeated = service.import_pdf_folder(
        folder,
        collection_id=collection.id,
        recursive=True,
    )
    assert repeated.job.created_count == 0
    assert repeated.job.deduplicated_count == 2
    assert _count(engine, Paper) == 2
    assert library.get_collection(collection.id).collection.paper_count == 2

    # Export bibliographic metadata, then import a new PDF matching by DOI into fresh DB.
    exported_path = tmp_path / "pdf-export.bib"
    service.export_collection(
        collection.id,
        format="bibtex",
        output_path=exported_path,
        include_sidecar=False,
    )
    fresh_url = f"sqlite:///{tmp_path / 'fresh-pdf-dedupe.db'}"
    run_migrations(fresh_url)
    fresh_engine = create_db_engine(fresh_url)
    try:
        fresh_service = LibraryConnectorService(engine=fresh_engine, settings=settings)
        fresh_service.import_file(
            exported_path,
            format="bibtex",
            collection_name="Fresh PDF Target",
        )
        fresh_library = LibraryService(engine=fresh_engine)
        fresh_collection = fresh_library.list_collections()[0]
        assert len(fresh_library.list_saved_papers()) == 2
        match_folder = tmp_path / "matching"
        match_folder.mkdir()
        (match_folder / "match.pdf").write_bytes(
            _pdf_bytes(
                "Expanded text. Coolant flow prevents thermal runaway. doi:10.1000/pdf.one",
                title="Coolant PDF",
            )
        )
        deduped = fresh_service.import_pdf_folder(
            match_folder,
            collection_id=fresh_collection.id,
        )
        assert deduped.job.deduplicated_count == 1
        entry = deduped.entries[0]
        assert entry.status == "deduplicated"
        assert entry.matched_by == "doi"
        assert entry.reason == "merged_document_into_existing_paper"
        assert len(fresh_library.list_saved_papers()) == 2
        assert fresh_library.get_collection(fresh_collection.id).collection.paper_count == 2
    finally:
        fresh_engine.dispose()

    with pytest.raises(LibraryConnectorError) as missing_folder:
        service.import_pdf_folder(tmp_path / "does-not-exist")
    assert missing_folder.value.code == "pdf_folder_invalid"
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(LibraryConnectorError) as empty_folder:
        service.import_pdf_folder(empty)
    assert empty_folder.value.code == "pdf_folder_invalid"


def test_connector_export_import_archive_and_collection_delete_audit(
    engine: Engine, tmp_path: Path
) -> None:
    service = LibraryConnectorService(engine=engine)
    result = service.import_file(
        FIXTURE_DIR / "sample.bib",
        format="bibtex",
        collection_name="Archive Project",
    )
    collection = LibraryService(engine=engine).list_collections()[0]
    archive = tmp_path / "library-connectors.zip"
    exported = export_library(engine, archive)
    assert exported.manifest.counts["library_import_jobs"] == 1
    assert exported.manifest.counts["library_import_entries"] == 3
    assert exported.manifest.counts["paper_bibliographic_metadata"] == 2

    fresh_url = f"sqlite:///{tmp_path / 'archive-target.db'}"
    run_migrations(fresh_url)
    fresh_engine = create_db_engine(fresh_url)
    try:
        imported = import_export(fresh_engine, archive)
        assert imported.imported_counts["library_import_jobs"] == 1
        assert imported.imported_counts["paper_bibliographic_metadata"] == 2
        assert _count(fresh_engine, LibraryImportEntry) == 3
    finally:
        fresh_engine.dispose()

    manifest = DeletionService(engine=engine).prepare_delete("collection", collection.id)
    retained = {item.table: item.count for item in manifest.retained}
    assert retained["library_import_jobs"] == 1
    deletion = DeletionService(engine=engine)
    audit = deletion.execute_delete("collection", collection.id, manifest.confirmation_token)
    assert audit.deleted is True
    with session_scope(engine) as session:
        job = session.get(LibraryImportJob, result.job.id)
        assert job is not None
        assert job.collection_id is None
        assert session.scalar(select(func.count()).select_from(LibraryImportJob)) == 1


def test_connector_service_factory_sets_up_service(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.db.url = f"sqlite:///{tmp_path / 'factory.db'}"
    service = create_library_connector_service(settings)
    try:
        jobs = service.list_import_jobs()
        assert jobs == []
    finally:
        service.close()
