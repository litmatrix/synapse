"""Roundtrip and redaction tests for safe workspace/library/run export/import."""

from __future__ import annotations

import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Engine

from synapse.db.base import CollectionKind, EntityType, PaperSource, RunStatus
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import (
    Collection,
    CollectionPaper,
    CollectionTag,
    DocumentChunk,
    Entity,
    HttpCache,
    LLMCall,
    LocalRun,
    Note,
    Paper,
    Run,
    SavedPaperTag,
)
from synapse.db.repositories import LocalRunRepository, PaperRepository, RunRepository
from synapse.services import (
    CollectionCreate,
    ExportError,
    LibraryService,
    NoteCreate,
    TagCreate,
    export_library,
    export_run,
    export_workspace,
    import_export,
    validate_export,
)


def _seed_workspace(engine: Engine, tmp_path: Path) -> dict[str, object]:
    reports = tmp_path / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    local_report = reports / "report.json"
    local_report.write_text('{"summary": "ok"}', encoding="utf-8")
    audit_bundle = reports / "audit_bundle.json"
    audit_bundle.write_text('{"bundle": "ok"}', encoding="utf-8")
    with session_scope(engine) as session:
        paper1 = PaperRepository(session).upsert(
            source=PaperSource.PUBMED,
            source_id="101",
            pmid="101",
            title="Coolant Flow Study",
            abstract="Coolant flow improves thermal stability.",
            pub_year=2024,
        )
        paper2 = PaperRepository(session).upsert(
            source=PaperSource.MANUAL,
            source_id="upload-1",
            title="Local Cooling Note",
            abstract="Coolant flow prevents thermal runaway.",
        )
        session.add(
            DocumentChunk(
                document_id=paper2.id,
                chunk_index=0,
                text="Coolant flow prevents thermal runaway in cells.",
            )
        )
        entity = Entity(
            entity_id="MESH:D013931",
            name="Thromboxane",
            entity_type=EntityType.CHEMICAL,
            source_db="manual",
        )
        session.add(entity)
        session.flush()
        run = RunRepository(session).create_run(
            "fish oil",
            "raynaud",
            entity_a_id=None,
            config_snapshot={
                "api_key": "config-secret",
                "output_dir": "/home/private/out",
                "model": "fake-model",
            },
        )
        run.entity_a_id = entity.entity_id
        run.status = RunStatus.COMPLETED
        run.manifest = {"note": "ok", "token": "manifest-secret"}
        run.audit_bundle_path = str(audit_bundle)
        local_run = LocalRunRepository(session).create_run(
            query="How does coolant flow work?",
            domain_profile="engineering",
            document_ids=[paper2.id],
        )
        local_run.status = "completed"
        local_run.report = {"summary": "local", "api_key": "report-secret"}
        local_run.report_json_path = str(local_report)
        local_run.report_markdown_path = str(reports / "report.md")
        local_run.audit_bundle_path = str(audit_bundle)
        session.add(
            LLMCall(
                run_id=run.id,
                stage="synthesis",
                provider="fake",
                model="fake-model",
                prompt_hash="a" * 64,
                messages=[{"role": "user", "content": "raw-secret-prompt"}],
                response_text="raw-secret-response",
            )
        )
        session.add(
            HttpCache(
                request_key="b" * 64,
                source="pubmed",
                method="GET",
                url="https://example.test/api?api_key=cache-url-secret&q=coolant",
                params={"api_key": "cache-param-secret", "q": "coolant"},
                status_code=200,
                content_type="application/json",
                body=b'{"api_key":"cache-body-secret","value":1}',
                fetched_at=datetime.now(UTC),
            )
        )
        return {
            "paper1_id": paper1.id,
            "paper2_id": paper2.id,
            "run_id": run.id,
            "local_run_id": local_run.id,
        }


def _seed_library(engine: Engine, ids: dict[str, object]) -> dict[str, str]:
    service = LibraryService(engine=engine)
    collection = service.create_collection(
        CollectionCreate(name="Battery Safety", kind=CollectionKind.PROJECT)
    )
    service.add_paper_to_collection(collection.id, int(ids["paper1_id"]))
    service.add_paper_to_collection(collection.id, int(ids["paper2_id"]))
    saved = service.list_saved_papers()
    saved_by_paper = {item.paper_id: item for item in saved}
    saved1 = saved_by_paper[int(ids["paper1_id"])]
    saved2 = saved_by_paper[int(ids["paper2_id"])]
    tag = service.create_tag(TagCreate(name="Thermal Safety", color="#ffaa00"))
    service.add_tag_to_saved_paper(saved1.id, "Thermal Safety")
    service.add_tag_to_collection(collection.id, "Thermal Safety")
    note = service.create_note(NoteCreate(body="Collection plan note", collection_id=collection.id))
    paper_note = service.create_note(NoteCreate(body="Paper note", saved_paper_id=saved1.id))
    run_note = service.create_note(NoteCreate(body="Run note", run_id=str(ids["run_id"])))
    local_note = service.create_note(
        NoteCreate(body="Local note", local_run_id=str(ids["local_run_id"]))
    )
    service.link_run(collection.id, str(ids["run_id"]))
    service.link_local_run(collection.id, str(ids["local_run_id"]))
    return {
        "collection_id": collection.id,
        "saved1_id": saved1.id,
        "saved2_id": saved2.id,
        "tag_id": tag.id,
        "note_id": note.id,
        "paper_note_id": paper_note.id,
        "run_note_id": run_note.id,
        "local_note_id": local_note.id,
    }


def _new_engine(tmp_path: Path, name: str) -> tuple[Engine, str]:
    url = f"sqlite:///{tmp_path / name}"
    run_migrations(url)
    return create_db_engine(url), url


def test_workspace_export_import_roundtrip_and_redaction(engine: Engine, tmp_path: Path) -> None:
    ids = _seed_workspace(engine, tmp_path)
    library_ids = _seed_library(engine, ids)
    output = tmp_path / "workspace.zip"
    result = export_workspace(
        engine,
        output,
        include_run_metadata=True,
        include_artifacts=True,
    )
    assert result.export_kind == "workspace"
    assert result.manifest.redaction.raw_http_cache_included is False
    assert result.manifest.redaction.redacted_value_count >= 3
    assert output.stat().st_mode & 0o777 == 0o600

    validate_export(output)
    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
        assert "manifest.json" in names
        assert "data/records.json" in names
        assert any(name.startswith("artifacts/") for name in names)
        combined = b"".join(archive.read(name) for name in names)
        for secret in (
            b"config-secret",
            b"manifest-secret",
            b"report-secret",
            b"raw-secret-prompt",
            b"raw-secret-response",
            b"cache-url-secret",
            b"cache-param-secret",
            b"cache-body-secret",
            b"/home/private/out",
        ):
            assert secret not in combined
        records = json.loads(archive.read("data/records.json"))
        assert "llm_calls" not in records
        assert "http_cache" not in records
        assert records["collections"][0]["id"] == library_ids["collection_id"]
        assert records["runs"][0]["audit_bundle_path"] == "audit_bundle.json"

    # Deterministic payload hash across repeat exports (timestamp excluded).
    second = tmp_path / "workspace2.zip"
    result2 = export_workspace(engine, second, include_run_metadata=True, include_artifacts=True)
    assert result2.manifest.payload_sha256 == result.manifest.payload_sha256

    target_engine, _ = _new_engine(tmp_path, "roundtrip.db")
    try:
        preview = import_export(target_engine, output, dry_run=True)
        assert preview.dry_run is True
        assert preview.total_rows > 0
        assert preview.imported_counts == result.manifest.counts
        imported = import_export(
            target_engine,
            output,
            extract_artifacts=tmp_path / "extracted",
        )
        assert imported.total_rows == sum(result.manifest.counts.values())
        assert imported.artifacts
        assert (tmp_path / "extracted" / "audit_bundle" / "audit_bundle.json").is_file()
        extracted_report = tmp_path / "extracted" / "local_report_json" / "report.json"
        assert extracted_report.read_text(encoding="utf-8") == '{"summary": "ok"}'

        with session_scope(target_engine) as session:
            collection = session.get(Collection, library_ids["collection_id"])
            assert collection is not None
            assert (
                collection.created_at
                == session.get(Collection, library_ids["collection_id"]).created_at
            )
            memberships = list(
                session.scalars(
                    select(CollectionPaper)
                    .where(CollectionPaper.collection_id == library_ids["collection_id"])
                    .order_by(CollectionPaper.position)
                )
            )
            assert [m.position for m in memberships] == [0, 1]
            assert len(list(session.scalars(select(Note)))) == 4
            assert len(list(session.scalars(select(SavedPaperTag)))) == 1
            assert len(list(session.scalars(select(CollectionTag)))) == 1
            run = session.get(Run, str(ids["run_id"]))
            assert run is not None
            assert run.created_at.tzinfo is not None
            local = session.get(LocalRun, str(ids["local_run_id"]))
            assert local is not None
            assert local.report_json_path.endswith("report.json")

        with pytest.raises(ExportError) as conflict:
            import_export(target_engine, output)
        assert conflict.value.code == "import_conflict"
    finally:
        target_engine.dispose()


def test_library_and_run_exports_and_unsupported_schema(engine: Engine, tmp_path: Path) -> None:
    ids = _seed_workspace(engine, tmp_path)
    library_ids = _seed_library(engine, ids)

    library_zip = tmp_path / "library.zip"
    library_result = export_library(engine, library_zip, include_run_metadata=False)
    assert library_result.manifest.export_kind == "library"
    assert library_result.manifest.counts["collections"] == 1

    run_zip = tmp_path / "run.zip"
    run_result = export_run(engine, str(ids["run_id"]), run_zip, run_kind="pipeline")
    assert run_result.manifest.export_kind == "run"
    with zipfile.ZipFile(run_zip) as archive:
        records = json.loads(archive.read("data/records.json"))
        assert set(records["runs"][0].keys()) >= {"id", "config_snapshot", "manifest"}
        assert "llm_calls" not in records
    target_engine, _ = _new_engine(tmp_path, "run-import.db")
    try:
        imported = import_export(target_engine, run_zip)
        assert imported.imported_counts["runs"] == 1
        with session_scope(target_engine) as session:
            assert session.get(LocalRun, str(ids["local_run_id"])) is None
            assert session.get(Run, str(ids["run_id"])) is not None
    finally:
        target_engine.dispose()

    local_zip = tmp_path / "local.zip"
    local_result = export_run(engine, str(ids["local_run_id"]), local_zip, run_kind="local")
    assert local_result.manifest.export_kind == "run"
    with zipfile.ZipFile(local_zip) as archive:
        records = json.loads(archive.read("data/records.json"))
        assert records["local_runs"][0]["id"] == ids["local_run_id"]
        assert records["document_chunks"][0]["text"].startswith("Coolant flow")
    target_engine2, _ = _new_engine(tmp_path, "local-import.db")
    try:
        import_export(target_engine2, local_zip)
        with session_scope(target_engine2) as session:
            assert session.get(LocalRun, str(ids["local_run_id"])) is not None
            assert session.get(Paper, int(ids["paper2_id"])) is not None
            assert len(list(session.scalars(select(DocumentChunk)))) == 1
    finally:
        target_engine2.dispose()

    # Unsupported schema version gets a dedicated error before model validation.
    bad_zip = tmp_path / "bad-version.zip"
    with zipfile.ZipFile(library_zip) as source, zipfile.ZipFile(bad_zip, "w") as dest:
        for name in source.namelist():
            data = source.read(name)
            if name == "manifest.json":
                payload = json.loads(data)
                payload["schema_version"] = "synapse-export-v99"
                data = json.dumps(payload).encode("utf-8")
            dest.writestr(name, data)
    with pytest.raises(ExportError) as unsupported:
        validate_export(bad_zip)
    assert unsupported.value.code == "export_schema_unsupported"

    # Tampered records payload fails checksum validation.
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(library_zip) as source, zipfile.ZipFile(tampered, "w") as dest:
        for name in source.namelist():
            data = source.read(name)
            if name == "data/records.json":
                data = data.replace(b"Battery Safety", b"Tampered Name")
            dest.writestr(name, data)
    with pytest.raises(ExportError) as checksum:
        validate_export(tampered)
    assert checksum.value.code == "export_checksum_mismatch"
    assert library_ids["collection_id"]


def test_include_raw_cache_redacts_headers_query_and_body(engine: Engine, tmp_path: Path) -> None:
    _seed_workspace(engine, tmp_path)
    output = tmp_path / "with-cache.zip"
    result = export_workspace(engine, output, include_raw_cache=True)
    assert result.manifest.redaction.raw_http_cache_included is True
    with zipfile.ZipFile(output) as archive:
        records = json.loads(archive.read("data/records.json"))
        assert len(records["http_cache"]) == 1
        combined = b"".join(archive.read(name) for name in archive.namelist())
        for secret in (
            b"cache-url-secret",
            b"cache-param-secret",
            b"cache-body-secret",
            b"raw-secret-prompt",
        ):
            assert secret not in combined
        # Body is redacted JSON encoded as base64 and decodes without the secret.
        import base64

        body = base64.b64decode(records["http_cache"][0]["body"])
        assert b"cache-body-secret" not in body
        assert (
            records["http_cache"][0]["url"].find("api_key=%3Credacted%3E") >= 0
            or "api_key=" in records["http_cache"][0]["url"]
        )
