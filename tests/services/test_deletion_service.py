"""Deletion dry-run, confirmation token, cascade, and orphan tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.engine import Engine

from synapse.db.base import CollectionKind, EntityType, PaperSource, RunStatus
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import (
    Entity,
    LLMCall,
    Note,
)
from synapse.db.repositories import LocalRunRepository, PaperRepository, RunRepository
from synapse.services import (
    CollectionCreate,
    DeletionError,
    DeletionService,
    LibraryService,
    NoteCreate,
    TagCreate,
)


def _engine(tmp_path: Path, name: str) -> Engine:
    url = f"sqlite:///{tmp_path / name}"
    run_migrations(url)
    return create_db_engine(url)


def _seed(engine: Engine, tmp_path: Path) -> dict[str, Any]:
    service = LibraryService(engine=engine)
    reports = tmp_path / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    artifact = reports / "audit_bundle.json"
    artifact.write_text("{}", encoding="utf-8")
    with session_scope(engine) as session:
        paper1 = PaperRepository(session).upsert(
            source=PaperSource.PUBMED, source_id="101", pmid="101", title="Paper One"
        )
        paper2 = PaperRepository(session).upsert(
            source=PaperSource.MANUAL, source_id="upload-1", title="Local Doc"
        )
        entity = Entity(
            entity_id="MESH:D1",
            name="Bridge",
            entity_type=EntityType.CHEMICAL,
            source_db="manual",
        )
        session.add(entity)
        session.flush()
        run = RunRepository(session).create_run("fish oil", "raynaud")
        run.status = RunStatus.COMPLETED
        run.entity_a_id = entity.entity_id
        run.audit_bundle_path = str(artifact)
        local_run = LocalRunRepository(session).create_run(
            query="local question",
            domain_profile="engineering",
            document_ids=[paper2.id],
        )
        session.add(
            LLMCall(
                run_id=run.id,
                stage="synthesis",
                model="fake",
                prompt_hash="a" * 64,
                messages=[{"role": "user", "content": "x"}],
                response_text="y",
            )
        )
    collection = service.create_collection(
        CollectionCreate(name="Project", kind=CollectionKind.PROJECT)
    )
    collection2 = service.create_collection(CollectionCreate(name="Other"))
    service.add_paper_to_collection(collection.id, paper1.id)
    service.add_paper_to_collection(collection.id, paper2.id)
    saved = {item.paper_id: item for item in service.list_saved_papers()}
    tag = service.create_tag(TagCreate(name="Tag"))
    service.add_tag_to_saved_paper(saved[paper1.id].id, "Tag")
    service.add_tag_to_collection(collection.id, "Tag")
    service.create_note(NoteCreate(body="collection note", collection_id=collection.id))
    service.create_note(NoteCreate(body="saved note", saved_paper_id=saved[paper1.id].id))
    service.create_note(NoteCreate(body="run note", run_id=run.id))
    service.create_note(NoteCreate(body="local note", local_run_id=local_run.id))
    service.link_run(collection.id, run.id)
    service.link_local_run(collection.id, local_run.id)
    return {
        "service": service,
        "collection_id": collection.id,
        "collection2_id": collection2.id,
        "paper1_id": paper1.id,
        "paper2_id": paper2.id,
        "saved_id": saved[paper1.id].id,
        "tag_id": tag.id,
        "run_id": run.id,
        "local_run_id": local_run.id,
        "artifact": artifact,
    }


def _count(engine: Engine, table: str) -> int:
    from sqlalchemy import select as sa_select

    from synapse.db.base import Base

    model = next(
        mapper.class_ for mapper in Base.registry.mappers if mapper.class_.__tablename__ == table
    )
    with session_scope(engine) as session:
        return int(session.scalar(sa_select(func.count()).select_from(model)) or 0)


def _assert_fk_clean(engine: Engine) -> None:
    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA foreign_key_check")).all() == []


def _table_counts(engine: Engine, tables: set[str]) -> dict[str, int]:
    return {table: _count(engine, table) for table in tables}


def test_collection_delete_requires_token_and_matches_dry_run(tmp_path: Path) -> None:
    engine = _engine(tmp_path, "collection.db")
    try:
        ids = _seed(engine, tmp_path)
        deletion = DeletionService(engine=engine)
        manifest = deletion.prepare_delete("collection", ids["collection_id"])
        assert manifest.affected_total > 0
        assert manifest.confirmation_token.startswith(f"dd1.{manifest.state_fingerprint}.")
        assert any(item.table == "collections" for item in manifest.affected)
        assert any(item.table == "saved_papers" for item in manifest.retained)

        with pytest.raises(DeletionError) as missing:
            deletion.execute_delete("collection", ids["collection_id"], None)
        assert missing.value.code == "confirmation_required"
        assert _count(engine, "collections") == 2

        with pytest.raises(DeletionError) as bad:
            deletion.execute_delete("collection", ids["collection_id"], "dd1." + "0" * 128)
        assert bad.value.code == "invalid_confirmation_token"
        assert _count(engine, "collections") == 2

        # State change invalidates the token and returns a refreshed manifest.
        ids["service"].create_note(NoteCreate(body="new note", collection_id=ids["collection_id"]))
        with pytest.raises(DeletionError) as stale:
            deletion.execute_delete("collection", ids["collection_id"], manifest.confirmation_token)
        assert stale.value.code == "stale_dry_run"
        assert stale.value.manifest is not None
        assert stale.value.manifest.state_fingerprint != manifest.state_fingerprint
        assert _count(engine, "notes") == 5

        fresh = stale.value.manifest
        tables = {item.table for item in fresh.affected}
        before = _table_counts(engine, tables)
        audit = deletion.execute_delete(
            "collection", ids["collection_id"], fresh.confirmation_token
        )
        after = _table_counts(engine, tables)
        for impact in audit.removed:
            assert before[impact.table] - after[impact.table] == impact.count
        assert audit.deleted is True
        assert audit.foreign_key_check_passed is True
        assert audit.orphan_check_passed is True
        assert _count(engine, "collections") == 1
        assert _count(engine, "saved_papers") == 2
        assert _count(engine, "tags") == 1
        assert _count(engine, "runs") == 1
        assert _count(engine, "local_runs") == 1
        _assert_fk_clean(engine)
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    ("target_kind", "id_key"),
    [
        ("saved_paper", "saved_id"),
        ("tag", "tag_id"),
        ("run", "run_id"),
        ("local_run", "local_run_id"),
    ],
)
def test_other_target_dry_run_counts_match_cascade(
    tmp_path: Path, target_kind: str, id_key: str
) -> None:
    engine = _engine(tmp_path, f"{target_kind}.db")
    try:
        ids = _seed(engine, tmp_path)
        deletion = DeletionService(engine=engine)
        manifest = deletion.prepare_delete(target_kind, str(ids[id_key]))
        tables = {item.table for item in manifest.affected}
        before = _table_counts(engine, tables)
        audit = deletion.execute_delete(target_kind, str(ids[id_key]), manifest.confirmation_token)
        after = _table_counts(engine, tables)
        for impact in audit.removed:
            assert before[impact.table] - after[impact.table] == impact.count
        _assert_fk_clean(engine)

        if target_kind == "saved_paper":
            assert _count(engine, "saved_papers") == 1
            assert _count(engine, "collections") == 2
            assert _count(engine, "tags") == 1
        elif target_kind == "tag":
            assert _count(engine, "tags") == 0
            assert _count(engine, "saved_papers") == 2
            assert _count(engine, "collections") == 2
        elif target_kind == "run":
            assert _count(engine, "runs") == 0
            assert _count(engine, "notes") == 3  # collection, saved paper, local note remain
            # LLM calls are retained with run_id cleared; papers/artifacts are retained.
            with session_scope(engine) as session:
                calls = list(session.scalars(select(LLMCall)))
                assert len(calls) == 1
                assert calls[0].run_id is None
            assert ids["artifact"].is_file()
        elif target_kind == "local_run":
            assert _count(engine, "local_runs") == 0
            assert _count(engine, "papers") == 2
            assert ids["artifact"].is_file()
    finally:
        engine.dispose()


def test_note_delete_and_delete_artifacts_option(tmp_path: Path) -> None:
    engine = _engine(tmp_path, "note-run.db")
    try:
        ids = _seed(engine, tmp_path)
        deletion = DeletionService(engine=engine)
        with session_scope(engine) as session:
            note = session.scalar(select(Note).where(Note.collection_id == ids["collection_id"]))
            assert note is not None
            note_id = note.id
        manifest = deletion.prepare_delete("note", note_id)
        assert manifest.affected[0].table == "notes"
        assert manifest.affected_total == 1
        deletion.execute_delete("note", note_id, manifest.confirmation_token)

        run_manifest = deletion.prepare_delete("run", ids["run_id"])
        audit = deletion.execute_delete(
            "run",
            ids["run_id"],
            run_manifest.confirmation_token,
            delete_artifacts=True,
        )
        assert audit.artifacts_removed == [str(ids["artifact"])]
        assert not ids["artifact"].exists()

        with pytest.raises(DeletionError) as missing_target:
            deletion.prepare_delete("collection", "missing")
        assert missing_target.value.code == "delete_target_not_found"
        with pytest.raises(DeletionError) as bad_kind:
            deletion.prepare_delete("workspace", "x")
        assert bad_kind.value.code == "invalid_argument"
    finally:
        engine.dispose()
