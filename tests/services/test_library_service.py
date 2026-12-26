"""Tests for the library collections, saved papers, tags, notes, and run links service."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import delete, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from synapse.db.base import CollectionKind, PaperSource
from synapse.db.engine import session_scope
from synapse.db.models import CollectionPaper, CollectionTag, Note, SavedPaperTag
from synapse.db.repositories import (
    LocalRunRepository,
    PaperRepository,
    RunRepository,
)
from synapse.services import (
    CollectionCreate,
    CollectionUpdate,
    LibraryService,
    NoteCreate,
    NoteUpdate,
    TagCreate,
    create_library_service,
)


def _seed_sources(engine: Engine) -> dict[str, Any]:
    with session_scope(engine) as session:
        papers = PaperRepository(session)
        paper1 = papers.upsert(
            source=PaperSource.PUBMED,
            source_id="101",
            pmid="101",
            title="Coolant Flow Study",
            abstract="Coolant flow improves thermal stability.",
            pub_year=2024,
        )
        paper2 = papers.upsert(
            source=PaperSource.MANUAL,
            source_id="upload-1",
            title="Local Cooling Note",
            abstract="Coolant flow prevents thermal runaway.",
        )
        run = RunRepository(session).create_run("fish oil", "raynaud")
        local_run = LocalRunRepository(session).create_run(
            query="How does coolant flow work?",
            domain_profile="engineering",
            document_ids=[paper2.id],
        )
        return {
            "paper1_id": paper1.id,
            "paper2_id": paper2.id,
            "run_id": run.id,
            "local_run_id": local_run.id,
        }


def test_collections_create_update_archive_and_hard_delete(engine: Engine) -> None:
    service = LibraryService(engine=engine)
    created = service.create_collection(
        CollectionCreate(
            name="  Battery Safety  ",
            kind=CollectionKind.PROJECT,
            description="  Thermal projects  ",
        )
    )
    assert created.name == "Battery Safety"
    assert created.description == "Thermal projects"
    assert created.kind is CollectionKind.PROJECT
    assert created.archived is False
    assert created.paper_count == 0

    reading_list = service.create_collection(
        CollectionCreate(name="Read next", kind=CollectionKind.READING_LIST)
    )
    assert [item.id for item in service.list_collections()] == [
        reading_list.id,
        created.id,
    ]
    assert [item.id for item in service.list_collections(kind=CollectionKind.PROJECT)] == [
        created.id
    ]

    updated = service.update_collection(
        created.id,
        CollectionUpdate(name="Battery Safety v2", description="Updated"),
    )
    assert updated.name == "Battery Safety v2"
    assert updated.description == "Updated"

    archived = service.archive_collection(created.id)
    assert archived.archived is True
    assert archived.archived_at is not None
    assert created.id not in {item.id for item in service.list_collections()}
    assert created.id in {item.id for item in service.list_collections(include_archived=True)}
    assert service.archive_collection(created.id).archived_at == archived.archived_at

    restored = service.unarchive_collection(created.id)
    assert restored.archived is False

    service.delete_collection(created.id)
    assert service.get_collection(created.id).collection.archived is True
    service.delete_collection(created.id, hard=True)
    with pytest.raises(LookupError):
        service.get_collection(created.id)

    with pytest.raises(ValidationError):
        CollectionCreate(name="   ")
    with pytest.raises(ValidationError):
        CollectionUpdate(name="   ")
    with pytest.raises(ValidationError):
        service.update_collection(created.id, CollectionUpdate())
    with pytest.raises(LookupError):
        service.get_collection("missing")


def test_saved_papers_collection_membership_positions_and_unsave(engine: Engine) -> None:
    ids = _seed_sources(engine)
    service = LibraryService(engine=engine)
    collection = service.create_collection(CollectionCreate(name="Reading list"))
    other = service.create_collection(CollectionCreate(name="Other"))

    saved = service.save_paper(ids["paper1_id"])
    assert saved.paper_id == ids["paper1_id"]
    assert saved.title == "Coolant Flow Study"
    assert saved.source == "pubmed"
    assert service.save_paper(ids["paper1_id"]).id == saved.id
    saved_local = service.save_paper(ids["paper2_id"])
    assert saved_local.source == "manual"
    assert {item.id for item in service.list_saved_papers()} == {saved.id, saved_local.id}

    membership = service.add_paper_to_collection(collection.id, ids["paper1_id"])
    assert membership.position == 0
    assert membership.saved_paper_id == saved.id
    assert service.add_paper_to_collection(collection.id, ids["paper1_id"]).position == 0
    added_local = service.add_paper_to_collection(collection.id, ids["paper2_id"])
    assert added_local.position == 1

    detail = service.get_collection(collection.id)
    assert [paper.paper_id for paper in detail.papers] == [
        ids["paper1_id"],
        ids["paper2_id"],
    ]
    assert detail.collection.paper_count == 2

    reordered = service.reorder_collection_papers(
        collection.id,
        [ids["paper2_id"], ids["paper1_id"]],
    )
    assert [paper.paper_id for paper in reordered] == [
        ids["paper2_id"],
        ids["paper1_id"],
    ]
    with pytest.raises(ValueError):
        service.reorder_collection_papers(collection.id, [ids["paper1_id"]])
    with pytest.raises(LookupError):
        service.reorder_collection_papers(collection.id, [999])

    service.add_paper_to_collection(other.id, ids["paper1_id"])
    service.remove_paper_from_collection(other.id, ids["paper1_id"])
    assert service.get_collection(other.id).papers == []
    assert service.get_collection(other.id).collection.paper_count == 0
    assert any(item.id == saved.id for item in service.list_saved_papers())

    service.remove_paper_from_collection(other.id, 999)
    service.unsave_paper(saved.id)
    assert saved.id not in {item.id for item in service.list_saved_papers()}
    remaining = service.get_collection(collection.id)
    assert [paper.paper_id for paper in remaining.papers] == [ids["paper2_id"]]
    with pytest.raises(LookupError):
        service.unsave_paper(saved.id)
    with pytest.raises(LookupError):
        service.save_paper(999)

    with session_scope(engine) as session:
        assert session.scalar(select(SavedPaperTag).limit(1)) is None


def test_tags_reuse_normalize_attach_detach_and_cascade(engine: Engine) -> None:
    ids = _seed_sources(engine)
    service = LibraryService(engine=engine)
    collection = service.create_collection(CollectionCreate(name="Tagged"))
    saved = service.save_paper(ids["paper1_id"])

    first = service.create_tag(TagCreate(name="  Thermal  Safety ", color="#ffaa00"))
    reused = service.create_tag(TagCreate(name="thermal safety", color="#000000"))
    assert first.id == reused.id
    assert first.normalized_name == "thermal safety"
    assert first.color == "#ffaa00"
    assert [tag.id for tag in service.list_tags()] == [first.id]

    attached = service.add_tag_to_saved_paper(saved.id, "Thermal Safety")
    assert attached.id == first.id
    assert service.add_tag_to_saved_paper(saved.id, "thermal safety").id == first.id
    assert [tag.id for tag in service.get_collection(collection.id).tags] == []

    collection_tag = service.add_tag_to_collection(collection.id, "Battery")
    assert collection_tag.normalized_name == "battery"
    assert [tag.name for tag in service.get_collection(collection.id).tags] == ["Battery"]
    assert service.get_collection(collection.id).collection.tag_count == 1

    service.remove_tag_from_collection(collection.id, "battery")
    assert service.get_collection(collection.id).tags == []
    service.remove_tag_from_saved_paper(saved.id, first.id)
    saved_summary = next(item for item in service.list_saved_papers() if item.id == saved.id)
    assert saved_summary.tags == []

    service.add_tag_to_collection(collection.id, "Repeat")
    service.delete_tag(first.id)
    assert [tag.normalized_name for tag in service.list_tags()] == ["battery", "repeat"]
    with pytest.raises(LookupError):
        service.remove_tag_from_saved_paper(saved.id, "missing")
    with pytest.raises(ValueError):
        service.add_tag_to_collection(collection.id, "   ")
    with pytest.raises(ValidationError):
        TagCreate(name="   ")


def test_notes_target_validation_crud_and_archived_collection(engine: Engine) -> None:
    ids = _seed_sources(engine)
    service = LibraryService(engine=engine)
    collection = service.create_collection(CollectionCreate(name="Notes"))
    saved = service.save_paper(ids["paper1_id"])

    collection_note = service.create_note(
        NoteCreate(
            title="Collection note",
            body=" Track this project ",
            collection_id=collection.id,
        )
    )
    assert collection_note.body == "Track this project"
    assert collection_note.target_kind == "collection"
    assert collection_note.target_id == collection.id
    saved_note = service.create_note(NoteCreate(body="Paper note", saved_paper_id=saved.id))
    run_note = service.create_note(NoteCreate(body="Pipeline run note", run_id=ids["run_id"]))
    local_note = service.create_note(
        NoteCreate(body="Local run note", local_run_id=ids["local_run_id"])
    )
    assert saved_note.target_kind == "saved_paper"
    assert run_note.target_kind == "run"
    assert local_note.target_kind == "local_run"

    detail = service.get_collection(collection.id)
    assert detail.collection.note_count == 1
    assert [note.id for note in detail.notes] == [collection_note.id]
    assert [note.id for note in service.list_notes(saved_paper_id=saved.id)] == [saved_note.id]
    assert service.list_saved_papers()[0].note_count == 1

    updated = service.update_note(
        collection_note.id,
        NoteUpdate(title="Updated note", body="Updated body"),
    )
    assert updated.title == "Updated note"
    assert updated.body == "Updated body"
    cleared_title = service.update_note(collection_note.id, NoteUpdate(title=""))
    assert cleared_title.title is None

    service.archive_collection(collection.id)
    with pytest.raises(ValueError, match="archived"):
        service.create_note(NoteCreate(body="Blocked", collection_id=collection.id))
    service.unarchive_collection(collection.id)
    service.delete_note(collection_note.id)
    assert service.list_notes(collection_id=collection.id) == []
    with pytest.raises(LookupError):
        service.delete_note("missing")
    with pytest.raises(ValidationError):
        NoteCreate(body="Two targets", collection_id=collection.id, saved_paper_id=saved.id)
    with pytest.raises(ValidationError):
        NoteCreate(body="No target")
    with pytest.raises(ValueError):
        service.list_notes()
    with pytest.raises(LookupError):
        service.create_note(NoteCreate(body="Missing", run_id="missing"))
    with pytest.raises(ValidationError):
        NoteUpdate(body="   ")


def test_run_links_pipeline_and_local_and_collection_detail(engine: Engine) -> None:
    ids = _seed_sources(engine)
    service = LibraryService(engine=engine)
    collection = service.create_collection(CollectionCreate(name="Project"))

    pipeline_link = service.link_run(collection.id, ids["run_id"])
    assert pipeline_link.run_kind == "pipeline"
    assert pipeline_link.run_id == ids["run_id"]
    assert pipeline_link.label == "fish oil → raynaud"
    assert pipeline_link.status == "pending"
    assert service.link_run(collection.id, ids["run_id"]).run_id == ids["run_id"]

    local_link = service.link_local_run(collection.id, ids["local_run_id"])
    assert local_link.run_kind == "local"
    assert local_link.label == "How does coolant flow work?"
    assert (
        service.link_local_run(collection.id, ids["local_run_id"]).run_id == (ids["local_run_id"])
    )

    detail = service.get_collection(collection.id)
    assert detail.collection.pipeline_run_count == 1
    assert detail.collection.local_run_count == 1
    assert [(run.run_kind, run.run_id) for run in detail.runs] == [
        ("pipeline", ids["run_id"]),
        ("local", ids["local_run_id"]),
    ]
    assert len(service.list_collection_runs(collection.id)) == 2

    service.unlink_run(collection.id, ids["run_id"])
    service.unlink_local_run(collection.id, ids["local_run_id"])
    assert service.get_collection(collection.id).runs == []
    with pytest.raises(LookupError):
        service.link_run(collection.id, "missing")
    with pytest.raises(LookupError):
        service.link_local_run(collection.id, "missing")

    service.archive_collection(collection.id)
    with pytest.raises(ValueError, match="archived"):
        service.link_run(collection.id, ids["run_id"])
    with pytest.raises(ValueError, match="archived"):
        service.add_tag_to_collection(collection.id, "blocked")
    with pytest.raises(ValueError, match="archived"):
        service.add_paper_to_collection(collection.id, ids["paper1_id"])


def test_library_cascades_and_database_constraints(engine: Engine) -> None:
    ids = _seed_sources(engine)
    service = LibraryService(engine=engine)
    collection = service.create_collection(CollectionCreate(name="Cascade"))
    saved = service.save_paper(ids["paper1_id"])
    service.add_paper_to_collection(collection.id, ids["paper1_id"])
    service.add_tag_to_collection(collection.id, "cascade")
    service.add_tag_to_saved_paper(saved.id, "paper")
    service.create_note(NoteCreate(body="Collection note", collection_id=collection.id))
    service.link_run(collection.id, ids["run_id"])

    service.delete_collection(collection.id, hard=True)
    with session_scope(engine) as session:
        assert (
            session.scalars(
                select(CollectionPaper).where(CollectionPaper.collection_id == collection.id)
            ).all()
            == []
        )
        assert (
            session.scalars(
                select(CollectionTag).where(CollectionTag.collection_id == collection.id)
            ).all()
            == []
        )
        assert session.scalars(select(Note).where(Note.collection_id == collection.id)).all() == []
    tags = service.list_tags()
    assert [tag.normalized_name for tag in tags] == ["cascade", "paper"]

    with session_scope(engine) as session, pytest.raises(IntegrityError):
        session.execute(
            Note.__table__.insert().values(
                id="bad-note",
                body="No target",
                created_at=datetime.now(UTC),
                updated_at=datetime.now(UTC),
            )
        )
        session.flush()
        session.rollback()

    with session_scope(engine) as session:
        session.execute(delete(Note).where(Note.saved_paper_id == saved.id))
        session.flush()
    service.unsave_paper(saved.id)
    with session_scope(engine) as session:
        assert (
            session.scalar(select(SavedPaperTag).where(SavedPaperTag.saved_paper_id == saved.id))
            is None
        )


def test_create_library_service_runs_migrations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SYNAPSE_DB__URL", f"sqlite:///{tmp_path / 'library.db'}")
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    from synapse.config import get_settings

    get_settings.cache_clear()
    service = create_library_service(get_settings())
    try:
        collection = service.create_collection(CollectionCreate(name="Service"))
        assert service.get_collection(collection.id).collection.name == "Service"
    finally:
        service.close()
