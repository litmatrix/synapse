"""Application service for collections, saved papers, tags, notes, and run links."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from synapse.config import Settings, ensure_runtime_dirs, get_settings
from synapse.db.base import CollectionKind, utcnow
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import (
    Collection,
    CollectionLocalRun,
    CollectionRun,
    LedgerClaim,
    LocalRun,
    Note,
    Paper,
    Run,
    SavedPaper,
    Tag,
)
from synapse.db.repositories import (
    CollectionRepository,
    NoteRepository,
    SavedPaperRepository,
    TagRepository,
    normalize_tag_name,
)
from synapse.pipeline.logging import configure_logging

NoteTargetKind = Literal["collection", "saved_paper", "run", "local_run", "ledger_claim"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CollectionCreate(_StrictModel):
    name: str = Field(min_length=1, max_length=200)
    kind: CollectionKind = CollectionKind.COLLECTION
    description: str = Field(default="", max_length=4000)

    @field_validator("name", "description")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("name")
    @classmethod
    def _nonempty_name(cls, value: str) -> str:
        if not value:
            raise ValueError("collection name must not be empty")
        return value


class CollectionUpdate(_StrictModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    kind: CollectionKind | None = None
    description: str | None = Field(default=None, max_length=4000)

    @field_validator("name", "description")
    @classmethod
    def _strip_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip()

    @field_validator("name")
    @classmethod
    def _nonempty_name(cls, value: str | None) -> str | None:
        if value is not None and not value:
            raise ValueError("collection name must not be empty")
        return value

    @model_validator(mode="after")
    def _require_change(self) -> CollectionUpdate:
        if self.name is None and self.kind is None and self.description is None:
            raise ValueError("collection update requires at least one field")
        return self


class TagCreate(_StrictModel):
    name: str = Field(min_length=1, max_length=100)
    color: str | None = Field(default=None, max_length=16)

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        cleaned = " ".join(value.split()).strip()
        if not cleaned:
            raise ValueError("tag name must not be empty")
        return cleaned

    @field_validator("color")
    @classmethod
    def _clean_color(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class NoteCreate(_StrictModel):
    body: str = Field(min_length=1, max_length=50000)
    title: str | None = Field(default=None, max_length=200)
    collection_id: str | None = None
    saved_paper_id: str | None = None
    run_id: str | None = None
    local_run_id: str | None = None
    ledger_claim_id: str | None = None

    @field_validator("body")
    @classmethod
    def _clean_body(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("note body must not be empty")
        return cleaned

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _validate_single_target(self) -> NoteCreate:
        targets = [
            self.collection_id,
            self.saved_paper_id,
            self.run_id,
            self.local_run_id,
            self.ledger_claim_id,
        ]
        if sum(1 for target in targets if target is not None) != 1:
            raise ValueError("note must target exactly one collection, saved paper, run, or claim")
        return self


class NoteUpdate(_StrictModel):
    title: str | None = Field(default=None, max_length=200)
    body: str | None = Field(default=None, min_length=1, max_length=50000)

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("body")
    @classmethod
    def _clean_body(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("note body must not be empty")
        return cleaned


class TagSummary(_StrictModel):
    id: str
    name: str
    normalized_name: str
    color: str | None = None
    created_at: str


class CollectionSummary(_StrictModel):
    id: str
    name: str
    kind: CollectionKind
    description: str
    archived: bool
    archived_at: str | None = None
    created_at: str
    updated_at: str
    paper_count: int = 0
    tag_count: int = 0
    note_count: int = 0
    pipeline_run_count: int = 0
    local_run_count: int = 0


class SavedPaperSummary(_StrictModel):
    id: str
    paper_id: int
    title: str
    source: str
    pmid: str | None = None
    doi: str | None = None
    pub_year: int | None = None
    authors: list[str] = Field(default_factory=list)
    saved_at: str
    tags: list[TagSummary] = Field(default_factory=list)
    note_count: int = 0


class CollectionPaperSummary(_StrictModel):
    saved_paper_id: str
    paper_id: int
    title: str
    source: str
    pmid: str | None = None
    doi: str | None = None
    pub_year: int | None = None
    position: int
    added_at: str
    saved_at: str
    tags: list[TagSummary] = Field(default_factory=list)
    note_count: int = 0


class CollectionRunSummary(_StrictModel):
    run_kind: Literal["pipeline", "local"]
    run_id: str
    label: str
    status: str
    linked_at: str


class NoteSummary(_StrictModel):
    id: str
    title: str | None = None
    body: str
    target_kind: NoteTargetKind
    target_id: str
    created_at: str
    updated_at: str


class CollectionDetail(_StrictModel):
    collection: CollectionSummary
    papers: list[CollectionPaperSummary] = Field(default_factory=list)
    tags: list[TagSummary] = Field(default_factory=list)
    notes: list[NoteSummary] = Field(default_factory=list)
    runs: list[CollectionRunSummary] = Field(default_factory=list)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _tag_summary(tag: Tag) -> TagSummary:
    return TagSummary(
        id=tag.id,
        name=tag.name,
        normalized_name=tag.normalized_name,
        color=tag.color,
        created_at=tag.created_at.isoformat(),
    )


def _note_target(note: Note) -> tuple[NoteTargetKind, str]:
    if note.collection_id is not None:
        return "collection", note.collection_id
    if note.saved_paper_id is not None:
        return "saved_paper", note.saved_paper_id
    if note.run_id is not None:
        return "run", note.run_id
    if note.local_run_id is not None:
        return "local_run", note.local_run_id
    if note.ledger_claim_id is not None:
        return "ledger_claim", note.ledger_claim_id
    raise ValueError(f"note {note.id} has no target")


def _note_summary(note: Note) -> NoteSummary:
    target_kind, target_id = _note_target(note)
    return NoteSummary(
        id=note.id,
        title=note.title,
        body=note.body,
        target_kind=target_kind,
        target_id=target_id,
        created_at=note.created_at.isoformat(),
        updated_at=note.updated_at.isoformat(),
    )


def _collection_summary(
    collection: Collection,
    counts: dict[str, int],
) -> CollectionSummary:
    return CollectionSummary(
        id=collection.id,
        name=collection.name,
        kind=collection.kind,
        description=collection.description,
        archived=collection.archived_at is not None,
        archived_at=_iso(collection.archived_at),
        created_at=collection.created_at.isoformat(),
        updated_at=collection.updated_at.isoformat(),
        paper_count=counts.get("paper_count", 0),
        tag_count=counts.get("tag_count", 0),
        note_count=counts.get("note_count", 0),
        pipeline_run_count=counts.get("pipeline_run_count", 0),
        local_run_count=counts.get("local_run_count", 0),
    )


class LibraryService:
    """Manage collections, saved papers, tags, notes, and run-to-collection links."""

    def __init__(self, *, engine: Engine) -> None:
        self._engine = engine

    @property
    def engine(self) -> Engine:
        """Expose the bound engine for related safety services."""
        return self._engine

    def close(self) -> None:
        """Dispose the service's database engine."""
        self._engine.dispose()

    def _require_active_collection(
        self,
        repo: CollectionRepository,
        collection_id: str,
    ) -> Collection:
        collection = repo.require(collection_id)
        if collection.archived_at is not None:
            raise ValueError(f"collection is archived: {collection_id}")
        return collection

    @staticmethod
    def _require_paper(session: Session, paper_id: int) -> Paper:
        paper = session.get(Paper, paper_id)
        if paper is None:
            raise LookupError(f"paper not found: {paper_id}")
        return paper

    @staticmethod
    def _ensure_tag(
        repo: TagRepository,
        name: str,
        color: str | None = None,
    ) -> Tag:
        cleaned = " ".join(name.split()).strip()
        if not cleaned:
            raise ValueError("tag name must not be empty")
        if len(cleaned) > 100:
            raise ValueError("tag name must not exceed 100 characters")
        if color is not None:
            color = color.strip() or None
            if color is not None and len(color) > 16:
                raise ValueError("tag color must not exceed 16 characters")
        normalized = normalize_tag_name(cleaned)
        if not normalized:
            raise ValueError("tag name must not be empty")
        return repo.get_or_create(cleaned, normalized_name=normalized, color=color)

    @staticmethod
    def _resolve_tag(repo: TagRepository, tag: str) -> Tag:
        by_id = repo.get(tag)
        if by_id is not None:
            return by_id
        normalized = normalize_tag_name(tag)
        by_name = repo.get_by_normalized(normalized) if normalized else None
        if by_name is None:
            raise LookupError(f"tag not found: {tag}")
        return by_name

    def _summary(
        self,
        session: Session,
        collection: Collection,
    ) -> CollectionSummary:
        counts = CollectionRepository(session).counts(collection.id)
        return _collection_summary(collection, counts)

    def _saved_paper_summaries(
        self,
        session: Session,
        pairs: Sequence[tuple[SavedPaper, Paper]],
    ) -> list[SavedPaperSummary]:
        tag_repo = TagRepository(session)
        note_repo = NoteRepository(session)
        note_counts = note_repo.note_counts_by_saved_paper([saved.id for saved, _ in pairs])
        return [
            SavedPaperSummary(
                id=saved.id,
                paper_id=paper.id,
                title=paper.title,
                source=paper.source.value,
                pmid=paper.pmid,
                doi=paper.doi,
                pub_year=paper.pub_year,
                authors=list(paper.authors or []),
                saved_at=saved.saved_at.isoformat(),
                tags=[_tag_summary(tag) for tag in tag_repo.list_saved_paper_tags(saved.id)],
                note_count=note_counts.get(saved.id, 0),
            )
            for saved, paper in pairs
        ]

    def _collection_paper_summaries(
        self,
        session: Session,
        collection_id: str,
    ) -> list[CollectionPaperSummary]:
        rows = CollectionRepository(session).list_paper_rows(collection_id)
        tag_repo = TagRepository(session)
        note_repo = NoteRepository(session)
        note_counts = note_repo.note_counts_by_saved_paper(
            [membership.saved_paper_id for membership, _, _ in rows]
        )
        return [
            CollectionPaperSummary(
                saved_paper_id=membership.saved_paper_id,
                paper_id=paper.id,
                title=paper.title,
                source=paper.source.value,
                pmid=paper.pmid,
                doi=paper.doi,
                pub_year=paper.pub_year,
                position=membership.position,
                added_at=membership.added_at.isoformat(),
                saved_at=saved.saved_at.isoformat(),
                tags=[_tag_summary(tag) for tag in tag_repo.list_saved_paper_tags(saved.id)],
                note_count=note_counts.get(saved.id, 0),
            )
            for membership, saved, paper in rows
        ]

    def _run_summaries(
        self,
        session: Session,
        collection_id: str,
    ) -> list[CollectionRunSummary]:
        repo = CollectionRepository(session)
        summaries: list[CollectionRunSummary] = []
        for link in repo.list_run_links(collection_id):
            run = session.get(Run, link.run_id)
            if run is None:
                continue
            summaries.append(
                CollectionRunSummary(
                    run_kind="pipeline",
                    run_id=run.id,
                    label=f"{run.entity_a_text} → {run.entity_c_text}",
                    status=run.status.value,
                    linked_at=link.linked_at.isoformat(),
                )
            )
        for local_link in repo.list_local_run_links(collection_id):
            local_run = session.get(LocalRun, local_link.local_run_id)
            if local_run is None:
                continue
            summaries.append(
                CollectionRunSummary(
                    run_kind="local",
                    run_id=local_run.id,
                    label=local_run.query,
                    status=local_run.status,
                    linked_at=local_link.linked_at.isoformat(),
                )
            )
        return summaries

    def create_collection(self, payload: CollectionCreate) -> CollectionSummary:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            collection = repo.create(
                kind=payload.kind,
                name=payload.name,
                description=payload.description,
            )
            return self._summary(session, collection)

    def list_collections(
        self,
        *,
        include_archived: bool = False,
        kind: CollectionKind | None = None,
        limit: int = 100,
    ) -> list[CollectionSummary]:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            return [
                self._summary(session, collection)
                for collection in repo.list_collections(
                    include_archived=include_archived,
                    kind=kind,
                    limit=limit,
                )
            ]

    def get_collection(self, collection_id: str) -> CollectionDetail:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            collection = repo.require(collection_id)
            tag_repo = TagRepository(session)
            note_repo = NoteRepository(session)
            return CollectionDetail(
                collection=self._summary(session, collection),
                papers=self._collection_paper_summaries(session, collection_id),
                tags=[_tag_summary(tag) for tag in tag_repo.list_collection_tags(collection_id)],
                notes=[
                    _note_summary(note)
                    for note in note_repo.list_for_target("collection", collection_id)
                ],
                runs=self._run_summaries(session, collection_id),
            )

    def update_collection(
        self,
        collection_id: str,
        payload: CollectionUpdate,
    ) -> CollectionSummary:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            collection = repo.update(
                collection_id,
                name=payload.name,
                kind=payload.kind,
                description=payload.description,
            )
            return self._summary(session, collection)

    def archive_collection(self, collection_id: str) -> CollectionSummary:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            collection = repo.archive(collection_id)
            return self._summary(session, collection)

    def unarchive_collection(self, collection_id: str) -> CollectionSummary:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            collection = repo.unarchive(collection_id)
            return self._summary(session, collection)

    def delete_collection(self, collection_id: str, *, hard: bool = False) -> None:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            if hard:
                repo.delete(collection_id)
            else:
                repo.archive(collection_id)

    def save_paper(self, paper_id: int) -> SavedPaperSummary:
        with session_scope(self._engine) as session:
            self._require_paper(session, paper_id)
            saved = SavedPaperRepository(session).save_paper(paper_id)
            paper = self._require_paper(session, paper_id)
            return self._saved_paper_summaries(session, [(saved, paper)])[0]

    def unsave_paper(self, saved_paper_id: str) -> None:
        with session_scope(self._engine) as session:
            repo = SavedPaperRepository(session)
            repo.require(saved_paper_id)
            repo.unsave(saved_paper_id)

    def list_saved_papers(self, *, limit: int = 100) -> list[SavedPaperSummary]:
        with session_scope(self._engine) as session:
            pairs = SavedPaperRepository(session).list_with_papers(limit=limit)
            return self._saved_paper_summaries(session, pairs)

    def add_paper_to_collection(
        self,
        collection_id: str,
        paper_id: int,
        *,
        position: int | None = None,
    ) -> CollectionPaperSummary:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            self._require_active_collection(repo, collection_id)
            self._require_paper(session, paper_id)
            saved_repo = SavedPaperRepository(session)
            saved = saved_repo.save_paper(paper_id)
            repo.add_paper(collection_id, saved.id, position=position)
            matching = [
                summary
                for summary in self._collection_paper_summaries(session, collection_id)
                if summary.saved_paper_id == saved.id
            ]
            if not matching:
                raise LookupError(f"collection membership not found for paper: {paper_id}")
            return matching[0]

    def remove_paper_from_collection(self, collection_id: str, paper_id: int) -> None:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            self._require_active_collection(repo, collection_id)
            saved = SavedPaperRepository(session).get_by_paper_id(paper_id)
            if saved is None:
                return
            repo.remove_paper(collection_id, saved.id)

    def reorder_collection_papers(
        self,
        collection_id: str,
        paper_ids: Sequence[int],
    ) -> list[CollectionPaperSummary]:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            self._require_active_collection(repo, collection_id)
            saved_repo = SavedPaperRepository(session)
            saved_ids: list[str] = []
            for paper_id in paper_ids:
                saved = saved_repo.get_by_paper_id(paper_id)
                if saved is None:
                    raise LookupError(f"saved paper not found for paper: {paper_id}")
                saved_ids.append(saved.id)
            repo.reorder_papers(collection_id, saved_ids)
            return self._collection_paper_summaries(session, collection_id)

    def create_tag(self, payload: TagCreate) -> TagSummary:
        with session_scope(self._engine) as session:
            tag = self._ensure_tag(TagRepository(session), payload.name, payload.color)
            return _tag_summary(tag)

    def list_tags(self) -> list[TagSummary]:
        with session_scope(self._engine) as session:
            return [_tag_summary(tag) for tag in TagRepository(session).list_all()]

    def delete_tag(self, tag_id: str) -> None:
        with session_scope(self._engine) as session:
            repo = TagRepository(session)
            repo.require(tag_id)
            repo.delete(tag_id)

    def add_tag_to_saved_paper(
        self,
        saved_paper_id: str,
        tag_name: str,
        *,
        color: str | None = None,
    ) -> TagSummary:
        with session_scope(self._engine) as session:
            SavedPaperRepository(session).require(saved_paper_id)
            tag_repo = TagRepository(session)
            tag = self._ensure_tag(tag_repo, tag_name, color)
            tag_repo.add_saved_paper_tag(saved_paper_id, tag.id)
            return _tag_summary(tag)

    def remove_tag_from_saved_paper(self, saved_paper_id: str, tag: str) -> None:
        with session_scope(self._engine) as session:
            SavedPaperRepository(session).require(saved_paper_id)
            tag_repo = TagRepository(session)
            resolved = self._resolve_tag(tag_repo, tag)
            tag_repo.remove_saved_paper_tag(saved_paper_id, resolved.id)

    def add_tag_to_collection(
        self,
        collection_id: str,
        tag_name: str,
        *,
        color: str | None = None,
    ) -> TagSummary:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            self._require_active_collection(repo, collection_id)
            tag_repo = TagRepository(session)
            tag = self._ensure_tag(tag_repo, tag_name, color)
            tag_repo.add_collection_tag(collection_id, tag.id)
            repo.touch(collection_id)
            return _tag_summary(tag)

    def remove_tag_from_collection(self, collection_id: str, tag: str) -> None:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            self._require_active_collection(repo, collection_id)
            tag_repo = TagRepository(session)
            resolved = self._resolve_tag(tag_repo, tag)
            tag_repo.remove_collection_tag(collection_id, resolved.id)
            repo.touch(collection_id)

    def create_note(self, payload: NoteCreate) -> NoteSummary:
        with session_scope(self._engine) as session:
            collection_repo = CollectionRepository(session)
            if payload.collection_id is not None:
                self._require_active_collection(collection_repo, payload.collection_id)
            elif payload.saved_paper_id is not None:
                SavedPaperRepository(session).require(payload.saved_paper_id)
            elif payload.run_id is not None and session.get(Run, payload.run_id) is None:
                raise LookupError(f"run not found: {payload.run_id}")
            elif (
                payload.local_run_id is not None
                and session.get(LocalRun, payload.local_run_id) is None
            ):
                raise LookupError(f"local run not found: {payload.local_run_id}")
            elif payload.ledger_claim_id is not None:
                claim = session.get(LedgerClaim, payload.ledger_claim_id)
                if claim is None:
                    raise LookupError(f"claim not found: {payload.ledger_claim_id}")
                self._require_active_collection(collection_repo, claim.collection_id)
            note = NoteRepository(session).create(
                body=payload.body,
                title=payload.title,
                collection_id=payload.collection_id,
                saved_paper_id=payload.saved_paper_id,
                run_id=payload.run_id,
                local_run_id=payload.local_run_id,
                ledger_claim_id=payload.ledger_claim_id,
            )
            if payload.collection_id is not None:
                collection_repo.touch(payload.collection_id)
            if payload.ledger_claim_id is not None:
                claim = session.get(LedgerClaim, payload.ledger_claim_id)
                if claim is not None:
                    claim.updated_at = utcnow()
            return _note_summary(note)

    def update_note(self, note_id: str, payload: NoteUpdate) -> NoteSummary:
        with session_scope(self._engine) as session:
            note_repo = NoteRepository(session)
            note_repo.require(note_id)
            updated = note_repo.update(
                note_id,
                title=payload.title,
                body=payload.body,
                title_provided="title" in payload.model_fields_set,
            )
            if updated.collection_id is not None:
                CollectionRepository(session).touch(updated.collection_id)
            if updated.ledger_claim_id is not None:
                claim = session.get(LedgerClaim, updated.ledger_claim_id)
                if claim is not None:
                    claim.updated_at = utcnow()
            return _note_summary(updated)

    def delete_note(self, note_id: str) -> None:
        with session_scope(self._engine) as session:
            note_repo = NoteRepository(session)
            note = note_repo.require(note_id)
            collection_id = note.collection_id
            claim_id = note.ledger_claim_id
            note_repo.delete(note_id)
            if collection_id is not None:
                CollectionRepository(session).touch(collection_id)
            if claim_id is not None:
                claim = session.get(LedgerClaim, claim_id)
                if claim is not None:
                    claim.updated_at = utcnow()

    def list_notes(
        self,
        *,
        collection_id: str | None = None,
        saved_paper_id: str | None = None,
        run_id: str | None = None,
        local_run_id: str | None = None,
        ledger_claim_id: str | None = None,
    ) -> list[NoteSummary]:
        targets = [
            ("collection", collection_id),
            ("saved_paper", saved_paper_id),
            ("run", run_id),
            ("local_run", local_run_id),
            ("ledger_claim", ledger_claim_id),
        ]
        selected = [(kind, target_id) for kind, target_id in targets if target_id is not None]
        if len(selected) != 1:
            raise ValueError("note listing requires exactly one target")
        target_kind, target_id = selected[0]
        with session_scope(self._engine) as session:
            if target_kind == "collection":
                CollectionRepository(session).require(target_id)
            elif target_kind == "saved_paper":
                SavedPaperRepository(session).require(target_id)
            elif target_kind == "run" and session.get(Run, target_id) is None:
                raise LookupError(f"run not found: {target_id}")
            elif target_kind == "local_run" and session.get(LocalRun, target_id) is None:
                raise LookupError(f"local run not found: {target_id}")
            elif target_kind == "ledger_claim" and session.get(LedgerClaim, target_id) is None:
                raise LookupError(f"claim not found: {target_id}")
            return [
                _note_summary(note)
                for note in NoteRepository(session).list_for_target(target_kind, target_id)
            ]

    def _run_summary(
        self,
        session: Session,
        collection_id: str,
        *,
        run_kind: Literal["pipeline", "local"],
        run_id: str,
    ) -> CollectionRunSummary:
        if run_kind == "pipeline":
            run = session.get(Run, run_id)
            if run is None:
                raise LookupError(f"run not found: {run_id}")
            link = session.get(CollectionRun, (collection_id, run_id))
            return CollectionRunSummary(
                run_kind="pipeline",
                run_id=run.id,
                label=f"{run.entity_a_text} → {run.entity_c_text}",
                status=run.status.value,
                linked_at=link.linked_at.isoformat() if link is not None else utcnow().isoformat(),
            )
        local_run = session.get(LocalRun, run_id)
        if local_run is None:
            raise LookupError(f"local run not found: {run_id}")
        local_link = session.get(
            CollectionLocalRun,
            (collection_id, run_id),
        )
        return CollectionRunSummary(
            run_kind="local",
            run_id=local_run.id,
            label=local_run.query,
            status=local_run.status,
            linked_at=(
                local_link.linked_at.isoformat() if local_link is not None else utcnow().isoformat()
            ),
        )

    def link_run(self, collection_id: str, run_id: str) -> CollectionRunSummary:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            self._require_active_collection(repo, collection_id)
            repo.add_run(collection_id, run_id)
            return self._run_summary(
                session,
                collection_id,
                run_kind="pipeline",
                run_id=run_id,
            )

    def unlink_run(self, collection_id: str, run_id: str) -> None:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            self._require_active_collection(repo, collection_id)
            repo.remove_run(collection_id, run_id)

    def link_local_run(self, collection_id: str, local_run_id: str) -> CollectionRunSummary:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            self._require_active_collection(repo, collection_id)
            repo.add_local_run(collection_id, local_run_id)
            return self._run_summary(
                session,
                collection_id,
                run_kind="local",
                run_id=local_run_id,
            )

    def unlink_local_run(self, collection_id: str, local_run_id: str) -> None:
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            self._require_active_collection(repo, collection_id)
            repo.remove_local_run(collection_id, local_run_id)

    def list_collection_runs(self, collection_id: str) -> list[CollectionRunSummary]:
        with session_scope(self._engine) as session:
            CollectionRepository(session).require(collection_id)
            return self._run_summaries(session, collection_id)


def create_library_service(settings: Settings | None = None) -> LibraryService:
    """Create a library service backed by the configured database."""
    resolved = settings or get_settings()
    configure_logging(resolved.log_level)
    ensure_runtime_dirs(resolved)
    run_migrations(resolved.db.url)
    engine = create_db_engine(resolved.db.url)
    return LibraryService(engine=engine)
