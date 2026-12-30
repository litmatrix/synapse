"""Repositories for library collections, saved papers, tags, notes, and run links."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from synapse.db.base import CollectionKind, utcnow
from synapse.db.models import (
    Collection,
    CollectionLocalRun,
    CollectionPaper,
    CollectionRun,
    CollectionTag,
    LocalRun,
    Note,
    Paper,
    Run,
    SavedPaper,
    SavedPaperTag,
    Tag,
)


def normalize_tag_name(name: str) -> str:
    """Normalize a tag for deterministic case/whitespace-insensitive identity."""
    return " ".join(name.split()).strip().casefold()


class CollectionRepository:
    """Read/write collections, paper membership, and run links."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def _require(self, collection_id: str) -> Collection:
        collection = self.session.get(Collection, collection_id)
        if collection is None:
            raise LookupError(f"collection not found: {collection_id}")
        return collection

    def create(
        self,
        *,
        kind: CollectionKind,
        name: str,
        description: str = "",
        collection_id: str | None = None,
    ) -> Collection:
        now = utcnow()
        collection = Collection(
            id=collection_id or str(uuid4()),
            kind=kind,
            name=name,
            description=description,
            archived_at=None,
            created_at=now,
            updated_at=now,
        )
        self.session.add(collection)
        self.session.flush()
        return collection

    def get(self, collection_id: str) -> Collection | None:
        return self.session.get(Collection, collection_id)

    def require(self, collection_id: str) -> Collection:
        return self._require(collection_id)

    def list_collections(
        self,
        *,
        include_archived: bool = False,
        kind: CollectionKind | None = None,
        limit: int = 100,
    ) -> list[Collection]:
        stmt = select(Collection)
        if not include_archived:
            stmt = stmt.where(Collection.archived_at.is_(None))
        if kind is not None:
            stmt = stmt.where(Collection.kind == kind)
        stmt = stmt.order_by(Collection.created_at.desc(), Collection.id.desc()).limit(limit)
        return list(self.session.scalars(stmt))

    def update(
        self,
        collection_id: str,
        *,
        name: str | None = None,
        kind: CollectionKind | None = None,
        description: str | None = None,
    ) -> Collection:
        collection = self._require(collection_id)
        if name is not None:
            collection.name = name
        if kind is not None:
            collection.kind = kind
        if description is not None:
            collection.description = description
        collection.updated_at = utcnow()
        self.session.flush()
        return collection

    def archive(self, collection_id: str) -> Collection:
        collection = self._require(collection_id)
        now = utcnow()
        if collection.archived_at is None:
            collection.archived_at = now
        collection.updated_at = now
        self.session.flush()
        return collection

    def unarchive(self, collection_id: str) -> Collection:
        collection = self._require(collection_id)
        collection.archived_at = None
        collection.updated_at = utcnow()
        self.session.flush()
        return collection

    def delete(self, collection_id: str) -> bool:
        collection = self._require(collection_id)
        self.session.delete(collection)
        self.session.flush()
        return True

    def touch(self, collection_id: str) -> None:
        collection = self._require(collection_id)
        collection.updated_at = utcnow()
        self.session.flush()

    def get_membership(
        self,
        collection_id: str,
        saved_paper_id: str,
    ) -> CollectionPaper | None:
        return self.session.get(CollectionPaper, (collection_id, saved_paper_id))

    def add_paper(
        self,
        collection_id: str,
        saved_paper_id: str,
        *,
        position: int | None = None,
    ) -> CollectionPaper:
        self._require(collection_id)
        existing = self.get_membership(collection_id, saved_paper_id)
        if existing is not None:
            return existing
        if position is None:
            current_max = self.session.scalar(
                select(func.max(CollectionPaper.position)).where(
                    CollectionPaper.collection_id == collection_id
                )
            )
            position = 0 if current_max is None else int(current_max) + 1
        membership = CollectionPaper(
            collection_id=collection_id,
            saved_paper_id=saved_paper_id,
            position=max(0, int(position)),
            added_at=utcnow(),
        )
        self.session.add(membership)
        self.touch(collection_id)
        self.session.flush()
        return membership

    def remove_paper(self, collection_id: str, saved_paper_id: str) -> bool:
        self._require(collection_id)
        result = self.session.execute(
            delete(CollectionPaper).where(
                CollectionPaper.collection_id == collection_id,
                CollectionPaper.saved_paper_id == saved_paper_id,
            )
        )
        self.session.flush()
        self.touch(collection_id)
        return bool(getattr(result, "rowcount", 0))

    def list_papers(self, collection_id: str) -> list[CollectionPaper]:
        self._require(collection_id)
        stmt = (
            select(CollectionPaper)
            .where(CollectionPaper.collection_id == collection_id)
            .order_by(
                CollectionPaper.position,
                CollectionPaper.added_at,
                CollectionPaper.saved_paper_id,
            )
        )
        return list(self.session.scalars(stmt))

    def list_paper_rows(
        self,
        collection_id: str,
    ) -> list[tuple[CollectionPaper, SavedPaper, Paper]]:
        self._require(collection_id)
        stmt = (
            select(CollectionPaper, SavedPaper, Paper)
            .join(SavedPaper, SavedPaper.id == CollectionPaper.saved_paper_id)
            .join(Paper, Paper.id == SavedPaper.paper_id)
            .where(CollectionPaper.collection_id == collection_id)
            .order_by(
                CollectionPaper.position,
                CollectionPaper.added_at,
                CollectionPaper.saved_paper_id,
            )
        )
        rows: list[tuple[CollectionPaper, SavedPaper, Paper]] = []
        for membership, saved, paper in self.session.execute(stmt).all():
            rows.append((membership, saved, paper))
        return rows

    def reorder_papers(
        self,
        collection_id: str,
        saved_paper_ids: Sequence[str],
    ) -> list[CollectionPaper]:
        self._require(collection_id)
        memberships = self.list_papers(collection_id)
        by_saved_id = {membership.saved_paper_id: membership for membership in memberships}
        requested = list(saved_paper_ids)
        if len(requested) != len(set(requested)) or set(requested) != set(by_saved_id):
            raise ValueError(
                "reorder must include every saved paper in the collection exactly once"
            )
        for position, saved_paper_id in enumerate(requested):
            by_saved_id[saved_paper_id].position = position
        self.touch(collection_id)
        self.session.flush()
        return self.list_papers(collection_id)

    def counts(self, collection_id: str) -> dict[str, int]:
        self._require(collection_id)
        paper_count = int(
            self.session.scalar(
                select(func.count())
                .select_from(CollectionPaper)
                .where(CollectionPaper.collection_id == collection_id)
            )
            or 0
        )
        tag_count = int(
            self.session.scalar(
                select(func.count())
                .select_from(CollectionTag)
                .where(CollectionTag.collection_id == collection_id)
            )
            or 0
        )
        note_count = int(
            self.session.scalar(
                select(func.count()).select_from(Note).where(Note.collection_id == collection_id)
            )
            or 0
        )
        pipeline_run_count = int(
            self.session.scalar(
                select(func.count())
                .select_from(CollectionRun)
                .where(CollectionRun.collection_id == collection_id)
            )
            or 0
        )
        local_run_count = int(
            self.session.scalar(
                select(func.count())
                .select_from(CollectionLocalRun)
                .where(CollectionLocalRun.collection_id == collection_id)
            )
            or 0
        )
        return {
            "paper_count": paper_count,
            "tag_count": tag_count,
            "note_count": note_count,
            "pipeline_run_count": pipeline_run_count,
            "local_run_count": local_run_count,
        }

    def add_run(self, collection_id: str, run_id: str) -> CollectionRun:
        self._require(collection_id)
        if self.session.get(Run, run_id) is None:
            raise LookupError(f"run not found: {run_id}")
        existing = self.session.get(CollectionRun, (collection_id, run_id))
        if existing is not None:
            return existing
        link = CollectionRun(
            collection_id=collection_id,
            run_id=run_id,
            linked_at=utcnow(),
        )
        self.session.add(link)
        self.touch(collection_id)
        self.session.flush()
        return link

    def remove_run(self, collection_id: str, run_id: str) -> bool:
        self._require(collection_id)
        result = self.session.execute(
            delete(CollectionRun).where(
                CollectionRun.collection_id == collection_id,
                CollectionRun.run_id == run_id,
            )
        )
        self.session.flush()
        self.touch(collection_id)
        return bool(getattr(result, "rowcount", 0))

    def list_run_links(self, collection_id: str) -> list[CollectionRun]:
        self._require(collection_id)
        stmt = (
            select(CollectionRun)
            .where(CollectionRun.collection_id == collection_id)
            .order_by(CollectionRun.linked_at, CollectionRun.run_id)
        )
        return list(self.session.scalars(stmt))

    def add_local_run(self, collection_id: str, local_run_id: str) -> CollectionLocalRun:
        self._require(collection_id)
        if self.session.get(LocalRun, local_run_id) is None:
            raise LookupError(f"local run not found: {local_run_id}")
        existing = self.session.get(CollectionLocalRun, (collection_id, local_run_id))
        if existing is not None:
            return existing
        link = CollectionLocalRun(
            collection_id=collection_id,
            local_run_id=local_run_id,
            linked_at=utcnow(),
        )
        self.session.add(link)
        self.touch(collection_id)
        self.session.flush()
        return link

    def remove_local_run(self, collection_id: str, local_run_id: str) -> bool:
        self._require(collection_id)
        result = self.session.execute(
            delete(CollectionLocalRun).where(
                CollectionLocalRun.collection_id == collection_id,
                CollectionLocalRun.local_run_id == local_run_id,
            )
        )
        self.session.flush()
        self.touch(collection_id)
        return bool(getattr(result, "rowcount", 0))

    def list_local_run_links(self, collection_id: str) -> list[CollectionLocalRun]:
        self._require(collection_id)
        stmt = (
            select(CollectionLocalRun)
            .where(CollectionLocalRun.collection_id == collection_id)
            .order_by(CollectionLocalRun.linked_at, CollectionLocalRun.local_run_id)
        )
        return list(self.session.scalars(stmt))


class SavedPaperRepository:
    """Manage global saved-paper records keyed uniquely by paper id."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, saved_paper_id: str) -> SavedPaper | None:
        return self.session.get(SavedPaper, saved_paper_id)

    def require(self, saved_paper_id: str) -> SavedPaper:
        saved = self.get(saved_paper_id)
        if saved is None:
            raise LookupError(f"saved paper not found: {saved_paper_id}")
        return saved

    def get_by_paper_id(self, paper_id: int) -> SavedPaper | None:
        stmt = select(SavedPaper).where(SavedPaper.paper_id == paper_id)
        return self.session.scalar(stmt)

    def save_paper(self, paper_id: int) -> SavedPaper:
        if self.session.get(Paper, paper_id) is None:
            raise LookupError(f"paper not found: {paper_id}")
        existing = self.get_by_paper_id(paper_id)
        if existing is not None:
            return existing
        saved = SavedPaper(
            id=str(uuid4()),
            paper_id=paper_id,
            saved_at=utcnow(),
        )
        self.session.add(saved)
        self.session.flush()
        return saved

    def unsave(self, saved_paper_id: str) -> bool:
        saved = self.session.get(SavedPaper, saved_paper_id)
        if saved is None:
            return False
        self.session.delete(saved)
        self.session.flush()
        return True

    def list_saved(self, *, limit: int = 100) -> list[SavedPaper]:
        stmt = select(SavedPaper).order_by(SavedPaper.saved_at.desc(), SavedPaper.id).limit(limit)
        return list(self.session.scalars(stmt))

    def list_with_papers(self, *, limit: int = 100) -> list[tuple[SavedPaper, Paper]]:
        stmt = (
            select(SavedPaper, Paper)
            .join(Paper, Paper.id == SavedPaper.paper_id)
            .order_by(SavedPaper.saved_at.desc(), SavedPaper.id)
            .limit(limit)
        )
        rows: list[tuple[SavedPaper, Paper]] = []
        for saved, paper in self.session.execute(stmt).all():
            rows.append((saved, paper))
        return rows


class TagRepository:
    """Manage tags and explicit tag associations for saved papers and collections."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, tag_id: str) -> Tag | None:
        return self.session.get(Tag, tag_id)

    def require(self, tag_id: str) -> Tag:
        tag = self.get(tag_id)
        if tag is None:
            raise LookupError(f"tag not found: {tag_id}")
        return tag

    def get_by_normalized(self, normalized_name: str) -> Tag | None:
        stmt = select(Tag).where(Tag.normalized_name == normalized_name)
        return self.session.scalar(stmt)

    def get_or_create(
        self,
        name: str,
        *,
        normalized_name: str | None = None,
        color: str | None = None,
    ) -> Tag:
        normalized = normalized_name or normalize_tag_name(name)
        existing = self.get_by_normalized(normalized)
        if existing is not None:
            return existing
        tag = Tag(
            id=str(uuid4()),
            name=name,
            normalized_name=normalized,
            color=color,
            created_at=utcnow(),
        )
        self.session.add(tag)
        self.session.flush()
        return tag

    def list_all(self) -> list[Tag]:
        stmt = select(Tag).order_by(Tag.normalized_name, Tag.id)
        return list(self.session.scalars(stmt))

    def delete(self, tag_id: str) -> bool:
        tag = self.session.get(Tag, tag_id)
        if tag is None:
            return False
        self.session.delete(tag)
        self.session.flush()
        return True

    def add_saved_paper_tag(self, saved_paper_id: str, tag_id: str) -> SavedPaperTag:
        existing = self.session.get(SavedPaperTag, (saved_paper_id, tag_id))
        if existing is not None:
            return existing
        link = SavedPaperTag(
            saved_paper_id=saved_paper_id,
            tag_id=tag_id,
            created_at=utcnow(),
        )
        self.session.add(link)
        self.session.flush()
        return link

    def remove_saved_paper_tag(self, saved_paper_id: str, tag_id: str) -> bool:
        result = self.session.execute(
            delete(SavedPaperTag).where(
                SavedPaperTag.saved_paper_id == saved_paper_id,
                SavedPaperTag.tag_id == tag_id,
            )
        )
        self.session.flush()
        return bool(getattr(result, "rowcount", 0))

    def list_saved_paper_tags(self, saved_paper_id: str) -> list[Tag]:
        stmt = (
            select(Tag)
            .join(SavedPaperTag, SavedPaperTag.tag_id == Tag.id)
            .where(SavedPaperTag.saved_paper_id == saved_paper_id)
            .order_by(Tag.normalized_name, Tag.id)
        )
        return list(self.session.scalars(stmt))

    def add_collection_tag(self, collection_id: str, tag_id: str) -> CollectionTag:
        existing = self.session.get(CollectionTag, (collection_id, tag_id))
        if existing is not None:
            return existing
        link = CollectionTag(
            collection_id=collection_id,
            tag_id=tag_id,
            created_at=utcnow(),
        )
        self.session.add(link)
        self.session.flush()
        return link

    def remove_collection_tag(self, collection_id: str, tag_id: str) -> bool:
        result = self.session.execute(
            delete(CollectionTag).where(
                CollectionTag.collection_id == collection_id,
                CollectionTag.tag_id == tag_id,
            )
        )
        self.session.flush()
        return bool(getattr(result, "rowcount", 0))

    def list_collection_tags(self, collection_id: str) -> list[Tag]:
        stmt = (
            select(Tag)
            .join(CollectionTag, CollectionTag.tag_id == Tag.id)
            .where(CollectionTag.collection_id == collection_id)
            .order_by(Tag.normalized_name, Tag.id)
        )
        return list(self.session.scalars(stmt))


class NoteRepository:
    """Manage notes attached to exactly one library or run target."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create(
        self,
        *,
        body: str,
        title: str | None = None,
        collection_id: str | None = None,
        saved_paper_id: str | None = None,
        run_id: str | None = None,
        local_run_id: str | None = None,
        ledger_claim_id: str | None = None,
    ) -> Note:
        now = utcnow()
        note = Note(
            id=str(uuid4()),
            title=title,
            body=body,
            collection_id=collection_id,
            saved_paper_id=saved_paper_id,
            run_id=run_id,
            local_run_id=local_run_id,
            ledger_claim_id=ledger_claim_id,
            created_at=now,
            updated_at=now,
        )
        self.session.add(note)
        self.session.flush()
        return note

    def get(self, note_id: str) -> Note | None:
        return self.session.get(Note, note_id)

    def require(self, note_id: str) -> Note:
        note = self.get(note_id)
        if note is None:
            raise LookupError(f"note not found: {note_id}")
        return note

    def update(
        self,
        note_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
        title_provided: bool = False,
    ) -> Note:
        note = self.require(note_id)
        if title_provided:
            note.title = title
        if body is not None:
            note.body = body
        note.updated_at = utcnow()
        self.session.flush()
        return note

    def delete(self, note_id: str) -> bool:
        note = self.session.get(Note, note_id)
        if note is None:
            return False
        self.session.delete(note)
        self.session.flush()
        return True

    def list_for_target(self, target_kind: str, target_id: str) -> list[Note]:
        column: Any
        if target_kind == "collection":
            column = Note.collection_id
        elif target_kind == "saved_paper":
            column = Note.saved_paper_id
        elif target_kind == "run":
            column = Note.run_id
        elif target_kind == "local_run":
            column = Note.local_run_id
        elif target_kind == "ledger_claim":
            column = Note.ledger_claim_id
        else:
            raise ValueError(f"unknown note target kind: {target_kind}")
        stmt = select(Note).where(column == target_id).order_by(Note.created_at, Note.id)
        return list(self.session.scalars(stmt))

    def count_for_saved_paper(self, saved_paper_id: str) -> int:
        total = self.session.scalar(
            select(func.count()).select_from(Note).where(Note.saved_paper_id == saved_paper_id)
        )
        return int(total or 0)

    def note_counts_by_saved_paper(
        self,
        saved_paper_ids: Sequence[str],
    ) -> dict[str, int]:
        if not saved_paper_ids:
            return {}
        stmt = (
            select(Note.saved_paper_id, func.count())
            .where(Note.saved_paper_id.in_(list(saved_paper_ids)))
            .group_by(Note.saved_paper_id)
        )
        return {
            str(saved_paper_id): int(count)
            for saved_paper_id, count in self.session.execute(stmt).all()
        }
