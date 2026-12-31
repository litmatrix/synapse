"""BibTeX/RIS/Zotero and PDF-folder library import/export connectors."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from synapse.config import Settings, ensure_runtime_dirs, get_settings
from synapse.core.audit import sha256_bytes, sha256_json, sha256_text
from synapse.core.ingestion import detect_media_type
from synapse.core.library_formats import (
    LIBRARY_CONNECTOR_PARSER_VERSION,
    LibraryFormatError,
    LibraryParseResult,
    LibraryRecord,
    canonical_record_hash,
    normalize_doi,
    normalize_pmid,
    parse_library_file,
    parse_sidecar_bytes,
    render_bibtex,
    render_ris,
    render_sidecar,
    render_zotero,
    sidecar_path_for,
)
from synapse.db.base import CollectionKind, PaperSource, utcnow
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import (
    ClaimEvidence,
    ClaimExtractionCache,
    Collection,
    DocumentChunk,
    DocumentClaim,
    DocumentConcept,
    DocumentReference,
    DocumentSection,
    IngestionJob,
    LibraryImportEntry,
    LibraryImportJob,
    Paper,
    PaperBibliographicMetadata,
    PaperEmbedding,
    SavedPaper,
)
from synapse.db.repositories import (
    CollectionRepository,
    IngestionRepository,
    NoteRepository,
    PaperRepository,
    SavedPaperRepository,
    TagRepository,
)
from synapse.db.repositories.papers import compute_content_hash
from synapse.services.local_corpus import LocalCorpusError, LocalCorpusService

Validator = Callable[[], datetime]

_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9_.:-]+")
_IMPORT_FORMATS = frozenset({"bibtex", "ris", "zotero", "pdf_folder"})
_CONFLICT_POLICIES = frozenset({"skip", "link-existing", "update"})


class LibraryConnectorError(Exception):
    """Structured library connector error with a stable code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "library_import_failed",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


class _DryRunRollback(Exception):
    pass


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LibraryImportEntryView(_StrictModel):
    id: str
    job_id: str
    source_index: int
    source_key: str | None = None
    raw_sha256: str
    raw_entry: dict[str, Any] = Field(default_factory=dict)
    parsed_fields: dict[str, Any] = Field(default_factory=dict)
    status: str
    paper_id: int | None = None
    saved_paper_id: str | None = None
    matched_by: str | None = None
    reason: str | None = None
    warnings: list[str] = Field(default_factory=list)
    created_at: str


class LibraryImportJobSummary(_StrictModel):
    id: str
    source_format: str
    source_name: str
    source_sha256: str
    collection_id: str | None = None
    status: str
    total_count: int = 0
    created_count: int = 0
    updated_count: int = 0
    deduplicated_count: int = 0
    conflict_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    warning_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class LibraryImportResult(_StrictModel):
    job: LibraryImportJobSummary
    entries: list[LibraryImportEntryView] = Field(default_factory=list)
    dry_run: bool = False


class LibraryExportResult(_StrictModel):
    output_path: str
    format: str
    collection_id: str
    entry_count: int
    sidecar_path: str | None = None
    sidecar_sha256: str | None = None
    warnings: list[str] = Field(default_factory=list)


def _iso(value: datetime | None) -> str:
    return value.isoformat() if value is not None else ""


def _entry_view(row: LibraryImportEntry) -> LibraryImportEntryView:
    return LibraryImportEntryView(
        id=row.id,
        job_id=row.job_id,
        source_index=row.source_index,
        source_key=row.source_key,
        raw_sha256=row.raw_sha256,
        raw_entry=dict(row.raw_entry or {}),
        parsed_fields=dict(row.parsed_fields or {}),
        status=row.status,
        paper_id=row.paper_id,
        saved_paper_id=row.saved_paper_id,
        matched_by=row.matched_by,
        reason=row.reason,
        warnings=list(row.warnings or []),
        created_at=_iso(row.created_at),
    )


def _job_summary(row: LibraryImportJob) -> LibraryImportJobSummary:
    return LibraryImportJobSummary(
        id=row.id,
        source_format=row.source_format,
        source_name=row.source_name,
        source_sha256=row.source_sha256,
        collection_id=row.collection_id,
        status=row.status,
        total_count=row.total_count,
        created_count=row.created_count,
        updated_count=row.updated_count,
        deduplicated_count=row.deduplicated_count,
        conflict_count=row.conflict_count,
        skipped_count=row.skipped_count,
        failed_count=row.failed_count,
        warning_count=row.warning_count,
        warnings=list(row.warnings or []),
        provenance=dict(row.provenance or {}),
        created_at=_iso(row.created_at),
    )


def _safe_record_key(record: LibraryRecord) -> str:
    key = record.source_key.strip() if record.source_key else ""
    if not key:
        key = canonical_record_hash(record)[:24]
    safe = _SAFE_KEY_RE.sub("-", key).strip("-")
    return safe[:120] or canonical_record_hash(record)[:24]


def _import_source_id(source_format: str, record: LibraryRecord) -> str:
    base = record.source_key.strip() if record.source_key else canonical_record_hash(record)[:24]
    digest = sha256_text(f"{source_format}:{base}")[:24]
    return f"import:{source_format}:{digest}"


def _parsed_fields(record: LibraryRecord) -> dict[str, Any]:
    payload = record.model_dump(
        mode="json",
        exclude={"source_index", "raw_entry", "warnings", "raw_sha256"},
    )
    fields = payload.get("fields")
    if isinstance(fields, Mapping):
        payload["fields"] = {
            str(key): value for key, value in sorted(fields.items(), key=lambda pair: str(pair[0]))
        }
    return payload


def _record_warnings(record: LibraryRecord) -> list[str]:
    warnings = list(record.warnings)
    if not record.title:
        warnings.append("missing_title")
    return sorted(set(warnings))


def _raw_sha(record: LibraryRecord) -> str:
    return record.raw_sha256 or canonical_record_hash(record)


def _find_by_doi(session: Session, doi: str) -> list[Paper]:
    rows = session.scalars(select(Paper).where(Paper.doi.is_not(None)).order_by(Paper.id))
    return [paper for paper in rows if normalize_doi(paper.doi) == doi]


def _find_by_pmid(session: Session, pmid: str) -> list[Paper]:
    rows = session.scalars(select(Paper).where(Paper.pmid.is_not(None)).order_by(Paper.id))
    matches = [paper for paper in rows if normalize_pmid(paper.pmid) == pmid]
    if matches:
        return matches
    fallback = session.scalars(
        select(Paper)
        .where(Paper.source == PaperSource.PUBMED, Paper.source_id == pmid)
        .order_by(Paper.id)
    )
    return list(fallback)


def _find_by_content_hash(session: Session, content_hash: str) -> list[Paper]:
    return list(
        session.scalars(select(Paper).where(Paper.content_hash == content_hash).order_by(Paper.id))
    )


def _find_by_source_id(session: Session, source_id: str) -> list[Paper]:
    return list(
        session.scalars(
            select(Paper)
            .where(Paper.source == PaperSource.MANUAL, Paper.source_id == source_id)
            .order_by(Paper.id)
        )
    )


def _dedupe_lookup(
    session: Session,
    record: LibraryRecord,
    source_format: str,
) -> tuple[Paper | None, str | None, list[str], list[str]]:
    matches: dict[int, tuple[Paper, list[str]]] = {}

    def _add(papers: Sequence[Paper], matched_by: str) -> None:
        for paper in papers:
            entry = matches.get(int(paper.id))
            if entry is None:
                matches[int(paper.id)] = (paper, [matched_by])
            elif matched_by not in entry[1]:
                entry[1].append(matched_by)

    if record.doi:
        _add(_find_by_doi(session, record.doi), "doi")
    if record.pmid:
        _add(_find_by_pmid(session, record.pmid), "pmid")
    if record.title:
        content_hash = compute_content_hash(record.title, record.abstract)
        _add(_find_by_content_hash(session, content_hash), "content_hash")
    _add(_find_by_source_id(session, _import_source_id(source_format, record)), "source_key")
    if not matches:
        return None, None, [], []
    if len(matches) > 1:
        return (
            None,
            None,
            ["conflicting_identifiers"],
            sorted({f"matched_paper:{paper_id}" for paper_id in matches}),
        )
    paper, by = next(iter(matches.values()))
    priority = ("doi", "pmid", "content_hash", "source_key")
    matched_by = next((name for name in priority if name in by), by[0])
    conflicts: list[str] = []
    warnings: list[str] = []
    if record.doi and paper.doi and normalize_doi(paper.doi) != record.doi:
        conflicts.append("doi_mismatch")
    if record.pmid and paper.pmid and normalize_pmid(paper.pmid) != record.pmid:
        conflicts.append("pmid_mismatch")
    if record.title and paper.title:
        record_title = " ".join(record.title.split()).casefold()
        paper_title = " ".join(paper.title.split()).casefold()
        if record_title != paper_title:
            conflicts.append("title_mismatch")
    if (
        record.abstract
        and paper.abstract
        and " ".join(record.abstract.split()) != " ".join(paper.abstract.split())
    ):
        warnings.append("abstract_differs")
    if (
        not conflicts
        and record.title
        and paper.title
        and compute_content_hash(record.title, record.abstract) != paper.content_hash
    ):
        warnings.append("content_hash_differs")
    return paper, matched_by, sorted(set(conflicts)), sorted(set(warnings))


def _upsert_bibliographic_metadata(
    session: Session,
    paper_id: int,
    record: LibraryRecord,
    *,
    source_format: str,
    update_existing: bool,
    now: datetime,
) -> None:
    existing = session.get(PaperBibliographicMetadata, paper_id)
    if existing is not None and not update_existing:
        return
    payload = {
        "source_format": source_format,
        "source_key": record.source_key or None,
        "fields": dict(record.fields),
        "raw_entry_sha256": _raw_sha(record),
        "updated_at": now,
    }
    if existing is None:
        session.add(PaperBibliographicMetadata(paper_id=paper_id, **payload))
    else:
        existing.source_format = source_format
        existing.source_key = record.source_key or None
        existing.fields = dict(record.fields)
        existing.raw_entry_sha256 = _raw_sha(record)
        existing.updated_at = now
    session.flush()


def _apply_record_metadata_to_paper(paper: Paper, record: LibraryRecord) -> None:
    if record.title:
        paper.title = record.title
    if record.abstract is not None:
        paper.abstract = record.abstract
    if record.pmid:
        paper.pmid = record.pmid
    if record.doi:
        paper.doi = record.doi
    if record.authors:
        paper.authors = list(record.authors)
    if record.journal:
        paper.journal = record.journal
    if record.pub_year is not None:
        paper.pub_year = record.pub_year
    paper.content_hash = compute_content_hash(paper.title, paper.abstract)


def _fill_missing_paper_metadata(paper: Paper, record: LibraryRecord) -> None:
    if not paper.abstract and record.abstract:
        paper.abstract = record.abstract
    if not paper.pmid and record.pmid:
        paper.pmid = record.pmid
    if not paper.doi and record.doi:
        paper.doi = record.doi
    if not paper.authors and record.authors:
        paper.authors = list(record.authors)
    if not paper.journal and record.journal:
        paper.journal = record.journal
    if paper.pub_year is None and record.pub_year is not None:
        paper.pub_year = record.pub_year


def _normalize_collection_name(name: str) -> str:
    return " ".join(name.split()).strip().casefold()


def _find_collection_by_name(
    session: Session,
    name: str,
    *,
    kind: CollectionKind | None = None,
) -> Collection | None:
    target = _normalize_collection_name(name)
    if not target:
        return None
    rows = session.scalars(select(Collection).order_by(Collection.created_at, Collection.id))
    for collection in rows:
        if _normalize_collection_name(collection.name) != target:
            continue
        if kind is not None and collection.kind is not kind:
            continue
        return collection
    return None


def _require_active_collection(session: Session, collection_id: str) -> Collection:
    collection = session.get(Collection, collection_id)
    if collection is None:
        raise LibraryConnectorError(
            f"collection not found: {collection_id}", code="collection_not_found"
        )
    if collection.archived_at is not None:
        raise LibraryConnectorError(
            f"collection is archived: {collection_id}", code="collection_archived"
        )
    return collection


def _resolve_or_create_collection(
    session: Session,
    *,
    collection_id: str | None,
    collection_name: str | None,
    default_name: str,
    kind: CollectionKind = CollectionKind.COLLECTION,
    explicit: bool = True,
) -> Collection:
    if collection_id is not None:
        return _require_active_collection(session, collection_id)
    if collection_name is not None:
        name = collection_name.strip()
        if not name:
            raise LibraryConnectorError(
                "collection name must not be empty", code="invalid_argument"
            )
    else:
        name = default_name.strip() or "Imported library"
    existing = _find_collection_by_name(session, name, kind=kind)
    if existing is None and kind is not CollectionKind.COLLECTION:
        existing = _find_collection_by_name(session, name)
    if existing is not None:
        if existing.archived_at is not None:
            if explicit or collection_name is not None:
                raise LibraryConnectorError(
                    f"collection is archived: {existing.id}", code="collection_archived"
                )
        else:
            return existing
    if existing is not None and existing.archived_at is not None and not explicit:
        name = f"{name} (imported)"
    collection = Collection(
        id=str(uuid4()),
        kind=kind,
        name=name,
        description="",
        archived_at=None,
        created_at=utcnow(),
        updated_at=utcnow(),
    )
    session.add(collection)
    session.flush()
    return collection


def _ensure_saved_and_membership(
    session: Session,
    collection: Collection,
    paper_id: int,
) -> SavedPaper:
    saved = SavedPaperRepository(session).save_paper(paper_id)
    CollectionRepository(session).add_paper(collection.id, saved.id)
    return saved


def _add_saved_tags(session: Session, saved_paper_id: str, keywords: Sequence[str]) -> None:
    tag_repo = TagRepository(session)
    for keyword in keywords:
        name = " ".join(str(keyword).split()).strip()
        if not name:
            continue
        tag = tag_repo.get_or_create(name[:100])
        tag_repo.add_saved_paper_tag(saved_paper_id, tag.id)


def _add_collection_tags(session: Session, collection_id: str, tags: Sequence[str]) -> None:
    tag_repo = TagRepository(session)
    for tag_name in tags:
        name = " ".join(str(tag_name).split()).strip()
        if not name:
            continue
        tag = tag_repo.get_or_create(name[:100])
        tag_repo.add_collection_tag(collection_id, tag.id)


def _ensure_note(
    session: Session,
    *,
    target_kind: str,
    target_id: str,
    title: str | None,
    body: str,
) -> None:
    note_repo = NoteRepository(session)
    cleaned_body = body.strip()
    if not cleaned_body:
        return
    cleaned_title = title.strip() if isinstance(title, str) and title.strip() else None
    for existing in note_repo.list_for_target(target_kind, target_id):
        if (existing.title or None) == cleaned_title and existing.body.strip() == cleaned_body:
            return
    if target_kind == "collection":
        note_repo.create(
            body=cleaned_body,
            title=cleaned_title,
            collection_id=target_id,
        )
    elif target_kind == "saved_paper":
        note_repo.create(
            body=cleaned_body,
            title=cleaned_title,
            saved_paper_id=target_id,
        )
    else:
        raise LibraryConnectorError(
            f"unsupported note target kind: {target_kind}", code="library_import_failed"
        )


def _merge_collections(
    base: Sequence[Mapping[str, Any]],
    extra: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for source in (base, extra):
        for item in source:
            if not isinstance(item, Mapping):
                continue
            payload = {str(key): value for key, value in item.items()}
            name = str(
                payload.get("name")
                or payload.get("collection_name")
                or payload.get("title")
                or payload.get("key")
                or ""
            ).strip()
            if not name:
                continue
            key = _normalize_collection_name(name)
            existing = merged.get(key)
            if existing is None:
                payload["name"] = name
                merged[key] = payload
                order.append(key)
                continue
            paper_keys = {
                str(item_key)
                for item_key in (existing.get("paper_keys") or [])
                if item_key is not None
            } | {
                str(item_key)
                for item_key in (payload.get("paper_keys") or [])
                if item_key is not None
            }
            tags = list(
                dict.fromkeys([*(existing.get("tags") or []), *(payload.get("tags") or [])])
            )
            existing["paper_keys"] = sorted(paper_keys)
            existing["tags"] = tags
            for field_name in ("kind", "description"):
                if payload.get(field_name):
                    existing[field_name] = payload[field_name]
    return [merged[key] for key in order]


def _merge_notes(
    base: Sequence[Mapping[str, Any]],
    extra: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for source in (base, extra):
        for item in source:
            if not isinstance(item, Mapping):
                continue
            payload = {str(key): value for key, value in item.items()}
            target_kind = str(payload.get("target_kind") or "collection")
            target = str(
                payload.get("collection_name")
                or payload.get("target_key")
                or payload.get("parent_key")
                or ""
            )
            body = str(payload.get("body") or payload.get("note") or "").strip()
            title = str(payload.get("title") or "").strip()
            if not body:
                continue
            key = (target_kind, target, title, body)
            if key in seen:
                continue
            seen.add(key)
            merged.append(payload)
    return merged


def _load_sidecar(
    path: Path,
    *,
    explicit_sidecar: Path | None,
) -> dict[str, Any] | None:
    sidecar_path: Path | None
    if explicit_sidecar is not None:
        sidecar_path = explicit_sidecar
        if not sidecar_path.is_file():
            raise LibraryConnectorError(
                f"library sidecar not found: {sidecar_path}",
                code="invalid_library_file",
            )
    else:
        candidate = sidecar_path_for(path)
        sidecar_path = candidate if candidate.is_file() else None
    if sidecar_path is None:
        return None
    try:
        return parse_sidecar_bytes(sidecar_path.read_bytes())
    except LibraryFormatError as exc:
        raise LibraryConnectorError(str(exc), code=exc.code, details=exc.details) from exc


def _library_error_from_format(exc: LibraryFormatError) -> LibraryConnectorError:
    return LibraryConnectorError(str(exc), code=exc.code, details=exc.details)


class LibraryConnectorService:
    """Import/export Bibliographic libraries and PDF folders idempotently."""

    def __init__(
        self,
        *,
        engine: Engine,
        settings: Settings | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._engine = engine
        self._settings = settings
        self._clock = clock

    def close(self) -> None:
        self._engine.dispose()

    def _now(self) -> datetime:
        value = self._clock() if self._clock is not None else utcnow()
        if value.tzinfo is None:
            raise ValueError("library connector clock must return timezone-aware datetimes")
        return value.astimezone(UTC)

    def import_file(
        self,
        path: Path | str,
        *,
        format: str = "auto",
        collection_id: str | None = None,
        collection_name: str | None = None,
        dry_run: bool = False,
        on_conflict: str = "skip",
        sidecar_path: Path | str | None = None,
    ) -> LibraryImportResult:
        """Import a BibTeX, RIS, or Zotero JSON library into the library."""
        policy = on_conflict.strip().casefold()
        if policy not in _CONFLICT_POLICIES:
            raise LibraryConnectorError(
                "on_conflict must be one of: skip, link-existing, update",
                code="invalid_argument",
            )
        file_path = Path(path)
        if format.strip().casefold() == "pdf_folder":
            return self.import_pdf_folder(
                file_path,
                collection_id=collection_id,
                collection_name=collection_name,
                dry_run=dry_run,
            )
        try:
            parsed = parse_library_file(file_path, format=format)
        except LibraryFormatError as exc:
            raise _library_error_from_format(exc) from exc
        try:
            content = file_path.read_bytes()
        except OSError as exc:
            raise LibraryConnectorError(
                f"could not read library import file: {exc}", code="invalid_library_file"
            ) from exc
        source_sha = sha256_bytes(content)
        sidecar = _load_sidecar(
            file_path,
            explicit_sidecar=Path(sidecar_path) if sidecar_path is not None else None,
        )
        collections_meta = _merge_collections(
            parsed.collections,
            [
                item
                for item in (sidecar.get("collections", []) if sidecar else [])
                if isinstance(item, Mapping)
            ],
        )
        notes_meta = _merge_notes(
            parsed.notes,
            [
                item
                for item in (sidecar.get("notes", []) if sidecar else [])
                if isinstance(item, Mapping)
            ],
        )
        return self._import_parsed_records(
            parsed=parsed,
            records=parsed.records,
            source_format=parsed.source_format,
            source_name=file_path.name,
            source_sha256=source_sha,
            collections_meta=collections_meta,
            notes_meta=notes_meta,
            collection_id=collection_id,
            collection_name=collection_name,
            default_collection_name=file_path.stem or "Imported library",
            dry_run=dry_run,
            on_conflict=policy,
            provenance={
                "parser_version": LIBRARY_CONNECTOR_PARSER_VERSION,
                "encoding": parsed.encoding,
                "format_requested": format,
                "sidecar_used": sidecar is not None,
                "on_conflict": policy,
                "dry_run": dry_run,
                "parser_warnings": list(parsed.warnings),
            },
        )

    def _import_parsed_records(
        self,
        *,
        parsed: LibraryParseResult | None,
        records: Sequence[LibraryRecord],
        source_format: str,
        source_name: str,
        source_sha256: str,
        collections_meta: Sequence[Mapping[str, Any]],
        notes_meta: Sequence[Mapping[str, Any]],
        collection_id: str | None,
        collection_name: str | None,
        default_collection_name: str,
        dry_run: bool,
        on_conflict: str,
        provenance: Mapping[str, Any],
    ) -> LibraryImportResult:
        del parsed
        job_id = str(uuid4())
        now = self._now()
        rollback_result: LibraryImportResult | None = None
        try:
            with session_scope(self._engine) as session:
                job = LibraryImportJob(
                    id=job_id,
                    source_format=source_format,
                    source_name=source_name,
                    source_sha256=source_sha256,
                    collection_id=None,
                    status="completed",
                    total_count=0,
                    created_count=0,
                    updated_count=0,
                    deduplicated_count=0,
                    conflict_count=0,
                    skipped_count=0,
                    failed_count=0,
                    warning_count=0,
                    warnings=[],
                    provenance=dict(provenance),
                    created_at=now,
                )
                session.add(job)
                session.flush()
                explicit_collection: Collection | None = None
                if collection_id is not None or collection_name is not None:
                    explicit_collection = _resolve_or_create_collection(
                        session,
                        collection_id=collection_id,
                        collection_name=collection_name,
                        default_name=default_collection_name,
                        explicit=True,
                    )
                job_warnings: list[str] = list(provenance.get("parser_warnings") or [])
                entries: list[LibraryImportEntry] = []
                saved_by_key: dict[str, SavedPaper] = {}
                papers_by_key: dict[str, Paper] = {}
                records_by_key: dict[str, LibraryRecord] = {}
                effective_keys: list[str] = []

                for record in records:
                    record_key = record.source_key or f"entry-{record.source_index}"
                    warnings = _record_warnings(record)
                    status: str
                    matched_by: str | None = None
                    reason: str | None = None
                    paper: Paper | None = None
                    saved: SavedPaper | None = None
                    if not record.title:
                        status = "skipped"
                        reason = "missing_title"
                    else:
                        paper, matched_by, conflicts, match_warnings = _dedupe_lookup(
                            session, record, source_format
                        )
                        warnings.extend(match_warnings)
                        if conflicts:
                            if on_conflict == "skip":
                                status = "conflict"
                                reason = ",".join(conflicts)
                            else:
                                if paper is None:
                                    status = "conflict"
                                    reason = ",".join(conflicts)
                                elif on_conflict == "update":
                                    _apply_record_metadata_to_paper(paper, record)
                                    session.flush()
                                    _upsert_bibliographic_metadata(
                                        session,
                                        int(paper.id),
                                        record,
                                        source_format=source_format,
                                        update_existing=True,
                                        now=now,
                                    )
                                    status = "updated"
                                    reason = ",".join(conflicts)
                                else:
                                    status = "deduplicated"
                                    reason = ",".join(conflicts)
                        elif paper is not None:
                            matched_by = matched_by or "content_hash"
                            if on_conflict == "update":
                                _apply_record_metadata_to_paper(paper, record)
                                session.flush()
                                _upsert_bibliographic_metadata(
                                    session,
                                    int(paper.id),
                                    record,
                                    source_format=source_format,
                                    update_existing=True,
                                    now=now,
                                )
                                status = "updated"
                            else:
                                status = "deduplicated"
                        else:
                            paper = PaperRepository(session).upsert(
                                source=PaperSource.MANUAL,
                                source_id=_import_source_id(source_format, record),
                                title=record.title,
                                abstract=record.abstract,
                                pmid=record.pmid,
                                doi=record.doi,
                                authors=list(record.authors) or None,
                                journal=record.journal,
                                pub_year=record.pub_year,
                            )
                            _upsert_bibliographic_metadata(
                                session,
                                int(paper.id),
                                record,
                                source_format=source_format,
                                update_existing=True,
                                now=now,
                            )
                            status = "created"
                        if paper is not None and status != "conflict":
                            saved = SavedPaperRepository(session).save_paper(int(paper.id))
                            if record.keywords:
                                _add_saved_tags(session, saved.id, record.keywords)
                            saved_by_key[record_key] = saved
                            papers_by_key[record_key] = paper
                            records_by_key[record_key] = record
                            effective_keys.append(record_key)
                    entry = LibraryImportEntry(
                        id=str(uuid4()),
                        job_id=job_id,
                        source_index=record.source_index,
                        source_key=record.source_key or None,
                        raw_sha256=_raw_sha(record),
                        raw_entry=dict(record.raw_entry or {}),
                        parsed_fields=_parsed_fields(record),
                        status=status,
                        paper_id=int(paper.id) if paper is not None else None,
                        saved_paper_id=saved.id if saved is not None else None,
                        matched_by=matched_by,
                        reason=reason,
                        warnings=sorted(set(warnings)),
                        created_at=now,
                    )
                    session.add(entry)
                    entries.append(entry)
                session.flush()

                # Resolve collection assignments, membership, tags, and notes.
                collection_assignments: list[tuple[Collection, list[str]]] = []
                created_collections: dict[str, Collection] = {}
                if explicit_collection is not None:
                    collection_assignments.append((explicit_collection, list(effective_keys)))
                    created_collections[_normalize_collection_name(explicit_collection.name)] = (
                        explicit_collection
                    )
                elif collections_meta:
                    for spec in collections_meta:
                        raw_name = str(
                            spec.get("name")
                            or spec.get("collection_name")
                            or spec.get("title")
                            or spec.get("key")
                            or ""
                        ).strip()
                        if not raw_name:
                            continue
                        try:
                            kind = CollectionKind(str(spec.get("kind") or "collection"))
                        except ValueError:
                            kind = CollectionKind.COLLECTION
                        collection = _resolve_or_create_collection(
                            session,
                            collection_id=None,
                            collection_name=raw_name,
                            default_name=raw_name,
                            kind=kind,
                            explicit=False,
                        )
                        if spec.get("description"):
                            description = str(spec.get("description") or "").strip()
                            if description and not collection.description:
                                collection.description = description[:4000]
                        tags_payload = spec.get("tags")
                        if isinstance(tags_payload, Sequence) and not isinstance(
                            tags_payload, (str, bytes)
                        ):
                            _add_collection_tags(
                                session,
                                collection.id,
                                [str(tag) for tag in tags_payload],
                            )
                        raw_keys = spec.get("paper_keys")
                        keys = (
                            [str(key) for key in raw_keys if str(key)]
                            if isinstance(raw_keys, Sequence)
                            and not isinstance(raw_keys, (str, bytes))
                            and raw_keys
                            else list(effective_keys)
                        )
                        assigned = [key for key in keys if key in saved_by_key]
                        collection_assignments.append((collection, assigned))
                        created_collections[_normalize_collection_name(collection.name)] = (
                            collection
                        )
                    # Attach Zotero item collection names when present.
                    for key in effective_keys:
                        record_obj = records_by_key.get(key)
                        if record_obj is None:
                            continue
                        item_collections = record_obj.fields.get("collections")
                        if not isinstance(item_collections, list):
                            continue
                        for item_collection_name in item_collections:
                            coll_name = str(item_collection_name).strip()
                            if not coll_name:
                                continue
                            norm_name = _normalize_collection_name(coll_name)
                            zotero_collection = created_collections.get(norm_name)
                            if zotero_collection is None:
                                zotero_collection = _resolve_or_create_collection(
                                    session,
                                    collection_id=None,
                                    collection_name=coll_name,
                                    default_name=coll_name,
                                    explicit=False,
                                )
                                created_collections[norm_name] = zotero_collection
                            collection_assignments.append((zotero_collection, [key]))
                else:
                    default_collection = _resolve_or_create_collection(
                        session,
                        collection_id=None,
                        collection_name=None,
                        default_name=default_collection_name,
                        explicit=False,
                    )
                    collection_assignments.append((default_collection, list(effective_keys)))
                    created_collections[_normalize_collection_name(default_collection.name)] = (
                        default_collection
                    )

                # Merge duplicate collection assignments.
                merged_assignments: dict[str, tuple[Collection, list[str]]] = {}
                for collection, keys in collection_assignments:
                    existing = merged_assignments.get(collection.id)
                    if existing is None:
                        merged_assignments[collection.id] = (collection, list(keys))
                    else:
                        existing[1].extend(keys)
                for collection, keys in merged_assignments.values():
                    for key in dict.fromkeys(keys):
                        saved = saved_by_key.get(key)
                        if saved is None:
                            continue
                        CollectionRepository(session).add_paper(collection.id, saved.id)
                    CollectionRepository(session).touch(collection.id)
                session.flush()

                # Apply collection notes and paper notes idempotently.
                primary_collection = (
                    next(iter(merged_assignments.values()))[0]
                    if merged_assignments
                    else explicit_collection
                )
                for note in notes_meta:
                    body = str(note.get("body") or note.get("note") or "").strip()
                    title = str(note.get("title") or "").strip() or None
                    target_kind = str(note.get("target_kind") or "collection").casefold()
                    if target_kind == "collection":
                        collection_target: Collection | None = None
                        if explicit_collection is not None:
                            collection_target = explicit_collection
                        else:
                            target_name = str(
                                note.get("collection_name") or note.get("target_key") or ""
                            ).strip()
                            if target_name:
                                collection_target = created_collections.get(
                                    _normalize_collection_name(target_name)
                                ) or _find_collection_by_name(session, target_name)
                        collection_target = collection_target or primary_collection
                        if collection_target is None:
                            job_warnings.append("note_target_missing:collection")
                            continue
                        _ensure_note(
                            session,
                            target_kind="collection",
                            target_id=collection_target.id,
                            title=title,
                            body=body,
                        )
                    elif target_kind in {"saved_paper", "paper"}:
                        target_key = str(note.get("target_key") or note.get("parent_key") or "")
                        saved = saved_by_key.get(target_key)
                        if saved is None:
                            job_warnings.append(f"note_target_missing:{target_key or 'unknown'}")
                            continue
                        _ensure_note(
                            session,
                            target_kind="saved_paper",
                            target_id=saved.id,
                            title=title,
                            body=body,
                        )

                # Count outcomes and persist the import job.
                counts = {
                    "created": sum(1 for entry in entries if entry.status == "created"),
                    "updated": sum(1 for entry in entries if entry.status == "updated"),
                    "deduplicated": sum(1 for entry in entries if entry.status == "deduplicated"),
                    "conflict": sum(1 for entry in entries if entry.status == "conflict"),
                    "skipped": sum(1 for entry in entries if entry.status == "skipped"),
                    "failed": sum(1 for entry in entries if entry.status == "failed"),
                }
                all_warnings = list(job_warnings)
                for entry in entries:
                    all_warnings.extend(entry.warnings or [])
                all_warnings = list(dict.fromkeys(item for item in all_warnings if item))
                job_status = (
                    "failed"
                    if entries and counts["failed"] == len(entries)
                    else "completed_with_warnings"
                    if all_warnings or counts["conflict"] or counts["skipped"] or counts["failed"]
                    else "completed"
                )
                primary_id = primary_collection.id if primary_collection is not None else None
                job.collection_id = primary_id
                job.status = job_status
                job.total_count = len(entries)
                job.created_count = counts["created"]
                job.updated_count = counts["updated"]
                job.deduplicated_count = counts["deduplicated"]
                job.conflict_count = counts["conflict"]
                job.skipped_count = counts["skipped"]
                job.failed_count = counts["failed"]
                job.warning_count = len(all_warnings)
                job.warnings = all_warnings
                job.provenance = dict(provenance)
                session.flush()
                result = LibraryImportResult(
                    job=_job_summary(job),
                    entries=[_entry_view(entry) for entry in entries],
                    dry_run=dry_run,
                )
                if dry_run:
                    rollback_result = result
                    raise _DryRunRollback()
                return result
        except _DryRunRollback:
            if rollback_result is None:
                raise
            return rollback_result

    def import_pdf_folder(
        self,
        folder: Path | str,
        *,
        collection_id: str | None = None,
        collection_name: str | None = None,
        recursive: bool = True,
        dry_run: bool = False,
    ) -> LibraryImportResult:
        """Import PDF/DOCX/Markdown/text documents from a folder via local ingestion."""
        root = Path(folder)
        if not root.exists() or not root.is_dir():
            raise LibraryConnectorError(
                f"PDF import folder not found: {root}", code="pdf_folder_invalid"
            )
        folder_candidates = [
            item for item in (root.rglob("*") if recursive else root.iterdir()) if item.is_file()
        ]
        files: list[tuple[Path, str]] = []
        warnings: list[str] = []
        for candidate_path in folder_candidates:
            relative_path = candidate_path.relative_to(root)
            if any(part.startswith(".") for part in relative_path.parts):
                continue
            if candidate_path.name.startswith("~$") or candidate_path.name.endswith(".tmp"):
                continue
            try:
                detect_media_type(candidate_path.name)
            except Exception:
                warnings.append(f"unsupported_file:{relative_path.as_posix()}")
                continue
            files.append((candidate_path, relative_path.as_posix()))
        files.sort(key=lambda pair: pair[1])
        if not files:
            raise LibraryConnectorError(
                f"no supported documents found in folder: {root}",
                code="pdf_folder_invalid",
            )
        source_name = root.name or "documents"
        file_manifest: list[dict[str, str]] = []
        file_contents: dict[str, bytes] = {}
        for candidate_path, relative_name in files:
            try:
                content = candidate_path.read_bytes()
            except OSError as exc:
                warnings.append(f"unreadable_file:{relative_name}:{type(exc).__name__}")
                continue
            file_contents[relative_name] = content
            file_manifest.append(
                {"path": relative_name, "sha256": hashlib.sha256(content).hexdigest()}
            )
        if not file_manifest:
            raise LibraryConnectorError(
                f"no readable documents found in folder: {root}", code="pdf_folder_invalid"
            )
        source_sha = sha256_json(file_manifest)
        job_id = str(uuid4())
        now = self._now()
        target_collection_id = collection_id
        created_collection_id: str | None = None
        if not dry_run:
            with session_scope(self._engine) as session:
                collection = _resolve_or_create_collection(
                    session,
                    collection_id=collection_id,
                    collection_name=collection_name,
                    default_name=source_name,
                    explicit=collection_id is not None or collection_name is not None,
                )
                target_collection_id = collection.id
                created_collection_id = collection.id
        settings = get_settings() if self._settings is None else self._settings
        local_service = LocalCorpusService(engine=self._engine, settings=settings)
        entry_rows: list[LibraryImportEntry] = []
        job_warnings = list(warnings)

        for index, item in enumerate(file_manifest):
            relative = item["path"]
            content = file_contents[relative]
            content_sha = item["sha256"]
            source_key = relative
            if dry_run:
                with session_scope(self._engine) as session:
                    existing_job = IngestionRepository(session).find_completed_by_sha(content_sha)
                status = "deduplicated" if existing_job is not None else "created"
                matched_by = "content_hash" if existing_job is not None else None
                warnings_for_entry = ["dry_run"] if existing_job is None else []
                entry_rows.append(
                    LibraryImportEntry(
                        id=str(uuid4()),
                        job_id=job_id,
                        source_index=index,
                        source_key=source_key,
                        raw_sha256=content_sha,
                        raw_entry={"relative_path": relative, "content_sha256": content_sha},
                        parsed_fields={"filename": Path(relative).name, "relative_path": relative},
                        status=status,
                        matched_by=matched_by,
                        reason="dry_run",
                        warnings=warnings_for_entry,
                        created_at=now,
                    )
                )
                continue
            try:
                enqueued_job = local_service.enqueue_upload(Path(relative).name, content)
            except (LocalCorpusError, OSError) as exc:
                job_warnings.append(f"upload_failed:{relative}:{exc}")
                entry_rows.append(
                    LibraryImportEntry(
                        id=str(uuid4()),
                        job_id=job_id,
                        source_index=index,
                        source_key=source_key,
                        raw_sha256=content_sha,
                        raw_entry={"relative_path": relative, "content_sha256": content_sha},
                        parsed_fields={"filename": Path(relative).name, "relative_path": relative},
                        status="failed",
                        reason=str(exc)[:1000],
                        warnings=["upload_failed"],
                        created_at=now,
                    )
                )
                continue
            status = "created"
            matched_by = None
            reason = None
            warnings_for_entry = []
            if enqueued_job.deduplicated:
                status = "deduplicated"
                matched_by = "content_hash"
                ingestion_job_id = enqueued_job.job_id
                document_id = enqueued_job.document_id
            else:
                processed = local_service.process_job(enqueued_job.job_id)
                ingestion_job_id = processed.job_id
                document_id = processed.document_id
                if processed.status != "completed":
                    warnings_for_entry.extend(processed.warnings or [])
                    failed_reason = processed.error or "document processing failed"
                    job_warnings.append(f"processing_failed:{relative}:{failed_reason}")
                    entry_rows.append(
                        LibraryImportEntry(
                            id=str(uuid4()),
                            job_id=job_id,
                            source_index=index,
                            source_key=source_key,
                            raw_sha256=content_sha,
                            raw_entry={
                                "relative_path": relative,
                                "content_sha256": content_sha,
                                "ingestion_job_id": processed.job_id,
                            },
                            parsed_fields={
                                "filename": Path(relative).name,
                                "relative_path": relative,
                            },
                            status="failed",
                            reason=failed_reason[:1000],
                            warnings=sorted(set(warnings_for_entry)) or ["processing_failed"],
                            created_at=now,
                        )
                    )
                    continue
                warnings_for_entry.extend(processed.warnings or [])
            if document_id is None:
                job_warnings.append(f"document_missing:{relative}")
                entry_rows.append(
                    LibraryImportEntry(
                        id=str(uuid4()),
                        job_id=job_id,
                        source_index=index,
                        source_key=source_key,
                        raw_sha256=content_sha,
                        raw_entry={
                            "relative_path": relative,
                            "content_sha256": content_sha,
                            "ingestion_job_id": ingestion_job_id,
                        },
                        parsed_fields={"filename": Path(relative).name, "relative_path": relative},
                        status="failed",
                        reason="document_missing",
                        warnings=["document_missing"],
                        created_at=now,
                    )
                )
                continue
            with session_scope(self._engine) as session:
                paper = session.get(Paper, int(document_id))
                if paper is None:
                    job_warnings.append(f"paper_missing:{relative}")
                    entry_rows.append(
                        LibraryImportEntry(
                            id=str(uuid4()),
                            job_id=job_id,
                            source_index=index,
                            source_key=source_key,
                            raw_sha256=content_sha,
                            raw_entry={
                                "relative_path": relative,
                                "content_sha256": content_sha,
                                "ingestion_job_id": ingestion_job_id,
                            },
                            parsed_fields={
                                "filename": Path(relative).name,
                                "relative_path": relative,
                            },
                            status="failed",
                            reason="paper_missing",
                            warnings=["paper_missing"],
                            created_at=now,
                        )
                    )
                    continue
                # Dedupe against an existing bibliographic paper by DOI/PMID.
                if not enqueued_job.deduplicated:
                    record = LibraryRecord(
                        source_key=source_key,
                        title=paper.title,
                        abstract=paper.abstract,
                        authors=list(paper.authors or []),
                        journal=paper.journal,
                        pub_year=paper.pub_year,
                        doi=normalize_doi(paper.doi),
                        pmid=normalize_pmid(paper.pmid),
                        fields={"relative_path": relative, "filename": Path(relative).name},
                        raw_entry={
                            "relative_path": relative,
                            "content_sha256": content_sha,
                            "ingestion_job_id": ingestion_job_id,
                        },
                        raw_sha256=content_sha,
                    )
                    existing_paper = None
                    existing_matched_by: str | None = None
                    if record.doi:
                        doi_candidates = [
                            paper_candidate
                            for paper_candidate in _find_by_doi(session, record.doi)
                            if int(paper_candidate.id) != int(paper.id)
                        ]
                        if len(doi_candidates) == 1:
                            existing_paper = doi_candidates[0]
                            existing_matched_by = "doi"
                    if existing_paper is None and record.pmid:
                        pmid_candidates = [
                            paper_candidate
                            for paper_candidate in _find_by_pmid(session, record.pmid)
                            if int(paper_candidate.id) != int(paper.id)
                        ]
                        if len(pmid_candidates) == 1:
                            existing_paper = pmid_candidates[0]
                            existing_matched_by = "pmid"
                    if existing_paper is not None:
                        existing_id = int(existing_paper.id)
                        existing_has_sections = session.scalar(
                            select(DocumentSection.id)
                            .where(DocumentSection.document_id == existing_id)
                            .limit(1)
                        )
                        existing_job = IngestionRepository(session).get_completed_by_document_id(
                            existing_id
                        )
                        if existing_has_sections is not None or existing_job is not None:
                            reason = "existing_document_has_content"
                            status = "conflict"
                            warnings_for_entry.append("existing_document_has_content")
                        else:
                            # Move document children from the parsed paper to the matched paper.
                            for model in (
                                DocumentSection,
                                DocumentChunk,
                                DocumentReference,
                                DocumentConcept,
                                DocumentClaim,
                                ClaimEvidence,
                            ):
                                session.execute(
                                    update(model)
                                    .where(model.document_id == int(paper.id))
                                    .values(document_id=existing_id)
                                )
                            session.execute(
                                update(ClaimExtractionCache)
                                .where(ClaimExtractionCache.paper_id == int(paper.id))
                                .values(paper_id=existing_id)
                            )
                            session.execute(
                                update(PaperEmbedding)
                                .where(PaperEmbedding.paper_id == int(paper.id))
                                .values(paper_id=existing_id)
                            )
                            ingestion_job = session.get(IngestionJob, ingestion_job_id)
                            if ingestion_job is not None:
                                ingestion_job.document_id = existing_id
                            _fill_missing_paper_metadata(existing_paper, record)
                            existing_paper.content_hash = compute_content_hash(
                                existing_paper.title, existing_paper.abstract
                            )
                            session.flush()
                            session.delete(paper)
                            session.flush()
                            paper = existing_paper
                            status = "deduplicated"
                            matched_by = existing_matched_by
                            reason = "merged_document_into_existing_paper"
                            if not session.get(PaperBibliographicMetadata, existing_id):
                                _upsert_bibliographic_metadata(
                                    session,
                                    existing_id,
                                    record,
                                    source_format="pdf_folder",
                                    update_existing=True,
                                    now=now,
                                )
                else:
                    record = LibraryRecord(
                        source_key=source_key,
                        title=paper.title,
                        abstract=paper.abstract,
                        authors=list(paper.authors or []),
                        journal=paper.journal,
                        pub_year=paper.pub_year,
                        doi=normalize_doi(paper.doi),
                        pmid=normalize_pmid(paper.pmid),
                        fields={"relative_path": relative, "filename": Path(relative).name},
                        raw_entry={
                            "relative_path": relative,
                            "content_sha256": content_sha,
                            "ingestion_job_id": ingestion_job_id,
                        },
                        raw_sha256=content_sha,
                    )
                target_collection: Collection | None = None
                if target_collection_id is not None:
                    target_collection = session.get(Collection, target_collection_id)
                collection_for_membership = target_collection
                if collection_for_membership is None:
                    collection_for_membership = _resolve_or_create_collection(
                        session,
                        collection_id=None,
                        collection_name=collection_name,
                        default_name=source_name,
                        explicit=False,
                    )
                    target_collection_id = collection_for_membership.id
                saved = _ensure_saved_and_membership(
                    session, collection_for_membership, int(paper.id)
                )
                if status == "created":
                    _upsert_bibliographic_metadata(
                        session,
                        int(paper.id),
                        record,
                        source_format="pdf_folder",
                        update_existing=True,
                        now=now,
                    )
                entry_rows.append(
                    LibraryImportEntry(
                        id=str(uuid4()),
                        job_id=job_id,
                        source_index=index,
                        source_key=source_key,
                        raw_sha256=content_sha,
                        raw_entry={
                            "relative_path": relative,
                            "content_sha256": content_sha,
                            "ingestion_job_id": ingestion_job_id,
                        },
                        parsed_fields=_parsed_fields(record),
                        status=status,
                        paper_id=int(paper.id),
                        saved_paper_id=saved.id,
                        matched_by=matched_by,
                        reason=reason,
                        warnings=sorted(set(warnings_for_entry)),
                        created_at=now,
                    )
                )
        if not dry_run and entry_rows:
            with session_scope(self._engine) as session:
                counts = {
                    "created": sum(1 for row in entry_rows if row.status == "created"),
                    "updated": sum(1 for row in entry_rows if row.status == "updated"),
                    "deduplicated": sum(1 for row in entry_rows if row.status == "deduplicated"),
                    "conflict": sum(1 for row in entry_rows if row.status == "conflict"),
                    "skipped": sum(1 for row in entry_rows if row.status == "skipped"),
                    "failed": sum(1 for row in entry_rows if row.status == "failed"),
                }
                all_warnings = list(dict.fromkeys(job_warnings))
                job_status = (
                    "failed"
                    if entry_rows and counts["failed"] == len(entry_rows)
                    else "completed_with_warnings"
                    if all_warnings or counts["conflict"] or counts["skipped"] or counts["failed"]
                    else "completed"
                )
                job = LibraryImportJob(
                    id=job_id,
                    source_format="pdf_folder",
                    source_name=source_name,
                    source_sha256=source_sha,
                    collection_id=target_collection_id,
                    status=job_status,
                    total_count=len(entry_rows),
                    created_count=counts["created"],
                    updated_count=counts["updated"],
                    deduplicated_count=counts["deduplicated"],
                    conflict_count=counts["conflict"],
                    skipped_count=counts["skipped"],
                    failed_count=counts["failed"],
                    warning_count=len(all_warnings),
                    warnings=all_warnings,
                    provenance={
                        "parser_version": LIBRARY_CONNECTOR_PARSER_VERSION,
                        "recursive": recursive,
                        "dry_run": dry_run,
                        "file_count": len(file_manifest),
                    },
                    created_at=now,
                )
                session.add(job)
                session.flush()
                for row in entry_rows:
                    session.add(row)
                session.flush()
                return LibraryImportResult(
                    job=_job_summary(job),
                    entries=[_entry_view(row) for row in entry_rows],
                    dry_run=False,
                )
        counts = {
            "created": sum(1 for row in entry_rows if row.status == "created"),
            "updated": sum(1 for row in entry_rows if row.status == "updated"),
            "deduplicated": sum(1 for row in entry_rows if row.status == "deduplicated"),
            "conflict": sum(1 for row in entry_rows if row.status == "conflict"),
            "skipped": sum(1 for row in entry_rows if row.status == "skipped"),
            "failed": sum(1 for row in entry_rows if row.status == "failed"),
        }
        all_warnings = list(dict.fromkeys(job_warnings))
        job_status = (
            "failed"
            if entry_rows and counts["failed"] == len(entry_rows)
            else "completed_with_warnings"
            if all_warnings or counts["conflict"] or counts["skipped"] or counts["failed"]
            else "completed"
        )
        dry_run_job = LibraryImportJobSummary(
            id=job_id,
            source_format="pdf_folder",
            source_name=source_name,
            source_sha256=source_sha,
            collection_id=created_collection_id if dry_run else target_collection_id,
            status=job_status,
            total_count=len(entry_rows),
            created_count=counts["created"],
            updated_count=counts["updated"],
            deduplicated_count=counts["deduplicated"],
            conflict_count=counts["conflict"],
            skipped_count=counts["skipped"],
            failed_count=counts["failed"],
            warning_count=len(all_warnings),
            warnings=all_warnings,
            provenance={
                "parser_version": LIBRARY_CONNECTOR_PARSER_VERSION,
                "recursive": recursive,
                "dry_run": dry_run,
                "file_count": len(file_manifest),
            },
            created_at=now.isoformat(),
        )
        return LibraryImportResult(
            job=dry_run_job,
            entries=[_entry_view(row) for row in entry_rows],
            dry_run=dry_run,
        )

    def export_collection(
        self,
        collection_id: str,
        *,
        format: str = "bibtex",
        output_path: Path | str,
        include_sidecar: bool = True,
        include_notes: bool = True,
    ) -> LibraryExportResult:
        """Export one collection as BibTeX, RIS, or Zotero JSON."""
        normalized_format = format.strip().casefold()
        if normalized_format not in {"bibtex", "ris", "zotero"}:
            raise LibraryConnectorError(
                f"unsupported library export format: {format}",
                code="unsupported_library_format",
            )
        now = self._now()
        del now
        with session_scope(self._engine) as session:
            repo = CollectionRepository(session)
            collection = repo.require(collection_id)
            rows = repo.list_paper_rows(collection_id)
            tag_repo = TagRepository(session)
            note_repo = NoteRepository(session)
            records: list[LibraryRecord] = []
            used_keys: set[str] = set()
            notes_payload: list[dict[str, Any]] = []
            warnings: list[str] = []
            for _, saved, paper in rows:
                metadata = session.get(PaperBibliographicMetadata, int(paper.id))
                key = self._citation_key(paper, metadata, used_keys)
                used_keys.add(key.casefold())
                paper_tags = [tag.name for tag in tag_repo.list_saved_paper_tags(saved.id)]
                fields = dict(metadata.fields or {}) if metadata is not None else {}
                fields["collections"] = [collection.name]
                if include_notes:
                    paper_notes = note_repo.list_for_target("saved_paper", saved.id)
                    if paper_notes:
                        note_text = "\n\n".join(
                            note.body.strip() for note in paper_notes if note.body.strip()
                        )
                        existing_note = fields.get("note")
                        fields["note"] = (
                            f"{existing_note}\n\n{note_text}".strip()
                            if existing_note
                            else note_text
                        )
                        for note in paper_notes:
                            notes_payload.append(
                                {
                                    "target_kind": "saved_paper",
                                    "target_key": key,
                                    "title": note.title,
                                    "body": note.body,
                                }
                            )
                record = LibraryRecord(
                    source_key=key,
                    entry_type=self._entry_type(paper, metadata),
                    title=paper.title,
                    abstract=paper.abstract,
                    authors=list(paper.authors or []),
                    journal=paper.journal,
                    pub_year=paper.pub_year,
                    doi=normalize_doi(paper.doi) or paper.doi,
                    pmid=normalize_pmid(paper.pmid) or paper.pmid,
                    keywords=paper_tags,
                    url=str(fields.get("url")) if fields.get("url") else None,
                    fields=fields,
                )
                records.append(record)
            collection_spec: dict[str, Any] = {
                "name": collection.name,
                "kind": collection.kind.value,
                "description": collection.description,
                "tags": [tag.name for tag in tag_repo.list_collection_tags(collection.id)],
                "paper_keys": [record.source_key for record in records],
            }
            if include_notes:
                for note in note_repo.list_for_target("collection", collection.id):
                    notes_payload.append(
                        {
                            "target_kind": "collection",
                            "collection_name": collection.name,
                            "title": note.title,
                            "body": note.body,
                        }
                    )
        if normalized_format == "bibtex":
            rendered = render_bibtex(records)
        elif normalized_format == "ris":
            rendered = render_ris(records)
        else:
            rendered = render_zotero(
                records,
                collections=[collection_spec],
                notes=notes_payload,
            )
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = output.with_name(f".{output.name}.tmp")
        try:
            temp.write_text(rendered, encoding="utf-8")
            os.replace(temp, output)
            os.chmod(output, 0o600)
        finally:
            if temp.exists():
                temp.unlink()
        sidecar_file: Path | None = None
        sidecar_sha: str | None = None
        if normalized_format in {"bibtex", "ris"} and include_sidecar:
            sidecar_file = sidecar_path_for(output)
            sidecar_text = render_sidecar(
                format=normalized_format,
                collections=[collection_spec],
                notes=notes_payload,
            )
            temp_sidecar = sidecar_file.with_name(f".{sidecar_file.name}.tmp")
            try:
                temp_sidecar.write_text(sidecar_text, encoding="utf-8")
                os.replace(temp_sidecar, sidecar_file)
                os.chmod(sidecar_file, 0o600)
            finally:
                if temp_sidecar.exists():
                    temp_sidecar.unlink()
            sidecar_sha = sha256_text(sidecar_text)
        return LibraryExportResult(
            output_path=str(output),
            format=normalized_format,
            collection_id=collection_id,
            entry_count=len(records),
            sidecar_path=str(sidecar_file) if sidecar_file is not None else None,
            sidecar_sha256=sidecar_sha,
            warnings=warnings,
        )

    @staticmethod
    def _citation_key(
        paper: Paper,
        metadata: PaperBibliographicMetadata | None,
        used_keys: set[str],
    ) -> str:
        def _unique(base: str) -> str:
            sanitized = _SAFE_KEY_RE.sub("-", base).strip("-") or f"synapse-{paper.id}"
            candidate = sanitized
            suffix = 2
            while candidate.casefold() in used_keys:
                candidate = f"{sanitized}-{suffix}"
                suffix += 1
            return candidate

        if metadata is not None and metadata.source_key:
            safe = _SAFE_KEY_RE.sub("-", metadata.source_key.strip()).strip("-")
            if safe:
                return _unique(safe)
        authors = list(paper.authors or [])
        author_part = "anon"
        if authors:
            first = authors[0]
            last = first.split(",")[0] if "," in first else first.split()[-1]
            author_part = last or "anon"
        year_part = str(paper.pub_year) if paper.pub_year is not None else "nd"
        title_words = re.findall(r"[A-Za-z0-9]+", paper.title or "")
        title_part = title_words[0] if title_words else "untitled"
        digest = sha256_text(
            f"{paper.title}|{paper.doi or ''}|{paper.pmid or ''}|{paper.source_id}"
        )[:6]
        return _unique(f"{author_part}{year_part}{title_part}-{digest}")

    @staticmethod
    def _entry_type(paper: Paper, metadata: PaperBibliographicMetadata | None) -> str:
        if metadata is not None and metadata.fields:
            zotero_type = metadata.fields.get("zotero_item_type")
            if isinstance(zotero_type, str) and zotero_type:
                return zotero_type
            ris_type = metadata.fields.get("ris_type")
            if isinstance(ris_type, str) and ris_type:
                mapping = {
                    "JOUR": "article",
                    "BOOK": "book",
                    "CHAP": "booksection",
                    "CONF": "inproceedings",
                    "THES": "thesis",
                    "RPRT": "report",
                }
                return mapping.get(ris_type.upper(), "article")
        if paper.journal:
            return "article"
        return "article"

    def list_import_jobs(self, *, limit: int = 100) -> list[LibraryImportJobSummary]:
        with session_scope(self._engine) as session:
            rows = list(
                session.scalars(
                    select(LibraryImportJob)
                    .order_by(LibraryImportJob.created_at.desc(), LibraryImportJob.id.desc())
                    .limit(max(1, min(int(limit), 500)))
                )
            )
            return [_job_summary(row) for row in rows]

    def get_import_job(self, job_id: str) -> LibraryImportResult:
        with session_scope(self._engine) as session:
            job = session.get(LibraryImportJob, job_id)
            if job is None:
                raise LibraryConnectorError(
                    f"library import job not found: {job_id}",
                    code="not_found",
                )
            entries = list(
                session.scalars(
                    select(LibraryImportEntry)
                    .where(LibraryImportEntry.job_id == job_id)
                    .order_by(LibraryImportEntry.source_index, LibraryImportEntry.id)
                )
            )
            return LibraryImportResult(
                job=_job_summary(job),
                entries=[_entry_view(entry) for entry in entries],
                dry_run=False,
            )


def create_library_connector_service(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
) -> LibraryConnectorService:
    """Create a library connector service backed by the configured database."""
    if engine is not None:
        return LibraryConnectorService(engine=engine, settings=settings)
    resolved = settings or get_settings()
    ensure_runtime_dirs(resolved)
    run_migrations(resolved.db.url)
    return LibraryConnectorService(engine=create_db_engine(resolved.db.url), settings=resolved)


__all__ = [
    "LibraryConnectorError",
    "LibraryConnectorService",
    "LibraryExportResult",
    "LibraryImportEntryView",
    "LibraryImportJobSummary",
    "LibraryImportResult",
    "create_library_connector_service",
]
