"""Application service for study design/quality metadata extraction and views."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from synapse.clients.llm import LLMClient, LLMError
from synapse.config import Settings, ensure_runtime_dirs, get_settings
from synapse.core.claims import build_knowledge_batches
from synapse.core.study_metadata import (
    STUDY_FIELD_NAMES,
    STUDY_METADATA_PROMPT_VERSION,
    STUDY_METADATA_SCHEMA_VERSION,
    StoredStudyField,
    StoredStudyMetadata,
    StudyFieldExtraction,
    StudyMetadataDraft,
    StudyMetadataError,
    aggregate_study_metadata,
    extract_study_metadata_patterns,
    metadata_fallback_value,
    normalize_study_value,
    study_metadata_cache_key,
    study_metadata_extraction_messages,
    verify_study_metadata,
)
from synapse.db.base import utcnow
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import DocumentChunk as DocumentChunkRow
from synapse.db.models import (
    IngestionJob,
    LibraryImportEntry,
    Paper,
    PaperBibliographicMetadata,
    StudyMetadataEvidence,
    StudyMetadataField,
    StudyMetadataRecord,
)
from synapse.db.repositories import PaperRepository
from synapse.domains.base import DocumentChunk, DomainProfile
from synapse.domains.registry import resolve_domain_profile

StudyFieldStateValue = Literal["reported", "unknown", "not_reported", "conflict"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StudyMetadataEvidenceView(_StrictModel):
    id: str
    document_id: int | None = None
    chunk_index: int
    section_index: int | None = None
    page: int | None = None
    quote: str
    quote_hash: str
    start_char: int | None = None
    end_char: int | None = None
    document_start_offset: int | None = None
    document_end_offset: int | None = None
    verification_method: str = "exact"
    verified: bool = True
    role: str = "primary"


class StudyMetadataFieldView(_StrictModel):
    id: str
    field_name: str
    state: StudyFieldStateValue
    value_text: str | None = None
    value_json: Any | None = None
    confidence: float = 0.0
    source_kind: str = "llm"
    conflict_candidates: list[dict[str, Any]] = Field(default_factory=list)
    evidence: list[StudyMetadataEvidenceView] = Field(default_factory=list)


class StudyMetadataView(_StrictModel):
    id: str | None = None
    paper_id: int
    source_kind: str = "none"
    domain_profile: str
    domain_profile_version: str
    schema_version: str = STUDY_METADATA_SCHEMA_VERSION
    prompt_template_version: str = STUDY_METADATA_PROMPT_VERSION
    content_hash: str | None = None
    cache_key: str | None = None
    status: str = "unknown"
    field_count: int = 0
    grounded_field_count: int = 0
    rejected_count: int = 0
    conflict_count: int = 0
    unknown_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    fields: list[StudyMetadataFieldView] = Field(default_factory=list)
    cached: bool = False
    created_at: str | None = None
    updated_at: str | None = None


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _evidence_views(
    session: Session, field_ids: Sequence[str]
) -> dict[str, list[StudyMetadataEvidenceView]]:
    if not field_ids:
        return {}
    rows = list(
        session.scalars(
            select(StudyMetadataEvidence)
            .where(StudyMetadataEvidence.field_id.in_(list(field_ids)))
            .order_by(
                StudyMetadataEvidence.field_id,
                StudyMetadataEvidence.chunk_index,
                StudyMetadataEvidence.quote_hash,
                StudyMetadataEvidence.id,
            )
        )
    )
    grouped: dict[str, list[StudyMetadataEvidenceView]] = {}
    for row in rows:
        grouped.setdefault(row.field_id, []).append(
            StudyMetadataEvidenceView(
                id=row.id,
                document_id=row.document_id,
                chunk_index=row.chunk_index,
                section_index=row.section_index,
                page=row.page,
                quote=row.quote,
                quote_hash=row.quote_hash,
                start_char=row.start_char,
                end_char=row.end_char,
                document_start_offset=row.document_start_offset,
                document_end_offset=row.document_end_offset,
                verification_method=row.verification_method,
                verified=row.verified,
                role=row.role,
            )
        )
    return grouped


def _record_view(session: Session, record: StudyMetadataRecord) -> StudyMetadataView:
    fields = list(
        session.scalars(
            select(StudyMetadataField)
            .where(StudyMetadataField.record_id == record.id)
            .order_by(StudyMetadataField.field_name)
        )
    )
    evidence_by_field = _evidence_views(session, [field.id for field in fields])
    field_views = [
        StudyMetadataFieldView(
            id=field.id,
            field_name=field.field_name,
            state=field.state,  # type: ignore[arg-type]
            value_text=field.value_text,
            value_json=field.value_json,
            confidence=float(field.confidence),
            source_kind=field.source_kind,
            conflict_candidates=[dict(item) for item in (field.conflict_candidates or [])],
            evidence=evidence_by_field.get(field.id, []),
        )
        for field in fields
    ]
    return StudyMetadataView(
        id=record.id,
        paper_id=int(record.paper_id),
        source_kind=record.source_kind,
        domain_profile=record.domain_profile,
        domain_profile_version=record.domain_profile_version,
        schema_version=record.schema_version,
        prompt_template_version=record.prompt_template_version,
        content_hash=record.content_hash,
        cache_key=record.cache_key,
        status=record.status,
        field_count=record.field_count,
        grounded_field_count=record.grounded_field_count,
        rejected_count=record.rejected_count,
        conflict_count=record.conflict_count,
        unknown_count=record.unknown_count,
        warnings=list(record.warnings or []),
        fields=field_views,
        cached=False,
        created_at=_iso(record.created_at),
        updated_at=_iso(record.updated_at),
    )


def _empty_unknown_view(paper_id: int, profile: DomainProfile) -> StudyMetadataView:
    return StudyMetadataView(
        paper_id=paper_id,
        source_kind="none",
        domain_profile=profile.name,
        domain_profile_version=profile.version,
        fields=[
            StudyMetadataFieldView(
                id=f"unknown:{name}",
                field_name=name,
                state="not_reported",
                source_kind="none",
                confidence=0.0,
            )
            for name in STUDY_FIELD_NAMES
            if name in set(profile.study_metadata.allowed_fields)
        ],
        field_count=len(profile.study_metadata.allowed_fields),
        unknown_count=len(profile.study_metadata.allowed_fields),
    )


class StudyMetadataService:
    """Grounded study metadata extraction, caching, and inspection service."""

    def __init__(
        self,
        *,
        engine: Engine,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._engine = engine
        self._settings = settings
        self._llm = llm
        self._clock = clock

    def close(self) -> None:
        self._engine.dispose()

    def _now(self) -> datetime:
        value = self._clock() if self._clock is not None else utcnow()
        if value.tzinfo is None:
            raise ValueError("study metadata clock must return timezone-aware datetimes")
        return value.astimezone(UTC)

    def _get_llm(self) -> LLMClient:
        if self._llm is None:
            if self._settings is None:
                raise StudyMetadataError(
                    "study metadata LLM extraction requires settings/LLM client",
                    code="study_metadata_extraction_failed",
                )
            self._llm = LLMClient(settings=self._settings.llm, engine=self._engine)
        return self._llm

    def _chunks_for_paper(
        self,
        session: Session,
        paper: Paper,
    ) -> tuple[list[DocumentChunk], list[str]]:
        rows = list(
            session.scalars(
                select(DocumentChunkRow)
                .where(DocumentChunkRow.document_id == int(paper.id))
                .order_by(DocumentChunkRow.chunk_index)
            )
        )
        chunks = [
            DocumentChunk(
                chunk_index=int(row.chunk_index),
                section_index=row.section_index,
                text=row.text,
                start_offset=row.start_offset,
                end_offset=row.end_offset,
                page=row.page,
            )
            for row in rows
        ]
        warnings: list[str] = []
        if not chunks and paper.abstract and paper.abstract.strip():
            chunks = [
                DocumentChunk(
                    chunk_index=0,
                    text=paper.abstract.strip(),
                )
            ]
            warnings.append("abstract_fallback_chunk")
        return chunks, warnings

    def _metadata_fallback_candidates(
        self,
        session: Session,
        paper: Paper,
    ) -> list[tuple[str, Any]]:
        metadata: dict[str, Any] = {}
        bib = session.get(PaperBibliographicMetadata, int(paper.id))
        if bib is not None and isinstance(bib.fields, Mapping):
            metadata.update(bib.fields)
            if bib.source_key:
                metadata.setdefault("entry_type", bib.source_key)
        if not metadata:
            entries = list(
                session.scalars(
                    select(LibraryImportEntry)
                    .where(LibraryImportEntry.paper_id == int(paper.id))
                    .order_by(LibraryImportEntry.created_at.desc(), LibraryImportEntry.id)
                    .limit(5)
                )
            )
            for entry in entries:
                if isinstance(entry.parsed_fields, Mapping):
                    metadata.update(entry.parsed_fields)
                    break
        return metadata.items()  # type: ignore[return-value]

    def _metadata_publication_type(self, session: Session, paper: Paper) -> str | None:
        metadata: dict[str, Any] = {}
        bib = session.get(PaperBibliographicMetadata, int(paper.id))
        if bib is not None and isinstance(bib.fields, Mapping):
            metadata.update(bib.fields)
        job = session.scalar(
            select(IngestionJob)
            .where(IngestionJob.document_id == int(paper.id))
            .order_by(IngestionJob.created_at.desc(), IngestionJob.id)
            .limit(1)
        )
        if job is not None and isinstance(job.parsed_metadata, Mapping):
            metadata.update(job.parsed_metadata)
        if not metadata:
            entries = list(
                session.scalars(
                    select(LibraryImportEntry)
                    .where(LibraryImportEntry.paper_id == int(paper.id))
                    .order_by(LibraryImportEntry.created_at.desc(), LibraryImportEntry.id)
                    .limit(5)
                )
            )
            for entry in entries:
                if isinstance(entry.parsed_fields, Mapping):
                    metadata.update(entry.parsed_fields)
                    break
        return metadata_fallback_value(metadata)

    def _apply_metadata_fallback(
        self,
        session: Session,
        paper: Paper,
        profile: DomainProfile,
        stored: StoredStudyMetadata,
    ) -> StoredStudyMetadata:
        if "publication_type" not in set(profile.study_metadata.allowed_fields):
            return stored
        current = next(
            (field for field in stored.fields if field.field_name == "publication_type"),
            None,
        )
        if current is not None and current.state == "reported":
            return stored
        fallback = self._metadata_publication_type(session, paper)
        if not fallback:
            return stored
        value_text, value_json, warning = normalize_study_value(
            "publication_type",
            fallback,
            profile=profile,
        )
        if warning is not None or value_text is None:
            return stored
        replacement = StoredStudyField(
            field_name="publication_type",
            state="reported",
            value_text=value_text,
            value_json=value_json,
            confidence=0.5,
            source_kind="metadata_fallback",
            evidence=[],
        )
        fields = [
            replacement if field.field_name == "publication_type" else field
            for field in stored.fields
        ]
        unknown_count = sum(1 for field in fields if field.state in {"unknown", "not_reported"})
        grounded_count = sum(1 for field in fields if field.state in {"reported", "conflict"})
        status = (
            "partial"
            if stored.conflict_count or unknown_count
            else "extracted"
            if grounded_count
            else "unknown"
        )
        return stored.model_copy(
            update={
                "fields": fields,
                "source_kind": (
                    stored.source_kind
                    if stored.source_kind != "pattern_fallback"
                    else "pattern_fallback"
                ),
                "status": status,
                "grounded_field_count": grounded_count,
                "unknown_count": unknown_count,
            }
        )

    def _persist(
        self,
        session: Session,
        paper_id: int,
        *,
        profile: DomainProfile,
        cache_key: str,
        content_hash: str,
        stored: StoredStudyMetadata,
        existing: StudyMetadataRecord | None,
        now: datetime,
    ) -> StudyMetadataRecord:
        if existing is not None:
            existing_row = session.get(StudyMetadataRecord, existing.id)
            if existing_row is not None:
                session.delete(existing_row)
                session.flush()
        record = StudyMetadataRecord(
            id=str(uuid4()),
            paper_id=paper_id,
            source_kind=stored.source_kind,
            domain_profile=profile.name,
            domain_profile_version=profile.version,
            schema_version=STUDY_METADATA_SCHEMA_VERSION,
            prompt_template_version=STUDY_METADATA_PROMPT_VERSION,
            content_hash=content_hash,
            cache_key=cache_key,
            status=stored.status,
            field_count=len(stored.fields),
            grounded_field_count=stored.grounded_field_count,
            rejected_count=stored.rejected_count,
            conflict_count=stored.conflict_count,
            unknown_count=stored.unknown_count,
            warnings=list(stored.warnings),
            created_at=now,
            updated_at=now,
        )
        session.add(record)
        session.flush()
        field_ids: dict[str, str] = {}
        for field in stored.fields:
            field_id = str(uuid4())
            field_ids[field.field_name] = field_id
            session.add(
                StudyMetadataField(
                    id=field_id,
                    record_id=record.id,
                    field_name=field.field_name,
                    state=field.state,
                    value_text=field.value_text,
                    value_json=field.value_json,
                    confidence=float(field.confidence),
                    source_kind=field.source_kind,
                    conflict_candidates=list(field.conflict_candidates),
                    created_at=now,
                )
            )
        session.flush()
        for field in stored.fields:
            field_id = field_ids[field.field_name]
            for index, span in enumerate(field.evidence):
                role = (
                    "conflict"
                    if field.state == "conflict"
                    else "primary"
                    if index == 0
                    else "supporting"
                )
                session.add(
                    StudyMetadataEvidence(
                        id=str(uuid4()),
                        field_id=field_id,
                        document_id=span.document_id or paper_id,
                        chunk_index=int(span.chunk_index),
                        section_index=span.section_index,
                        page=span.page,
                        quote=span.quote,
                        quote_hash=span.quote_hash,
                        start_char=span.start_char,
                        end_char=span.end_char,
                        document_start_offset=span.document_start_offset,
                        document_end_offset=span.document_end_offset,
                        verification_method=span.verification_method,
                        verified=bool(span.verified),
                        role=role,
                        created_at=now,
                    )
                )
        session.flush()
        return record

    def extract_paper_metadata(
        self,
        paper_id: int,
        *,
        domain_profile: str = "biomedical",
        fallback_only: bool = True,
        force: bool = False,
    ) -> StudyMetadataView:
        """Extract/cached study metadata for one paper or uploaded document."""
        with session_scope(self._engine) as session:
            profile = resolve_domain_profile(domain_profile)
            paper = PaperRepository(session).get(paper_id)
            if paper is None:
                raise StudyMetadataError(f"paper not found: {paper_id}", code="paper_not_found")
            chunks, source_warnings = self._chunks_for_paper(session, paper)
            if not profile.study_metadata.enabled:
                stored = aggregate_study_metadata(
                    paper_id,
                    [],
                    profile=profile,
                    source_kind="pattern_fallback",
                    warnings=[*source_warnings, "study_metadata_disabled_by_profile"],
                )
                now = self._now()
                cache_key = study_metadata_cache_key(
                    paper_id=paper_id,
                    content_hash=paper.content_hash,
                    profile_name=profile.name,
                    profile_version=profile.version,
                    constraints={"fallback_only": True, "disabled": True},
                )
                existing = session.scalar(
                    select(StudyMetadataRecord).where(
                        StudyMetadataRecord.paper_id == paper_id,
                        StudyMetadataRecord.domain_profile == profile.name,
                        StudyMetadataRecord.schema_version == STUDY_METADATA_SCHEMA_VERSION,
                        StudyMetadataRecord.cache_key == cache_key,
                    )
                )
                record = self._persist(
                    session,
                    paper_id,
                    profile=profile,
                    cache_key=cache_key,
                    content_hash=paper.content_hash,
                    stored=stored,
                    existing=existing,
                    now=now,
                )
                return _record_view(session, record)
            cache_key = study_metadata_cache_key(
                paper_id=paper_id,
                content_hash=paper.content_hash,
                profile_name=profile.name,
                profile_version=profile.version,
                constraints={
                    "fallback_only": fallback_only,
                    "max_fields": profile.study_metadata.max_fields_per_document,
                    "batch_chars": profile.study_metadata.batch_chars,
                    "batch_chunks": profile.study_metadata.batch_chunks,
                },
            )
            existing = session.scalar(
                select(StudyMetadataRecord).where(
                    StudyMetadataRecord.paper_id == paper_id,
                    StudyMetadataRecord.domain_profile == profile.name,
                    StudyMetadataRecord.schema_version == STUDY_METADATA_SCHEMA_VERSION,
                    StudyMetadataRecord.cache_key == cache_key,
                )
            )
            if existing is not None and not force:
                view = _record_view(session, existing)
                return view.model_copy(update={"cached": True})
            content_hash = paper.content_hash
            title = paper.title

        warnings = list(source_warnings)
        extracted: list[StudyFieldExtraction] = []
        used_fallback = fallback_only
        if not fallback_only:
            llm = self._get_llm()
            batches, batch_warnings = build_knowledge_batches(
                chunks,
                batch_chars=profile.study_metadata.batch_chars,
                batch_chunks=profile.study_metadata.batch_chunks,
                max_batches=profile.study_metadata.max_batches_per_document,
            )
            warnings.extend(batch_warnings)
            for batch in batches:
                messages = study_metadata_extraction_messages(
                    profile,
                    document_title=title,
                    chunks=batch,
                )
                try:
                    response = llm.complete_structured(
                        response_model=StudyMetadataDraft,
                        messages=messages,
                        run_id=None,
                        stage="study_metadata_extraction",
                        prompt_template_version=STUDY_METADATA_PROMPT_VERSION,
                    )
                except LLMError as exc:
                    raise StudyMetadataError(
                        f"study metadata extraction failed for paper {paper_id}: {exc}",
                        code="study_metadata_extraction_failed",
                    ) from exc
                chunks_by_index = {chunk.chunk_index: chunk for chunk in batch}
                batch_fields, verify_warnings = verify_study_metadata(
                    response.output.fields,
                    chunks_by_index,
                    profile=profile,
                    document_id=paper_id,
                )
                extracted.extend(batch_fields)
                warnings.extend(verify_warnings)
            source_kind = "llm"
        else:
            source_kind = "pattern_fallback"
        if not extracted:
            pattern_fields, pattern_warnings = extract_study_metadata_patterns(
                chunks,
                profile=profile,
                document_id=paper_id,
            )
            if not fallback_only and pattern_fields:
                warnings.append("fallback_after_empty_llm")
                used_fallback = True
                source_kind = "pattern_fallback"
            extracted.extend(pattern_fields)
            warnings.extend(pattern_warnings)
            if fallback_only or not extracted:
                source_kind = "pattern_fallback"
                used_fallback = True
        max_fields = profile.study_metadata.max_fields_per_document
        if len(extracted) > max_fields:
            warnings.append(f"study_fields_truncated:{len(extracted)}->{max_fields}")
            extracted = extracted[:max_fields]
        stored = aggregate_study_metadata(
            paper_id,
            extracted,
            profile=profile,
            source_kind=source_kind,
            warnings=warnings,
        )
        with session_scope(self._engine) as session:
            paper = PaperRepository(session).get(paper_id)
            if paper is None:
                raise StudyMetadataError(f"paper not found: {paper_id}", code="paper_not_found")
            stored = self._apply_metadata_fallback(session, paper, profile, stored)
            if used_fallback and stored.grounded_field_count and stored.source_kind == "llm":
                stored = stored.model_copy(update={"source_kind": "pattern_fallback"})
            now = self._now()
            record = self._persist(
                session,
                paper_id,
                profile=profile,
                cache_key=cache_key,
                content_hash=content_hash,
                stored=stored,
                existing=existing,
                now=now,
            )
            return _record_view(session, record)

    def extract_document_study_metadata(
        self,
        document_id: int,
        *,
        domain_profile: str = "engineering",
        fallback_only: bool = True,
        force: bool = False,
    ) -> StudyMetadataView:
        return self.extract_paper_metadata(
            document_id,
            domain_profile=domain_profile,
            fallback_only=fallback_only,
            force=force,
        )

    def get_paper_metadata(
        self,
        paper_id: int,
        *,
        domain_profile: str | None = None,
    ) -> StudyMetadataView:
        with session_scope(self._engine) as session:
            paper = PaperRepository(session).get(paper_id)
            if paper is None:
                raise StudyMetadataError(
                    f"paper not found: {paper_id}", code="study_metadata_not_found"
                )
            stmt = select(StudyMetadataRecord).where(StudyMetadataRecord.paper_id == paper_id)
            if domain_profile is not None:
                stmt = stmt.where(StudyMetadataRecord.domain_profile == domain_profile)
            record = session.scalar(
                stmt.order_by(
                    StudyMetadataRecord.created_at.desc(),
                    StudyMetadataRecord.id.desc(),
                ).limit(1)
            )
            if record is not None:
                return _record_view(session, record)
            profile = resolve_domain_profile(domain_profile or "biomedical")
            return _empty_unknown_view(paper_id, profile)

    def list_metadata(
        self,
        *,
        state: str | None = None,
        field_name: str | None = None,
        limit: int = 100,
    ) -> list[StudyMetadataView]:
        if state is not None and state not in {"reported", "unknown", "not_reported", "conflict"}:
            raise StudyMetadataError(f"invalid study field state: {state}", code="invalid_argument")
        if field_name is not None and field_name not in set(STUDY_FIELD_NAMES):
            raise StudyMetadataError(
                f"invalid study field name: {field_name}", code="invalid_argument"
            )
        with session_scope(self._engine) as session:
            records = list(
                session.scalars(
                    select(StudyMetadataRecord)
                    .order_by(
                        StudyMetadataRecord.created_at.desc(),
                        StudyMetadataRecord.id.desc(),
                    )
                    .limit(max(1, min(int(limit), 500)))
                )
            )
            views: list[StudyMetadataView] = []
            for record in records:
                view = _record_view(session, record)
                if state is not None and not any(field.state == state for field in view.fields):
                    continue
                if field_name is not None and not any(
                    field.field_name == field_name for field in view.fields
                ):
                    continue
                views.append(view)
            return views


def create_study_metadata_service(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
) -> StudyMetadataService:
    if engine is not None:
        return StudyMetadataService(engine=engine, settings=settings)
    resolved = settings or get_settings()
    ensure_runtime_dirs(resolved)
    run_migrations(resolved.db.url)
    return StudyMetadataService(
        engine=create_db_engine(resolved.db.url),
        settings=resolved,
    )


__all__ = [
    "StudyMetadataError",
    "StudyMetadataEvidenceView",
    "StudyMetadataFieldView",
    "StudyMetadataService",
    "StudyMetadataView",
    "create_study_metadata_service",
]
