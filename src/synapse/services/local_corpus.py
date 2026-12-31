"""Application service for local-corpus ingestion, extraction, and discovery."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from synapse.clients.llm import LLMClient, LLMError
from synapse.config import Settings, ensure_runtime_dirs, get_settings
from synapse.core.audit import (
    AUDIT_BUNDLE_FILENAME,
    build_local_audit_bundle_from_db,
    persist_local_audit_metadata,
    verify_audit_bundle_file,
    write_audit_bundle,
)
from synapse.core.claims import (
    CLAIM_SCHEMA_VERSION,
    build_knowledge_batches,
    rejected_count_from_warnings,
    rejection_code_counts,
    warning_code_counts,
)
from synapse.core.corpus_scope import (
    CollectionScopeSnapshot,
    collection_scope_from_mapping,
)
from synapse.core.diff import DiffQuery, DiffReport
from synapse.core.embeddings import CachedEmbeddingService, create_embedding_service
from synapse.core.ingestion import (
    IngestionError,
    OcrFn,
    detect_media_type,
    parse_upload,
)
from synapse.core.local_corpus import (
    LOCAL_KNOWLEDGE_PROMPT_VERSION,
    LOCAL_SYNTHESIS_PROMPT_VERSION,
    LocalDiscoveryDraft,
    LocalDiscoveryError,
    LocalDiscoveryReport,
    LocalSourceDocument,
    aggregate_document_knowledge,
    build_document_semantic_edges,
    build_local_graph,
    find_local_bridge_paths,
    knowledge_extraction_messages,
    normalize_entity_name,
    relevant_concepts_and_bridges,
    render_local_report_markdown,
    retrieve_chunks_hybrid,
    synthesis_messages,
    verify_batch_knowledge,
    verify_synthesis_draft,
)
from synapse.core.patterns import detect_patterns
from synapse.db.base import PaperSource, utcnow
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import IngestionJob, LocalRun
from synapse.db.repositories import (
    CollectionRepository,
    DocumentRepository,
    IngestionRepository,
    LocalKnowledgeRepository,
    LocalRunRepository,
    PaperRepository,
)
from synapse.domains.base import (
    DocumentChunk,
    DocumentKnowledge,
    DocumentSection,
    ExtractedClaim,
    ExtractedConcept,
    SourceReference,
    StoredClaim,
    StoredConcept,
    scoring_profile_hash,
)
from synapse.domains.registry import resolve_domain_profile
from synapse.pipeline.logging import configure_logging
from synapse.services.collection_scope import resolve_collection_scope_in_session
from synapse.services.diff import build_local_run_diff
from synapse.services.evidence_trail import (
    EvidenceTrailQuery,
    EvidenceTrailView,
    build_local_evidence_trail,
)


class LocalCorpusError(Exception):
    """Local corpus ingestion, extraction, or discovery failure."""


def parse_profile_overrides(raw: str | None) -> dict[str, Any] | None:
    """Parse an optional JSON object of domain-profile overrides."""
    if raw is None or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LocalCorpusError(f"invalid profile overrides JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LocalCorpusError("profile overrides must be a JSON object")
    return parsed


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IngestionJobSummary(_StrictModel):
    """Status and provenance for one queued document upload."""

    job_id: str
    filename: str
    media_type: str
    content_sha256: str
    byte_size: int
    status: str
    document_id: int | None = None
    ocr_used: bool = False
    pages_processed: int = 0
    total_pages: int | None = None
    warnings: list[str] = Field(default_factory=list)
    parsed_metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    created_at: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    deduplicated: bool = False


class LocalDocumentSummary(_StrictModel):
    """Compact summary of one uploaded document in the local corpus."""

    document_id: int
    job_id: str
    filename: str
    media_type: str
    title: str
    authors: list[str] = Field(default_factory=list)
    publication_year: int | None = None
    doi: str | None = None
    section_count: int = 0
    chunk_count: int = 0
    reference_count: int = 0
    concept_count: int = 0
    claim_count: int = 0
    ocr_used: bool = False
    warnings: list[str] = Field(default_factory=list)
    knowledge_extracted: bool = False


class LocalDocumentDetail(LocalDocumentSummary):
    """Uploaded document with sections, chunks, references, concepts, and claims."""

    sections: list[DocumentSection] = Field(default_factory=list)
    chunks: list[DocumentChunk] = Field(default_factory=list)
    references: list[SourceReference] = Field(default_factory=list)
    concepts: list[StoredConcept] = Field(default_factory=list)
    claims: list[StoredClaim] = Field(default_factory=list)


class KnowledgeExtractionResult(_StrictModel):
    """Outcome of concept/claim extraction for one document."""

    document_id: int
    concept_count: int
    claim_count: int
    warnings: list[str] = Field(default_factory=list)
    cached: bool = False
    evidence_span_count: int = 0
    rejected_count: int = 0


class LocalRunSummary(_StrictModel):
    """Compact summary of a local-corpus discovery run."""

    run_id: str
    query: str
    domain_profile: str
    document_ids: list[int] = Field(default_factory=list)
    status: str
    hypothesis_count: int = 0
    pattern_count: int = 0
    warning_count: int = 0
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    report_json_path: str | None = None
    report_markdown_path: str | None = None
    audit_bundle_path: str | None = None
    audit_bundle_hash: str | None = None
    audit_bundle_schema_version: str | None = None
    error: str | None = None
    collection_scope: CollectionScopeSnapshot | None = None


class LocalRunDetail(LocalRunSummary):
    """Local-corpus discovery run with its verified report."""

    report: LocalDiscoveryReport | None = None
    warnings: list[str] = Field(default_factory=list)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    try:
        temp_path.write_text(text, encoding="utf-8")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _job_summary(job: IngestionJob, *, deduplicated: bool = False) -> IngestionJobSummary:
    return IngestionJobSummary(
        job_id=job.id,
        filename=job.filename,
        media_type=job.media_type,
        content_sha256=job.content_sha256,
        byte_size=job.byte_size,
        status=job.status,
        document_id=job.document_id,
        ocr_used=job.ocr_used,
        pages_processed=job.pages_processed,
        total_pages=job.total_pages,
        warnings=list(job.warnings or []),
        parsed_metadata=dict(job.parsed_metadata or {}),
        error=job.error,
        created_at=_iso(job.created_at),
        started_at=_iso(job.started_at),
        completed_at=_iso(job.completed_at),
        deduplicated=deduplicated,
    )


def _knowledge_marker(metadata: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = metadata.get("knowledge_extraction")
    return dict(raw) if isinstance(raw, Mapping) else None


def _marker_matches_profile(
    marker: Mapping[str, Any] | None,
    *,
    content_sha256: str,
    profile_name: str,
    profile_version: str,
) -> bool:
    if marker is None:
        return False
    return (
        marker.get("prompt_template_version") == LOCAL_KNOWLEDGE_PROMPT_VERSION
        and marker.get("schema_version") == CLAIM_SCHEMA_VERSION
        and marker.get("content_sha256") == content_sha256
        and marker.get("domain_profile") == profile_name
        and marker.get("domain_profile_version") == profile_version
    )


def _run_summary(run: LocalRun) -> LocalRunSummary:
    report = run.report if isinstance(run.report, Mapping) else {}
    raw_hypotheses = report.get("hypotheses")
    hypothesis_count = len(raw_hypotheses) if isinstance(raw_hypotheses, list) else 0
    raw_patterns = report.get("patterns")
    pattern_count = len(raw_patterns) if isinstance(raw_patterns, list) else 0
    return LocalRunSummary(
        run_id=run.id,
        query=run.query,
        domain_profile=run.domain_profile,
        document_ids=list(run.document_ids or []),
        status=run.status,
        hypothesis_count=hypothesis_count,
        pattern_count=pattern_count,
        warning_count=len(run.warnings or []),
        created_at=_iso(run.created_at),
        started_at=_iso(run.started_at),
        finished_at=_iso(run.finished_at),
        report_json_path=run.report_json_path,
        report_markdown_path=run.report_markdown_path,
        audit_bundle_path=run.audit_bundle_path,
        audit_bundle_hash=run.audit_bundle_hash,
        audit_bundle_schema_version=run.audit_bundle_schema_version,
        error=run.error,
        collection_scope=_stored_scope(run),
    )


def _stored_scope(run: LocalRun) -> CollectionScopeSnapshot | None:
    raw = run.scope_provenance
    if not isinstance(raw, Mapping) or not raw:
        report = run.report if isinstance(run.report, Mapping) else {}
        raw = (
            report.get("collection_scope")
            if isinstance(report.get("collection_scope"), Mapping)
            else None
        )
    if not isinstance(raw, Mapping) or not raw:
        return None
    try:
        return collection_scope_from_mapping(raw)
    except Exception:
        return None


def _run_detail(run: LocalRun) -> LocalRunDetail:
    summary = _run_summary(run)
    report: LocalDiscoveryReport | None = None
    if isinstance(run.report, Mapping):
        try:
            report = LocalDiscoveryReport.model_validate(run.report)
        except ValidationError:
            report = None
    return LocalRunDetail(
        **summary.model_dump(),
        report=report,
        warnings=list(run.warnings or []),
    )


class LocalCorpusService:
    """Manage uploaded documents, local knowledge extraction, and discovery."""

    def __init__(
        self,
        *,
        engine: Engine,
        settings: Settings,
        llm: LLMClient | None = None,
        ocr_fn: OcrFn | None = None,
        embedding_service: CachedEmbeddingService | None = None,
    ) -> None:
        self._engine = engine
        self._settings = settings
        self._llm = llm
        self._ocr_fn = ocr_fn
        self._embedding_service = embedding_service
        self._embedding_service_loaded = embedding_service is not None

    def _get_llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = LLMClient(settings=self._settings.llm, engine=self._engine)
        return self._llm

    def _get_embedding_service(self) -> CachedEmbeddingService | None:
        if not self._embedding_service_loaded:
            self._embedding_service_loaded = True
            self._embedding_service = create_embedding_service(
                settings=self._settings.llm,
                engine=self._engine,
            )
        return self._embedding_service

    def close(self) -> None:
        """Dispose the service's database engine."""
        self._engine.dispose()

    def enqueue_upload(
        self,
        filename: str,
        content: bytes,
        media_type: str | None = None,
    ) -> IngestionJobSummary:
        """Store an uploaded file, deduplicate completed content, and queue parsing."""
        safe_name = Path(filename).name.strip()
        if not safe_name or safe_name in {".", ".."}:
            raise LocalCorpusError("uploaded filename must not be empty")
        ingestion = self._settings.ingestion
        if not content:
            raise LocalCorpusError("uploaded file is empty")
        if len(content) > ingestion.max_upload_bytes:
            raise LocalCorpusError(
                f"uploaded file exceeds maximum size of {ingestion.max_upload_bytes} bytes"
            )
        try:
            resolved_media = detect_media_type(safe_name, media_type)
        except IngestionError as exc:
            raise LocalCorpusError(str(exc)) from exc
        content_sha = hashlib.sha256(content).hexdigest()

        with session_scope(self._engine) as session:
            repo = IngestionRepository(session)
            existing = repo.find_completed_by_sha(content_sha)
            if existing is not None:
                return _job_summary(existing, deduplicated=True)

        job_id = str(uuid4())
        suffix = Path(safe_name).suffix.casefold()
        if not suffix or len(suffix) > 12:
            suffix = f".{resolved_media}"
        upload_dir = Path(ingestion.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        file_path = (upload_dir / f"{job_id}{suffix}").resolve()
        temp_path = file_path.with_name(file_path.name + ".tmp")
        try:
            temp_path.write_bytes(content)
            os.replace(temp_path, file_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()

        try:
            with session_scope(self._engine) as session:
                job = IngestionRepository(session).create_job(
                    job_id=job_id,
                    filename=safe_name,
                    media_type=resolved_media,
                    content_sha256=content_sha,
                    byte_size=len(content),
                    file_path=str(file_path),
                )
                return _job_summary(job)
        except Exception:
            if file_path.exists():
                file_path.unlink()
            raise

    def process_job(self, job_id: str) -> IngestionJobSummary:
        """Parse one claimed queue job and persist provenance, metadata, and references."""
        with session_scope(self._engine) as session:
            repo = IngestionRepository(session)
            claimed = repo.claim_job(job_id)
            job = repo.get_job(job_id)
            if job is None:
                raise LookupError(f"ingestion job not found: {job_id}")
            if not claimed:
                if job.status in {"completed", "failed"}:
                    return _job_summary(job)
                raise LocalCorpusError(f"ingestion job {job_id} is already {job.status}")
            filename = job.filename
            media_type = job.media_type
            file_path = job.file_path

        try:
            content = Path(file_path).read_bytes()
            parsed = parse_upload(
                filename,
                content,
                media_type=media_type,
                settings=self._settings.ingestion,
                ocr_fn=self._ocr_fn,
            )
            with session_scope(self._engine) as session:
                paper = PaperRepository(session).upsert(
                    source=PaperSource.MANUAL,
                    source_id=job_id,
                    title=parsed.title,
                    abstract=parsed.abstract,
                    doi=parsed.doi,
                    authors=parsed.authors or None,
                    pub_year=parsed.publication_year,
                )
                DocumentRepository(session).replace_structure(
                    paper.id,
                    sections=parsed.sections,
                    chunks=parsed.chunks,
                )
                knowledge = LocalKnowledgeRepository(session)
                knowledge.replace_references(paper.id, parsed.references)
                knowledge.replace_concepts(paper.id, [])
                knowledge.replace_claims(paper.id, [])
                completed = IngestionRepository(session).mark_completed(
                    job_id,
                    document_id=paper.id,
                    parsed_metadata=parsed.metadata,
                    warnings=parsed.warnings,
                    pages_processed=parsed.pages_processed,
                    total_pages=parsed.total_pages,
                    ocr_used=parsed.ocr_used,
                )
                return _job_summary(completed)
        except Exception as exc:
            with session_scope(self._engine) as session:
                failed = IngestionRepository(session).mark_failed(
                    job_id, f"{type(exc).__name__}: {exc}"
                )
                return _job_summary(failed)

    def process_pending_jobs(self) -> list[IngestionJobSummary]:
        """Process all currently pending ingestion jobs in FIFO order."""
        with session_scope(self._engine) as session:
            pending_ids = IngestionRepository(session).list_pending_job_ids()
        results: list[IngestionJobSummary] = []
        for job_id in pending_ids:
            try:
                results.append(self.process_job(job_id))
            except LocalCorpusError:
                continue
        return results

    def list_jobs(self, limit: int = 50) -> list[IngestionJobSummary]:
        """List recent ingestion jobs, newest first."""
        with session_scope(self._engine) as session:
            return [
                _job_summary(job) for job in IngestionRepository(session).list_jobs(limit=limit)
            ]

    def get_job(self, job_id: str) -> IngestionJobSummary:
        """Return one ingestion job by id."""
        with session_scope(self._engine) as session:
            job = IngestionRepository(session).get_job(job_id)
            if job is None:
                raise LookupError(f"ingestion job not found: {job_id}")
            return _job_summary(job)

    def list_documents(self) -> list[LocalDocumentSummary]:
        """List completed uploaded documents with section/chunk/knowledge counts."""
        with session_scope(self._engine) as session:
            jobs = IngestionRepository(session).list_completed_jobs()
            return [self._document_summary(session, job) for job in jobs]

    def _document_summary(self, session: Session, job: IngestionJob) -> LocalDocumentSummary:
        if job.document_id is None:
            raise LookupError(f"ingestion job {job.id} has no document")
        paper = PaperRepository(session).get(job.document_id)
        if paper is None:
            raise LookupError(f"document not found: {job.document_id}")
        documents = DocumentRepository(session)
        knowledge = LocalKnowledgeRepository(session)
        sections = documents.get_sections(paper.id)
        chunks = documents.get_chunks(paper.id)
        references = knowledge.get_references(paper.id)
        concepts = knowledge.get_concepts([paper.id])
        claims = knowledge.get_claims([paper.id])
        marker = _knowledge_marker(job.parsed_metadata or {})
        return LocalDocumentSummary(
            document_id=paper.id,
            job_id=job.id,
            filename=job.filename,
            media_type=job.media_type,
            title=paper.title,
            authors=list(paper.authors or []),
            publication_year=paper.pub_year,
            doi=paper.doi,
            section_count=len(sections),
            chunk_count=len(chunks),
            reference_count=len(references),
            concept_count=len(concepts),
            claim_count=len(claims),
            ocr_used=job.ocr_used,
            warnings=list(job.warnings or []),
            knowledge_extracted=marker is not None,
        )

    def get_document(self, document_id: int) -> LocalDocumentDetail:
        """Return full local provenance and extracted knowledge for one document."""
        with session_scope(self._engine) as session:
            job = IngestionRepository(session).get_completed_by_document_id(document_id)
            if job is None:
                raise LookupError(f"uploaded document not found: {document_id}")
            summary = self._document_summary(session, job)
            documents = DocumentRepository(session)
            knowledge = LocalKnowledgeRepository(session)
            return LocalDocumentDetail(
                **summary.model_dump(),
                sections=documents.get_sections(document_id),
                chunks=documents.get_chunks(document_id),
                references=knowledge.get_references(document_id),
                concepts=knowledge.get_concepts([document_id]),
                claims=knowledge.get_claims([document_id]),
            )

    def extract_document_knowledge(
        self,
        document_id: int,
        *,
        domain_profile: str = "engineering",
        force: bool = False,
    ) -> KnowledgeExtractionResult:
        """Extract grounded concepts and claims from document chunks via bounded batches."""
        profile = resolve_domain_profile(domain_profile)
        with session_scope(self._engine) as session:
            job = IngestionRepository(session).get_completed_by_document_id(document_id)
            if job is None:
                raise LookupError(f"uploaded document not found: {document_id}")
            paper = PaperRepository(session).get(document_id)
            if paper is None:
                raise LookupError(f"document not found: {document_id}")
            title = paper.title
            chunks = DocumentRepository(session).get_chunks(document_id)
            metadata = dict(job.parsed_metadata or {})
            content_sha256 = job.content_sha256
        marker = _knowledge_marker(metadata)
        if not force and _marker_matches_profile(
            marker,
            content_sha256=content_sha256,
            profile_name=profile.name,
            profile_version=profile.version,
        ):
            cached_marker = marker or {}
            cached_warnings = cached_marker.get("warnings")
            return KnowledgeExtractionResult(
                document_id=document_id,
                concept_count=int(cached_marker.get("concept_count", 0)),
                claim_count=int(cached_marker.get("claim_count", 0)),
                warnings=[str(warning) for warning in cached_warnings if isinstance(warning, str)]
                if isinstance(cached_warnings, list)
                else [],
                cached=True,
                evidence_span_count=int(cached_marker.get("evidence_span_count", 0)),
                rejected_count=int(cached_marker.get("rejected_count", 0)),
            )
        if not chunks:
            raise LocalCorpusError(f"document {document_id} has no chunks to extract")

        ingestion = self._settings.ingestion
        batches, warnings = build_knowledge_batches(
            chunks,
            batch_chars=ingestion.extraction_batch_chars,
            batch_chunks=ingestion.extraction_batch_chunks,
            max_batches=ingestion.max_batches_per_document,
        )
        extracted_concepts: list[ExtractedConcept] = []
        extracted_claims: list[ExtractedClaim] = []
        llm = self._get_llm()
        for batch in batches:
            messages = knowledge_extraction_messages(
                profile,
                document_title=title,
                chunks=batch,
            )
            try:
                response = llm.complete_structured(
                    response_model=DocumentKnowledge,
                    messages=messages,
                    run_id=None,
                    stage="local_knowledge",
                    prompt_template_version=LOCAL_KNOWLEDGE_PROMPT_VERSION,
                )
            except LLMError as exc:
                raise LocalCorpusError(
                    f"knowledge extraction failed for document {document_id}: {exc}"
                ) from exc
            chunks_by_index = {chunk.chunk_index: chunk for chunk in batch}
            batch_concepts, batch_claims, batch_warnings = verify_batch_knowledge(
                response.output,
                chunks_by_index,
                profile=profile,
                document_id=document_id,
            )
            extracted_concepts.extend(batch_concepts)
            extracted_claims.extend(batch_claims)
            warnings.extend(batch_warnings)

        stored_concepts, stored_claims = aggregate_document_knowledge(
            document_id,
            extracted_concepts,
            extracted_claims,
        )
        max_claims = ingestion.max_claims_per_document
        if len(stored_claims) > max_claims:
            warnings.append(f"claims_truncated:{len(stored_claims)}->{max_claims}")
            stored_claims = stored_claims[:max_claims]
        evidence_span_count = sum(len(claim.evidence) for claim in stored_claims)
        marker = {
            "prompt_template_version": LOCAL_KNOWLEDGE_PROMPT_VERSION,
            "schema_version": CLAIM_SCHEMA_VERSION,
            "content_sha256": content_sha256,
            "domain_profile": profile.name,
            "domain_profile_version": profile.version,
            "concept_count": len(stored_concepts),
            "claim_count": len(stored_claims),
            "evidence_span_count": evidence_span_count,
            "rejected_count": rejected_count_from_warnings(warnings),
            "rejected_counts": rejection_code_counts(warnings),
            "warning_counts": warning_code_counts(warnings),
            "warnings": list(warnings),
        }
        with session_scope(self._engine) as session:
            knowledge = LocalKnowledgeRepository(session)
            knowledge.replace_concepts(document_id, stored_concepts)
            knowledge.replace_claims(document_id, stored_claims)
            job = IngestionRepository(session).get_completed_by_document_id(document_id)
            if job is not None:
                updated_metadata = dict(job.parsed_metadata or {})
                updated_metadata["knowledge_extraction"] = marker
                job.parsed_metadata = updated_metadata
                session.flush()
        return KnowledgeExtractionResult(
            document_id=document_id,
            concept_count=len(stored_concepts),
            claim_count=len(stored_claims),
            warnings=warnings,
            cached=False,
            evidence_span_count=evidence_span_count,
            rejected_count=rejected_count_from_warnings(warnings),
        )

    def extract_document_study_metadata(
        self,
        document_id: int,
        *,
        domain_profile: str = "engineering",
        force: bool = False,
        fallback_only: bool = True,
    ) -> Any:
        """Extract span-grounded study metadata for one uploaded document."""
        from synapse.services.study_metadata import StudyMetadataService

        service = StudyMetadataService(
            engine=self._engine,
            settings=self._settings,
            llm=self._llm,
        )
        return service.extract_paper_metadata(
            document_id,
            domain_profile=domain_profile,
            fallback_only=fallback_only,
            force=force,
        )

    def get_document_study_metadata(
        self,
        document_id: int,
        *,
        domain_profile: str | None = None,
    ) -> Any:
        from synapse.services.study_metadata import StudyMetadataService

        service = StudyMetadataService(
            engine=self._engine,
            settings=self._settings,
            llm=self._llm,
        )
        return service.get_paper_metadata(document_id, domain_profile=domain_profile)

    def list_local_runs(self, limit: int = 50) -> list[LocalRunSummary]:
        """List recent local-corpus discovery runs, newest first."""
        with session_scope(self._engine) as session:
            return [_run_summary(run) for run in LocalRunRepository(session).list_runs(limit=limit)]

    def get_local_run(self, run_id: str) -> LocalRunDetail:
        """Return one local-corpus discovery run and its report."""
        with session_scope(self._engine) as session:
            run = LocalRunRepository(session).get(run_id)
            if run is None:
                raise LookupError(f"local run not found: {run_id}")
            return _run_detail(run)

    def get_evidence_trail(
        self,
        run_id: str,
        *,
        query: EvidenceTrailQuery | None = None,
    ) -> EvidenceTrailView:
        """Return bounded claim→quote→document→graph evidence for a local run."""
        return build_local_evidence_trail(self._engine, run_id, query)

    def diff_runs(
        self,
        left_run_id: str,
        right_run_id: str,
        *,
        query: DiffQuery | None = None,
    ) -> DiffReport:
        """Return a deterministic diff and reproducibility assessment for two local runs."""
        return build_local_run_diff(self._engine, left_run_id, right_run_id, query)

    def get_local_run_report_json(self, run_id: str) -> str:
        """Return the JSON report artifact for a local discovery run."""
        with session_scope(self._engine) as session:
            run = LocalRunRepository(session).get(run_id)
            if run is None:
                raise LookupError(f"local run not found: {run_id}")
            path = Path(run.report_json_path) if run.report_json_path else None
            raw_report = run.report
        if path is not None:
            try:
                if path.is_file():
                    return path.read_text(encoding="utf-8")
            except OSError:
                pass
        if isinstance(raw_report, Mapping):
            return LocalDiscoveryReport.model_validate(raw_report).model_dump_json(indent=2) + "\n"
        raise LocalCorpusError(f"local run {run_id} has no report JSON")

    def get_local_run_report_markdown(self, run_id: str) -> str:
        """Return the Markdown report artifact for a local discovery run."""
        with session_scope(self._engine) as session:
            run = LocalRunRepository(session).get(run_id)
            if run is None:
                raise LookupError(f"local run not found: {run_id}")
            path = Path(run.report_markdown_path) if run.report_markdown_path else None
            raw_report = run.report
        if path is not None:
            try:
                if path.is_file():
                    return path.read_text(encoding="utf-8")
            except OSError:
                pass
        if isinstance(raw_report, Mapping):
            return render_local_report_markdown(LocalDiscoveryReport.model_validate(raw_report))
        raise LocalCorpusError(f"local run {run_id} has no report Markdown")

    def run_discovery(
        self,
        query: str,
        *,
        document_ids: Sequence[int] | None = None,
        domain_profile: str = "engineering",
        domain_profile_file: str | Path | None = None,
        domain_profile_overrides: Mapping[str, Any] | None = None,
        force_extract: bool = False,
        collection_id: str | None = None,
        project_id: str | None = None,
    ) -> LocalRunDetail:
        """Run grounded discovery over selected uploaded documents without PubMed."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise LocalCorpusError("discovery query must not be empty")
        profile = resolve_domain_profile(
            domain_profile,
            path=domain_profile_file,
            overrides=domain_profile_overrides,
        )
        scope_snapshot: CollectionScopeSnapshot | None = None
        if collection_id is not None or project_id is not None:
            try:
                with session_scope(self._engine) as session:
                    scope_snapshot = resolve_collection_scope_in_session(
                        session,
                        collection_id=collection_id,
                        project_id=project_id,
                        purpose="local",
                    )
            except (LookupError, ValueError) as exc:
                raise LocalCorpusError(str(exc)) from exc
        with session_scope(self._engine) as session:
            completed_jobs = IngestionRepository(session).list_completed_jobs()
        available_ids = sorted(
            {int(job.document_id) for job in completed_jobs if job.document_id is not None}
        )
        if scope_snapshot is not None:
            scoped_ids = [
                int(doc_id)
                for doc_id in scope_snapshot.local_document_ids
                if int(doc_id) in set(available_ids)
            ]
            if not scoped_ids:
                raise LocalCorpusError(
                    "collection scope has no completed uploaded documents for local discovery"
                )
            if document_ids is not None:
                requested = list(dict.fromkeys(int(doc_id) for doc_id in document_ids))
                if not requested:
                    raise LocalCorpusError("no documents selected for local discovery")
                outside = sorted(set(requested) - set(scoped_ids))
                if outside:
                    raise LocalCorpusError(
                        "document_ids outside collection scope: "
                        + ", ".join(str(i) for i in outside)
                    )
                missing = [doc_id for doc_id in requested if doc_id not in set(available_ids)]
                if missing:
                    raise LocalCorpusError(
                        f"uploaded documents not found: {', '.join(str(i) for i in missing)}"
                    )
                selected_ids = requested
            else:
                selected_ids = scoped_ids
        elif document_ids is not None:
            requested = list(dict.fromkeys(int(doc_id) for doc_id in document_ids))
            if not requested:
                raise LocalCorpusError("no documents selected for local discovery")
            missing = [doc_id for doc_id in requested if doc_id not in set(available_ids)]
            if missing:
                raise LocalCorpusError(
                    f"uploaded documents not found: {', '.join(str(i) for i in missing)}"
                )
            selected_ids = requested
        else:
            selected_ids = available_ids
        if not selected_ids:
            raise LocalCorpusError(
                "no uploaded documents are available; add documents before running discovery"
            )

        with session_scope(self._engine) as session:
            run = LocalRunRepository(session).create_run(
                query=cleaned_query,
                domain_profile=profile.name,
                document_ids=selected_ids,
                scope_collection_id=(
                    scope_snapshot.collection_id if scope_snapshot is not None else None
                ),
                scope_fingerprint=(
                    scope_snapshot.scope_fingerprint if scope_snapshot is not None else None
                ),
                scope_provenance=(
                    scope_snapshot.provenance_payload() if scope_snapshot is not None else None
                ),
            )
            run_id = run.id
            if scope_snapshot is not None:
                CollectionRepository(session).add_local_run(scope_snapshot.collection_id, run_id)

        try:
            warnings: list[str] = (
                list(scope_snapshot.warnings) if scope_snapshot is not None else []
            )
            for document_id in selected_ids:
                extraction = self.extract_document_knowledge(
                    document_id,
                    domain_profile=profile.name,
                    force=force_extract,
                )
                warnings.extend(extraction.warnings)

            with session_scope(self._engine) as session:
                document_repo = DocumentRepository(session)
                knowledge_repo = LocalKnowledgeRepository(session)
                documents: list[LocalSourceDocument] = []
                for document_id in selected_ids:
                    source = document_repo.get_source_document(document_id)
                    if source is None:
                        raise LocalCorpusError(f"uploaded document not found: {document_id}")
                    documents.append(
                        LocalSourceDocument(
                            document_id=document_id,
                            title=source.title,
                            chunks=source.chunks,
                        )
                    )
                concepts = knowledge_repo.get_concepts(selected_ids)
                claims = knowledge_repo.get_claims(selected_ids)
            if not concepts:
                raise LocalCorpusError("no concepts were extracted from the selected documents")
            ingestion = self._settings.ingestion
            embedding_service = self._get_embedding_service()
            evidence_chunks, retrieval_warnings = retrieve_chunks_hybrid(
                cleaned_query,
                documents,
                limit=ingestion.max_evidence_chunks,
                embedding_service=embedding_service,
                semantic_weight=ingestion.semantic_retrieval_weight,
                min_semantic_score=ingestion.semantic_min_similarity,
            )
            warnings.extend(retrieval_warnings)
            semantic_edges, semantic_warnings = build_document_semantic_edges(
                documents,
                embedding_service=embedding_service,
                threshold=ingestion.semantic_edge_min_similarity,
                max_neighbors=ingestion.semantic_max_neighbors,
                max_chars=ingestion.semantic_max_chars,
            )
            warnings.extend(semantic_warnings)
            graph_bundle = build_local_graph(
                documents,
                concepts,
                claims,
                semantic_edges=semantic_edges,
            )
            relevant_concepts, bridges = relevant_concepts_and_bridges(
                cleaned_query,
                documents=documents,
                concepts=concepts,
                claims=claims,
                graph_bundle=graph_bundle,
                max_bridges=ingestion.max_bridges,
            )
            path_result = find_local_bridge_paths(
                graph_bundle,
                relevant_concepts=relevant_concepts,
                bridges=bridges,
            )
            if path_result.truncation_reasons:
                warnings.append(
                    "bridge_paths_truncated:" + ",".join(path_result.truncation_reasons)
                )
            patterns = detect_patterns(
                concepts,
                claims,
                profile=profile,
                relevant_concepts=[
                    *relevant_concepts,
                    *(bridge.concept for bridge in bridges),
                ],
                community_by_node=graph_bundle.community_by_node,
                max_patterns=ingestion.max_patterns,
            )
            known_concepts = {concept.normalized_name for concept in concepts}
            known_concepts.update(normalize_entity_name(name) for name in relevant_concepts)
            known_concepts.update(bridge.normalized_name for bridge in bridges)
            for claim in claims:
                known_concepts.add(claim.subject_normalized)
                known_concepts.add(claim.object_normalized)
            chunk_texts = {
                (document.document_id, chunk.chunk_index): chunk.text
                for document in documents
                for chunk in document.chunks
            }
            messages = synthesis_messages(
                cleaned_query,
                profile=profile,
                documents=documents,
                relevant_concepts=relevant_concepts,
                bridges=bridges,
                claims=claims,
                evidence_chunks=evidence_chunks,
                max_chars=ingestion.max_synthesis_chars,
                max_hypotheses=ingestion.max_hypotheses,
                patterns=patterns,
            )
            try:
                response = self._get_llm().complete_structured(
                    response_model=LocalDiscoveryDraft,
                    messages=messages,
                    run_id=None,
                    stage="local_synthesis",
                    prompt_template_version=LOCAL_SYNTHESIS_PROMPT_VERSION,
                )
            except LLMError as exc:
                raise LocalCorpusError(f"local discovery synthesis failed: {exc}") from exc
            try:
                hypotheses, synthesis_warnings = verify_synthesis_draft(
                    response.output,
                    chunk_texts=chunk_texts,
                    known_concepts=known_concepts,
                    profile=profile,
                    max_hypotheses=ingestion.max_hypotheses,
                )
            except LocalDiscoveryError as exc:
                raise LocalCorpusError(str(exc)) from exc
            warnings.extend(synthesis_warnings)
            report = LocalDiscoveryReport(
                run_id=run_id,
                query=cleaned_query,
                domain_profile=profile.name,
                document_ids=selected_ids,
                generated_at=utcnow().isoformat(),
                summary=response.output.summary.strip(),
                hypotheses=hypotheses,
                relevant_concepts=relevant_concepts,
                bridges=bridges,
                evidence_chunks=evidence_chunks,
                semantic_edges=semantic_edges,
                communities=graph_bundle.communities,
                bridge_paths=path_result.paths,
                patterns=patterns,
                graph=graph_bundle.summary,
                warnings=warnings,
                domain_profile_version=profile.version,
                validation_template=(f"{profile.validation.id}:{profile.validation.version}"),
                scoring_profile_hash=scoring_profile_hash(profile.scoring),
                collection_scope=scope_snapshot,
            )
            report_dir = Path(self._settings.report_dir) / "local" / run_id
            json_path = (report_dir / "report.json").resolve()
            markdown_path = (report_dir / "report.md").resolve()
            _atomic_write_text(json_path, report.model_dump_json(indent=2) + "\n")
            _atomic_write_text(markdown_path, render_local_report_markdown(report))
            finished_at = utcnow()
            try:
                bundle = build_local_audit_bundle_from_db(
                    self._engine,
                    run_id,
                    settings=self._settings,
                    default_report_dir=Path(self._settings.report_dir),
                    finished_at=finished_at.isoformat(),
                    subject_status="completed",
                    require_completed=False,
                )
                bundle_path = json_path.parent / AUDIT_BUNDLE_FILENAME
                write_audit_bundle(bundle_path, bundle)
                verification = verify_audit_bundle_file(
                    bundle_path,
                    artifact_root=json_path.parent,
                )
                if not verification.verified:
                    codes = ", ".join(verification.error_codes)
                    raise LocalCorpusError(f"local audit bundle failed verification: {codes}")
                persist_local_audit_metadata(
                    self._engine,
                    run_id,
                    bundle_path=bundle_path,
                    bundle=bundle,
                )
            except LocalCorpusError:
                raise
            except Exception as exc:
                raise LocalCorpusError(f"local audit bundle failed: {exc}") from exc
            with session_scope(self._engine) as session:
                LocalRunRepository(session).mark_completed(
                    run_id,
                    report=report.model_dump(mode="json"),
                    report_json_path=str(json_path),
                    report_markdown_path=str(markdown_path),
                    warnings=warnings,
                    finished_at=finished_at,
                )
            return self.get_local_run(run_id)
        except Exception as exc:
            with session_scope(self._engine) as session:
                repo = LocalRunRepository(session)
                failed_run = repo.get(run_id)
                if failed_run is not None and failed_run.status != "completed":
                    repo.mark_failed(run_id, f"{type(exc).__name__}: {exc}")
            if isinstance(exc, LocalCorpusError):
                raise
            if isinstance(exc, LocalDiscoveryError):
                raise LocalCorpusError(str(exc)) from exc
            raise LocalCorpusError(f"local discovery failed: {exc}") from exc


def create_local_corpus_service(
    settings: Settings | None = None,
    *,
    llm: LLMClient | None = None,
    ocr_fn: OcrFn | None = None,
) -> LocalCorpusService:
    """Build a local-corpus service backed by the configured database."""
    resolved = settings or get_settings()
    configure_logging(resolved.log_level)
    ensure_runtime_dirs(resolved)
    run_migrations(resolved.db.url)
    engine = create_db_engine(resolved.db.url)
    return LocalCorpusService(
        engine=engine,
        settings=resolved,
        llm=llm,
        ocr_fn=ocr_fn,
    )
