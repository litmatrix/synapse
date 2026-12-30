"""Repositories for local document ingestion, knowledge, and discovery runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, cast
from uuid import uuid4

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from synapse.core.evidence import compute_claim_key, evidence_span_dedupe_key, quote_hash
from synapse.db.base import utcnow
from synapse.db.models import (
    ClaimEvidence,
    ClaimExtractionCache,
    DocumentClaim,
    DocumentConcept,
    DocumentReference,
    IngestionJob,
    LocalRun,
)
from synapse.domains.base import (
    ClaimPolarity,
    EvidenceSpan,
    SourceReference,
    StoredClaim,
    StoredConcept,
)


class IngestionRepository:
    """Persistent queue of local document ingestion jobs."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create_job(
        self,
        *,
        filename: str,
        media_type: str,
        content_sha256: str,
        byte_size: int,
        file_path: str,
        job_id: str | None = None,
    ) -> IngestionJob:
        now = utcnow()
        job = IngestionJob(
            id=job_id or str(uuid4()),
            filename=filename,
            media_type=media_type,
            content_sha256=content_sha256,
            byte_size=byte_size,
            file_path=file_path,
            status="pending",
            ocr_used=False,
            pages_processed=0,
            total_pages=None,
            warnings=[],
            parsed_metadata={},
            error=None,
            created_at=now,
        )
        self.session.add(job)
        self.session.flush()
        return job

    def get_job(self, job_id: str) -> IngestionJob | None:
        return self.session.get(IngestionJob, job_id)

    def list_jobs(self, limit: int = 50) -> list[IngestionJob]:
        stmt = (
            select(IngestionJob)
            .order_by(IngestionJob.created_at.desc(), IngestionJob.id)
            .limit(limit)
        )
        return list(self.session.scalars(stmt))

    def find_completed_by_sha(self, content_sha256: str) -> IngestionJob | None:
        stmt = (
            select(IngestionJob)
            .where(
                IngestionJob.content_sha256 == content_sha256,
                IngestionJob.status == "completed",
                IngestionJob.document_id.is_not(None),
            )
            .order_by(IngestionJob.created_at.desc(), IngestionJob.id)
            .limit(1)
        )
        return self.session.scalar(stmt)

    def list_pending_job_ids(self) -> list[str]:
        stmt = (
            select(IngestionJob.id)
            .where(IngestionJob.status == "pending")
            .order_by(IngestionJob.created_at, IngestionJob.id)
        )
        return list(self.session.scalars(stmt))

    def list_completed_jobs(self) -> list[IngestionJob]:
        stmt = (
            select(IngestionJob)
            .where(
                IngestionJob.status == "completed",
                IngestionJob.document_id.is_not(None),
            )
            .order_by(IngestionJob.created_at.desc(), IngestionJob.id)
        )
        return list(self.session.scalars(stmt))

    def get_completed_by_document_id(self, document_id: int) -> IngestionJob | None:
        stmt = (
            select(IngestionJob)
            .where(
                IngestionJob.status == "completed",
                IngestionJob.document_id == document_id,
            )
            .order_by(IngestionJob.created_at.desc(), IngestionJob.id)
            .limit(1)
        )
        return self.session.scalar(stmt)

    def claim_job(self, job_id: str) -> bool:
        result = self.session.execute(
            update(IngestionJob)
            .where(IngestionJob.id == job_id, IngestionJob.status == "pending")
            .values(status="processing", started_at=utcnow())
        )
        self.session.flush()
        return bool(getattr(result, "rowcount", 0))

    def mark_completed(
        self,
        job_id: str,
        *,
        document_id: int,
        parsed_metadata: dict[str, Any],
        warnings: Sequence[str],
        pages_processed: int,
        total_pages: int | None,
        ocr_used: bool,
    ) -> IngestionJob:
        job = self.get_job(job_id)
        if job is None:
            raise LookupError(f"ingestion job not found: {job_id}")
        job.status = "completed"
        job.document_id = document_id
        job.parsed_metadata = dict(parsed_metadata)
        job.warnings = list(warnings)
        job.pages_processed = pages_processed
        job.total_pages = total_pages
        job.ocr_used = ocr_used
        job.error = None
        job.completed_at = utcnow()
        self.session.flush()
        return job

    def mark_failed(self, job_id: str, error: str) -> IngestionJob:
        job = self.get_job(job_id)
        if job is None:
            raise LookupError(f"ingestion job not found: {job_id}")
        job.status = "failed"
        job.error = error[:4000]
        job.completed_at = utcnow()
        self.session.flush()
        return job


class LocalKnowledgeRepository:
    """Store parsed references, concepts, and claims for uploaded documents."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def replace_references(self, document_id: int, references: Sequence[SourceReference]) -> None:
        self.session.execute(
            delete(DocumentReference).where(DocumentReference.document_id == document_id)
        )
        self.session.flush()
        for index, reference in enumerate(references):
            self.session.add(
                DocumentReference(
                    document_id=document_id,
                    reference_index=index,
                    raw_text=reference.raw_text,
                    title=reference.title,
                    authors=reference.authors,
                    year=reference.year,
                    doi=reference.doi,
                    pmid=reference.pmid,
                )
            )
        self.session.flush()

    def get_references(self, document_id: int) -> list[SourceReference]:
        stmt = (
            select(DocumentReference)
            .where(DocumentReference.document_id == document_id)
            .order_by(DocumentReference.reference_index)
        )
        return [
            SourceReference(
                raw_text=row.raw_text,
                title=row.title,
                authors=row.authors,
                year=row.year,
                doi=row.doi,
                pmid=row.pmid,
            )
            for row in self.session.scalars(stmt)
        ]

    def replace_concepts(self, document_id: int, concepts: Sequence[StoredConcept]) -> None:
        self.session.execute(
            delete(DocumentConcept).where(DocumentConcept.document_id == document_id)
        )
        self.session.flush()
        for concept in concepts:
            self.session.add(
                DocumentConcept(
                    document_id=document_id,
                    normalized_name=concept.normalized_name,
                    name=concept.name,
                    concept_type=concept.concept_type,
                    mention_count=concept.mention_count,
                    confidence=concept.confidence,
                    evidence_quotes=concept.evidence_quotes,
                )
            )
        self.session.flush()

    def replace_claims(self, document_id: int, claims: Sequence[StoredClaim]) -> None:
        self.session.execute(delete(ClaimEvidence).where(ClaimEvidence.document_id == document_id))
        self.session.execute(delete(DocumentClaim).where(DocumentClaim.document_id == document_id))
        self.session.flush()
        claim_rows: list[tuple[DocumentClaim, StoredClaim]] = []
        for claim in claims:
            row = DocumentClaim(
                document_id=document_id,
                subject=claim.subject,
                predicate=claim.predicate,
                object=claim.object,
                subject_normalized=claim.subject_normalized,
                object_normalized=claim.object_normalized,
                confidence=claim.confidence,
                chunk_index=claim.chunk_index,
                evidence_quote=claim.evidence_quote,
                claim_key=claim.claim_key
                or compute_claim_key(
                    subject=claim.subject_normalized,
                    predicate=claim.predicate,
                    object=claim.object_normalized,
                    polarity=claim.polarity,
                    qualifiers=claim.qualifiers,
                ),
                polarity=claim.polarity,
                qualifiers=list(claim.qualifiers),
                subject_canonical=claim.subject_canonical or claim.subject_normalized,
                object_canonical=claim.object_canonical or claim.object_normalized,
            )
            self.session.add(row)
            claim_rows.append((row, claim))
        self.session.flush()
        for row, claim in claim_rows:
            seen: set[tuple[int, int | None, int | None, str]] = set()
            for span in claim.evidence:
                key = evidence_span_dedupe_key(span)
                if key in seen:
                    continue
                seen.add(key)
                self.session.add(
                    ClaimEvidence(
                        claim_id=row.id,
                        document_id=document_id,
                        chunk_index=span.chunk_index,
                        section_index=span.section_index,
                        page=span.page,
                        quote=span.quote,
                        quote_hash=span.quote_hash or quote_hash(span.quote),
                        start_char=span.start_char,
                        end_char=span.end_char,
                        document_start_offset=span.document_start_offset,
                        document_end_offset=span.document_end_offset,
                        verification_method=span.verification_method,
                        verified=span.verified,
                    )
                )
        self.session.flush()

    def get_concepts(self, document_ids: Sequence[int] | None = None) -> list[StoredConcept]:
        stmt = select(DocumentConcept)
        if document_ids is not None:
            if not document_ids:
                return []
            stmt = stmt.where(DocumentConcept.document_id.in_(list(document_ids)))
        stmt = stmt.order_by(
            DocumentConcept.document_id,
            DocumentConcept.normalized_name,
            DocumentConcept.concept_type,
        )
        return [
            StoredConcept(
                document_id=row.document_id,
                normalized_name=row.normalized_name,
                name=row.name,
                concept_type=row.concept_type,
                mention_count=row.mention_count,
                confidence=row.confidence,
                evidence_quotes=list(row.evidence_quotes or []),
            )
            for row in self.session.scalars(stmt)
        ]

    def get_claims(self, document_ids: Sequence[int] | None = None) -> list[StoredClaim]:
        stmt = select(DocumentClaim)
        if document_ids is not None:
            if not document_ids:
                return []
            stmt = stmt.where(DocumentClaim.document_id.in_(list(document_ids)))
        stmt = stmt.order_by(DocumentClaim.document_id, DocumentClaim.id)
        rows = list(self.session.scalars(stmt))
        evidence_by_claim: dict[int, list[EvidenceSpan]] = {}
        if rows:
            evidence_stmt = (
                select(ClaimEvidence)
                .where(ClaimEvidence.claim_id.in_([row.id for row in rows]))
                .order_by(ClaimEvidence.claim_id, ClaimEvidence.id)
            )
            for evidence in self.session.scalars(evidence_stmt):
                evidence_by_claim.setdefault(evidence.claim_id, []).append(
                    EvidenceSpan(
                        document_id=evidence.document_id,
                        chunk_index=evidence.chunk_index,
                        section_index=evidence.section_index,
                        page=evidence.page,
                        quote=evidence.quote,
                        quote_hash=evidence.quote_hash,
                        start_char=evidence.start_char,
                        end_char=evidence.end_char,
                        document_start_offset=evidence.document_start_offset,
                        document_end_offset=evidence.document_end_offset,
                        verification_method=evidence.verification_method,
                        verified=evidence.verified,
                    )
                )
        return [
            StoredClaim(
                document_id=row.document_id,
                subject=row.subject,
                predicate=row.predicate,
                object=row.object,
                subject_normalized=row.subject_normalized,
                object_normalized=row.object_normalized,
                confidence=row.confidence,
                chunk_index=row.chunk_index,
                evidence_quote=row.evidence_quote,
                claim_key=row.claim_key
                or compute_claim_key(
                    subject=row.subject_normalized,
                    predicate=row.predicate,
                    object=row.object_normalized,
                    polarity=row.polarity,
                    qualifiers=row.qualifiers or [],
                ),
                polarity=cast(
                    "ClaimPolarity",
                    row.polarity
                    if row.polarity in {"positive", "negative", "neutral", "mixed"}
                    else "positive",
                ),
                qualifiers=list(row.qualifiers or []),
                subject_canonical=row.subject_canonical or row.subject_normalized,
                object_canonical=row.object_canonical or row.object_normalized,
                evidence=evidence_by_claim.get(row.id, []),
            )
            for row in rows
        ]


class ClaimExtractionCacheRepository:
    """Persist per-paper claim extraction cache markers."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, paper_id: int, cache_key: str) -> ClaimExtractionCache | None:
        stmt = select(ClaimExtractionCache).where(
            ClaimExtractionCache.paper_id == paper_id,
            ClaimExtractionCache.cache_key == cache_key,
        )
        return self.session.scalar(stmt)

    def upsert(
        self,
        *,
        paper_id: int,
        cache_key: str,
        content_hash: str,
        domain_profile: str,
        domain_profile_version: str,
        prompt_template_version: str,
        schema_version: str,
        claim_count: int,
        evidence_count: int,
        rejected_count: int,
        warnings: Sequence[str],
    ) -> ClaimExtractionCache:
        existing = self.get(paper_id, cache_key)
        if existing is None:
            existing = ClaimExtractionCache(
                paper_id=paper_id,
                cache_key=cache_key,
                content_hash=content_hash,
                domain_profile=domain_profile,
                domain_profile_version=domain_profile_version,
                prompt_template_version=prompt_template_version,
                schema_version=schema_version,
                claim_count=claim_count,
                evidence_count=evidence_count,
                rejected_count=rejected_count,
                warnings=list(warnings),
                created_at=utcnow(),
            )
            self.session.add(existing)
        else:
            existing.content_hash = content_hash
            existing.domain_profile = domain_profile
            existing.domain_profile_version = domain_profile_version
            existing.prompt_template_version = prompt_template_version
            existing.schema_version = schema_version
            existing.claim_count = claim_count
            existing.evidence_count = evidence_count
            existing.rejected_count = rejected_count
            existing.warnings = list(warnings)
            existing.created_at = utcnow()
        self.session.flush()
        return existing


class LocalRunRepository:
    """Persist local-corpus discovery runs and report artifacts."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def create_run(
        self,
        *,
        query: str,
        domain_profile: str,
        document_ids: Sequence[int],
        run_id: str | None = None,
        scope_collection_id: str | None = None,
        scope_fingerprint: str | None = None,
        scope_provenance: Mapping[str, Any] | None = None,
    ) -> LocalRun:
        now = utcnow()
        run = LocalRun(
            id=run_id or str(uuid4()),
            query=query,
            domain_profile=domain_profile,
            document_ids=list(document_ids),
            status="running",
            report=None,
            scope_collection_id=scope_collection_id,
            scope_fingerprint=scope_fingerprint,
            scope_provenance=dict(scope_provenance or {}) if scope_provenance is not None else None,
            report_json_path=None,
            report_markdown_path=None,
            warnings=[],
            error=None,
            created_at=now,
            started_at=now,
            finished_at=None,
        )
        self.session.add(run)
        self.session.flush()
        return run

    def get(self, run_id: str) -> LocalRun | None:
        return self.session.get(LocalRun, run_id)

    def list_runs(self, limit: int = 50) -> list[LocalRun]:
        stmt = select(LocalRun).order_by(LocalRun.created_at.desc(), LocalRun.id).limit(limit)
        return list(self.session.scalars(stmt))

    def mark_completed(
        self,
        run_id: str,
        *,
        report: dict[str, Any],
        report_json_path: str,
        report_markdown_path: str,
        warnings: Sequence[str],
        finished_at: datetime | None = None,
    ) -> LocalRun:
        run = self.get(run_id)
        if run is None:
            raise LookupError(f"local run not found: {run_id}")
        run.status = "completed"
        run.report = dict(report)
        run.report_json_path = report_json_path
        run.report_markdown_path = report_markdown_path
        run.warnings = list(warnings)
        run.error = None
        run.finished_at = finished_at or utcnow()
        self.session.flush()
        return run

    def set_audit_bundle(
        self,
        run_id: str,
        *,
        path: str,
        bundle_hash: str,
        schema_version: str,
    ) -> LocalRun:
        run = self.get(run_id)
        if run is None:
            raise LookupError(f"local run not found: {run_id}")
        run.audit_bundle_path = path
        run.audit_bundle_hash = bundle_hash
        run.audit_bundle_schema_version = schema_version
        self.session.flush()
        return run

    def mark_failed(self, run_id: str, error: str) -> LocalRun:
        run = self.get(run_id)
        if run is None:
            raise LookupError(f"local run not found: {run_id}")
        run.status = "failed"
        run.error = error[:4000]
        run.finished_at = utcnow()
        self.session.flush()
        return run
