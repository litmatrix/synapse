"""Repositories for local document ingestion, knowledge, and discovery runs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from synapse.db.base import utcnow
from synapse.db.models import (
    DocumentClaim,
    DocumentConcept,
    DocumentReference,
    IngestionJob,
    LocalRun,
)
from synapse.domains.base import (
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
        self.session.execute(delete(DocumentClaim).where(DocumentClaim.document_id == document_id))
        self.session.flush()
        for claim in claims:
            self.session.add(
                DocumentClaim(
                    document_id=document_id,
                    subject=claim.subject,
                    predicate=claim.predicate,
                    object=claim.object,
                    subject_normalized=claim.subject_normalized,
                    object_normalized=claim.object_normalized,
                    confidence=claim.confidence,
                    chunk_index=claim.chunk_index,
                    evidence_quote=claim.evidence_quote,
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
            )
            for row in self.session.scalars(stmt)
        ]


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
    ) -> LocalRun:
        now = utcnow()
        run = LocalRun(
            id=run_id or str(uuid4()),
            query=query,
            domain_profile=domain_profile,
            document_ids=list(document_ids),
            status="running",
            report=None,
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
        run.finished_at = utcnow()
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
