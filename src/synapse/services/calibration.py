"""Evidence quality calibration, conflict severity, and falsification service."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, or_, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from synapse.config import Settings, ensure_runtime_dirs, get_settings
from synapse.core.evidence import normalize_claim_part, quote_hash
from synapse.core.evidence_calibration import (
    CalibrationComponent,
    ConflictSeverityAssessment,
    EvidenceQualityAssessment,
    FalsificationSignal,
    FalsificationSummary,
    assess_conflict_severity,
    assess_evidence_quality,
    build_falsification_summary,
    normalize_retraction_status,
)
from synapse.core.patterns import effective_claim_polarity
from synapse.core.study_metadata import metadata_fallback_value
from synapse.db.base import utcnow
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import (
    CitationEdge,
    DocumentReference,
    Hypothesis,
    IngestionJob,
    LibraryImportEntry,
    LocalRun,
    Paper,
    PaperBibliographicMetadata,
    StudyMetadataField,
    StudyMetadataRecord,
)
from synapse.db.models import ConflictSeverityAssessment as ConflictSeverityRow
from synapse.db.models import EvidenceQualityAssessment as EvidenceQualityRow
from synapse.db.models import FalsificationSummary as FalsificationSummaryRow
from synapse.db.repositories import (
    HypothesisRepository,
    LocalKnowledgeRepository,
    LocalRunRepository,
    PaperRepository,
    RunRepository,
)
from synapse.domains.base import DomainProfile
from synapse.domains.registry import resolve_domain_profile


class CalibrationError(Exception):
    """Structured calibration error with a stable code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "calibration_failed",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CalibrationListView(_StrictModel):
    profile_name: str
    profile_version: str
    scoring_profile_hash: str
    assessments: list[dict[str, Any]] = Field(default_factory=list)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _quality_from_row(row: EvidenceQualityRow) -> EvidenceQualityAssessment:
    return EvidenceQualityAssessment(
        paper_id=int(row.paper_id),
        profile_name=row.profile_name,
        profile_version=row.profile_version,
        scoring_profile_hash=row.scoring_profile_hash,
        inputs_hash=row.inputs_hash,
        score=float(row.score),
        reliability_level=row.reliability_level,  # type: ignore[arg-type]
        components=[CalibrationComponent.model_validate(item) for item in (row.components or [])],
        inputs=dict(row.inputs or {}),
        missing_inputs=list(row.missing_inputs or []),
        warnings=list(row.warnings or []),
    )


def _conflict_from_row(row: ConflictSeverityRow) -> ConflictSeverityAssessment:
    return ConflictSeverityAssessment.model_validate(
        {
            "target_kind": row.target_kind,
            "target_id": row.target_id,
            "subject_key": row.subject_key,
            "scope_key": row.scope_key,
            "profile_name": row.profile_name,
            "profile_version": row.profile_version,
            "scoring_profile_hash": row.scoring_profile_hash,
            "inputs_hash": row.inputs_hash,
            "severity": row.severity,
            "severity_score": float(row.severity_score),
            "support_score": float(row.support_score),
            "oppose_score": float(row.oppose_score),
            "components": [
                CalibrationComponent.model_validate(item) for item in (row.components or [])
            ],
            "disagreement_summary": dict(row.disagreement_summary or {}),
            "side_assessments": dict(row.inputs or {}).get("side_assessments", []),
            "inputs": dict(row.inputs or {}),
            "missing_inputs": list(row.missing_inputs or []),
            "warnings": list(row.warnings or []),
        }
    )


def _falsification_from_row(row: FalsificationSummaryRow) -> FalsificationSummary:
    return FalsificationSummary(
        subject_kind=row.subject_kind,  # type: ignore[arg-type]
        subject_id=row.subject_id,
        scope_key=row.scope_key,
        profile_name=row.profile_name if hasattr(row, "profile_name") else "",
        profile_version=getattr(row, "profile_version", ""),
        scoring_profile_hash=row.scoring_profile_hash,
        inputs_hash=row.inputs_hash,
        conclusion=row.conclusion,
        signals=[FalsificationSignal.model_validate(item) for item in (row.signals or [])],
        anchors=dict(row.anchors or {}),
        inputs=dict(row.inputs or {}),
        warnings=list(row.warnings or []),
    )


class CalibrationService:
    """Compute/cache evidence quality, conflict severity, and falsification summaries."""

    def __init__(
        self,
        *,
        engine: Engine,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._engine = engine
        self._clock = clock

    def close(self) -> None:
        self._engine.dispose()

    def _now(self) -> datetime:
        value = self._clock() if self._clock is not None else utcnow()
        if value.tzinfo is None:
            raise ValueError("calibration clock must return timezone-aware datetimes")
        return value.astimezone(UTC)

    def _collect_quality_context(
        self,
        session: Session,
        paper: Paper,
        profile: DomainProfile,
    ) -> dict[str, Any]:
        record = session.scalar(
            select(StudyMetadataRecord)
            .where(
                StudyMetadataRecord.paper_id == int(paper.id),
                StudyMetadataRecord.domain_profile == profile.name,
            )
            .order_by(StudyMetadataRecord.created_at.desc(), StudyMetadataRecord.id.desc())
            .limit(1)
        )
        if record is None:
            record = session.scalar(
                select(StudyMetadataRecord)
                .where(StudyMetadataRecord.paper_id == int(paper.id))
                .order_by(StudyMetadataRecord.created_at.desc(), StudyMetadataRecord.id.desc())
                .limit(1)
            )
        study_fields: list[dict[str, Any]] = []
        publication_type: str | None = None
        if record is not None:
            for field in session.scalars(
                select(StudyMetadataField)
                .where(StudyMetadataField.record_id == record.id)
                .order_by(StudyMetadataField.field_name)
            ):
                study_fields.append(
                    {
                        "field_name": field.field_name,
                        "state": field.state,
                        "value_text": field.value_text,
                    }
                )
                if field.field_name == "publication_type" and field.state == "reported":
                    publication_type = field.value_text

        metadata: dict[str, Any] = {}
        bib = session.get(PaperBibliographicMetadata, int(paper.id))
        if bib is not None and isinstance(bib.fields, Mapping):
            metadata.update(bib.fields)
        job = session.scalar(
            select(IngestionJob)
            .where(IngestionJob.document_id == int(paper.id))
            .order_by(IngestionJob.created_at.desc(), IngestionJob.id.desc())
            .limit(1)
        )
        if job is not None and isinstance(job.parsed_metadata, Mapping):
            metadata.update(job.parsed_metadata)
        if not metadata:
            entry = session.scalar(
                select(LibraryImportEntry)
                .where(LibraryImportEntry.paper_id == int(paper.id))
                .order_by(LibraryImportEntry.created_at.desc(), LibraryImportEntry.id.desc())
                .limit(1)
            )
            if entry is not None and isinstance(entry.parsed_fields, Mapping):
                metadata.update(entry.parsed_fields)
        retraction_status, retraction_warnings = normalize_retraction_status(metadata or None)
        if publication_type is None:
            publication_type = metadata_fallback_value(metadata)

        citation_context: dict[str, Any] | None = None
        edge_count = int(session.scalar(select(func.count()).select_from(CitationEdge)) or 0)
        if paper.pmid:
            paper_edges = int(
                session.scalar(
                    select(func.count())
                    .select_from(CitationEdge)
                    .where(
                        or_(
                            CitationEdge.citing_pmid == paper.pmid,
                            CitationEdge.cited_pmid == paper.pmid,
                        )
                    )
                )
                or 0
            )
            if edge_count > 0:
                citation_context = {
                    "citation_count": paper_edges,
                    "source": "citation_edges",
                }
        if citation_context is None:
            resolved_refs = int(
                session.scalar(
                    select(func.count())
                    .select_from(DocumentReference)
                    .where(DocumentReference.resolved_document_id == int(paper.id))
                )
                or 0
            )
            any_resolved = int(
                session.scalar(
                    select(func.count())
                    .select_from(DocumentReference)
                    .where(DocumentReference.resolved_document_id.is_not(None))
                )
                or 0
            )
            if any_resolved > 0:
                citation_context = {
                    "citation_count": resolved_refs,
                    "source": "document_references",
                }
        source_value = paper.source.value if hasattr(paper.source, "value") else str(paper.source)
        return {
            "source_type": source_value,
            "publication_type": publication_type,
            "pub_year": paper.pub_year,
            "study_metadata": study_fields or None,
            "retraction_status": retraction_status,
            "citation_context": citation_context,
            "warnings": retraction_warnings,
        }

    def _assess_quality_in_session(
        self,
        session: Session,
        paper: Paper,
        profile: DomainProfile,
        *,
        persist: bool = True,
    ) -> EvidenceQualityAssessment:
        context = self._collect_quality_context(session, paper, profile)
        assessment = assess_evidence_quality(
            paper_id=int(paper.id),
            source_type=context["source_type"],
            publication_type=context["publication_type"],
            pub_year=context["pub_year"],
            study_metadata=context["study_metadata"],
            retraction_status=context["retraction_status"],
            citation_context=context["citation_context"],
            profile=profile,
            warnings=context["warnings"],
        )
        if not persist:
            return assessment
        existing = session.scalar(
            select(EvidenceQualityRow).where(
                EvidenceQualityRow.paper_id == int(paper.id),
                EvidenceQualityRow.scoring_profile_hash == assessment.scoring_profile_hash,
                EvidenceQualityRow.inputs_hash == assessment.inputs_hash,
            )
        )
        if existing is None:
            existing = EvidenceQualityRow(
                id=str(uuid4()),
                paper_id=int(paper.id),
                profile_name=assessment.profile_name,
                profile_version=assessment.profile_version,
                scoring_profile_hash=assessment.scoring_profile_hash,
                inputs_hash=assessment.inputs_hash,
                score=assessment.score,
                reliability_level=assessment.reliability_level,
                components=[item.model_dump(mode="json") for item in assessment.components],
                inputs=assessment.inputs,
                missing_inputs=assessment.missing_inputs,
                warnings=assessment.warnings,
                created_at=self._now(),
            )
            session.add(existing)
            session.flush()
        return assessment

    def assess_paper_quality(
        self,
        paper_id: int,
        *,
        domain_profile: str | None = None,
        force: bool = False,
    ) -> EvidenceQualityAssessment:
        """Compute/cache profile-calibrated evidence quality for one paper."""
        del force
        with session_scope(self._engine) as session:
            paper = PaperRepository(session).get(paper_id)
            if paper is None:
                raise CalibrationError(f"paper not found: {paper_id}", code="paper_not_found")
            profile = resolve_domain_profile(domain_profile or "biomedical")
            return self._assess_quality_in_session(session, paper, profile)

    def get_paper_quality(
        self,
        paper_id: int,
        *,
        domain_profile: str | None = None,
    ) -> EvidenceQualityAssessment:
        with session_scope(self._engine) as session:
            paper = PaperRepository(session).get(paper_id)
            if paper is None:
                raise CalibrationError(f"paper not found: {paper_id}", code="paper_not_found")
            stmt = select(EvidenceQualityRow).where(EvidenceQualityRow.paper_id == paper_id)
            row = session.scalar(
                stmt.order_by(
                    EvidenceQualityRow.created_at.desc(),
                    EvidenceQualityRow.id.desc(),
                ).limit(1)
            )
            if row is not None:
                return _quality_from_row(row)
            profile = resolve_domain_profile(domain_profile or "biomedical")
            return self._assess_quality_in_session(session, paper, profile)

    def _quality_for_items(
        self,
        session: Session,
        paper_ids: Sequence[int],
        profile: DomainProfile,
    ) -> dict[int, EvidenceQualityAssessment]:
        results: dict[int, EvidenceQualityAssessment] = {}
        for paper_id in sorted(set(int(item) for item in paper_ids)):
            paper = PaperRepository(session).get(paper_id)
            if paper is None:
                continue
            results[paper_id] = self._assess_quality_in_session(session, paper, profile)
        return results

    @staticmethod
    def _quality_item(
        quality: Mapping[int, EvidenceQualityAssessment],
        paper_id: int,
        *,
        quote: str | None = None,
        claim_key: str | None = None,
        pmid: str | None = None,
    ) -> dict[str, Any]:
        assessment = quality.get(paper_id)
        reference: dict[str, Any] = {"paper_id": paper_id}
        if quote:
            reference["quote_hash"] = quote_hash(quote)
        if claim_key:
            reference["claim_key"] = claim_key
        if pmid:
            reference["pmid"] = pmid
        payload: dict[str, Any] = {
            "paper_id": paper_id,
            "quality_score": assessment.score if assessment is not None else 0.0,
            "retracted": bool(
                assessment is not None and assessment.inputs.get("retraction_status") == "retracted"
            ),
            "metadata_conflict": bool(
                assessment is not None and "study_metadata_conflict" in assessment.warnings
            ),
            "reference": reference,
        }
        if quote:
            payload["quote_hash"] = quote_hash(quote)
        if claim_key:
            payload["claim_key"] = claim_key
        if pmid:
            payload["pmid"] = pmid
        return payload

    @staticmethod
    def _paper_pmid(papers: Mapping[int, Paper], document_id: int) -> str | None:
        paper = papers.get(int(document_id))
        return paper.pmid if paper is not None else None

    def _persist_conflict(
        self,
        session: Session,
        assessment: ConflictSeverityAssessment,
    ) -> ConflictSeverityAssessment:
        existing = session.scalar(
            select(ConflictSeverityRow).where(
                ConflictSeverityRow.target_kind == assessment.target_kind,
                ConflictSeverityRow.target_id == assessment.target_id,
                ConflictSeverityRow.scoring_profile_hash == assessment.scoring_profile_hash,
                ConflictSeverityRow.inputs_hash == assessment.inputs_hash,
            )
        )
        if existing is not None:
            return _conflict_from_row(existing)
        inputs_payload = dict(assessment.inputs)
        inputs_payload["side_assessments"] = [
            side.model_dump(mode="json") for side in assessment.side_assessments
        ]
        row = ConflictSeverityRow(
            id=str(uuid4()),
            target_kind=assessment.target_kind,
            target_id=assessment.target_id,
            subject_key=assessment.subject_key,
            scope_key=assessment.scope_key,
            profile_name=assessment.profile_name,
            profile_version=assessment.profile_version,
            scoring_profile_hash=assessment.scoring_profile_hash,
            inputs_hash=assessment.inputs_hash,
            severity=assessment.severity,
            severity_score=assessment.severity_score,
            support_score=assessment.support_score,
            oppose_score=assessment.oppose_score,
            components=[item.model_dump(mode="json") for item in assessment.components],
            disagreement_summary=assessment.disagreement_summary,
            inputs=inputs_payload,
            missing_inputs=assessment.missing_inputs,
            warnings=assessment.warnings,
            created_at=self._now(),
        )
        session.add(row)
        session.flush()
        return _conflict_from_row(row)

    def assess_conflicts(
        self,
        run_id: str,
        *,
        local: bool = False,
        domain_profile: str | None = None,
        force: bool = False,
    ) -> list[ConflictSeverityAssessment]:
        """Compute/cache conflict severity assessments for a run's contradictions."""
        del force
        with session_scope(self._engine) as session:
            profile = resolve_domain_profile(
                domain_profile or ("engineering" if local else "biomedical")
            )
            assessments: list[ConflictSeverityAssessment] = []
            if local:
                local_run = LocalRunRepository(session).get(run_id)
                if local_run is None:
                    raise CalibrationError(f"local run not found: {run_id}", code="run_not_found")
                report = local_run.report if isinstance(local_run.report, Mapping) else {}
                raw_patterns = report.get("patterns")
                pattern_list = raw_patterns if isinstance(raw_patterns, list) else []
                contradiction_patterns = [
                    item
                    for item in pattern_list
                    if isinstance(item, Mapping) and item.get("kind") == "contradiction"
                ]
                doc_ids: list[int] = []
                for pattern in contradiction_patterns:
                    for evidence in pattern.get("evidence") or []:
                        if isinstance(evidence, Mapping) and isinstance(
                            evidence.get("document_id"), int
                        ):
                            doc_ids.append(int(evidence["document_id"]))
                quality = self._quality_for_items(session, doc_ids, profile)
                for pattern in contradiction_patterns:
                    support: list[dict[str, Any]] = []
                    oppose: list[dict[str, Any]] = []
                    for evidence in pattern.get("evidence") or []:
                        if not isinstance(evidence, Mapping):
                            continue
                        document_id = evidence.get("document_id")
                        if not isinstance(document_id, int):
                            continue
                        role = str(evidence.get("role") or "").casefold()
                        effective = str(evidence.get("effective_polarity") or "").casefold()
                        side = (
                            "supporting"
                            if role == "positive" or effective == "positive"
                            else "opposing"
                            if role == "negative" or effective == "negative"
                            else None
                        )
                        if side is None:
                            continue
                        item = self._quality_item(
                            quality,
                            document_id,
                            quote=str(evidence.get("quote") or "") or None,
                            claim_key=str(evidence.get("claim_key"))
                            if evidence.get("claim_key")
                            else None,
                        )
                        (support if side == "supporting" else oppose).append(item)
                    metadata_conflict = any(
                        "study_metadata_conflict" in assessment.warnings
                        for assessment in quality.values()
                    )
                    missing = sorted(
                        {
                            f"paper:{paper_id}:{field}"
                            for paper_id, assessment in quality.items()
                            for field in assessment.missing_inputs
                        }
                    )
                    assessment = assess_conflict_severity(
                        target_kind="pattern",
                        target_id=str(pattern.get("pattern_id") or "contradiction"),
                        subject_key=f"{pattern.get('subject')}|{pattern.get('object')}",
                        scope_key=f"local_run:{run_id}",
                        supporting=support,
                        opposing=oppose,
                        profile=profile,
                        missing_inputs=missing,
                        metadata_conflict=metadata_conflict,
                    )
                    assessments.append(self._persist_conflict(session, assessment))
            else:
                pipeline_run = RunRepository(session).get(run_id)
                if pipeline_run is None:
                    raise CalibrationError(f"run not found: {run_id}", code="run_not_found")
                run_repo = RunRepository(session)
                paper_ids = sorted(set(run_repo.get_paper_ids(run_id)) or set())
                papers = {paper.id: paper for paper in PaperRepository(session).get_many(paper_ids)}
                claims = (
                    LocalKnowledgeRepository(session).get_claims(paper_ids) if paper_ids else []
                )
                groups: dict[tuple[str, str], dict[str, list[Any]]] = {}
                for claim in claims:
                    subject = normalize_claim_part(claim.subject)
                    obj = normalize_claim_part(claim.object)
                    if not subject or not obj or subject == obj:
                        continue
                    polarity = effective_claim_polarity(claim, profile)
                    if polarity not in {"positive", "negative"}:
                        continue
                    group = groups.setdefault((subject, obj), {"positive": [], "negative": []})
                    group[polarity].append(claim)
                quality = self._quality_for_items(session, paper_ids, profile)
                for (subject, obj), group in sorted(groups.items()):
                    if not group["positive"] or not group["negative"]:
                        continue
                    support = [
                        self._quality_item(
                            quality,
                            int(claim.document_id),
                            quote=claim.evidence_quote,
                            claim_key=claim.claim_key or None,
                            pmid=CalibrationService._paper_pmid(papers, int(claim.document_id)),
                        )
                        for claim in sorted(
                            group["positive"],
                            key=lambda c: (
                                int(c.document_id),
                                int(c.chunk_index),
                                c.claim_key,
                                c.evidence_quote,
                            ),
                        )
                    ]
                    oppose = [
                        self._quality_item(
                            quality,
                            int(claim.document_id),
                            quote=claim.evidence_quote,
                            claim_key=claim.claim_key or None,
                            pmid=CalibrationService._paper_pmid(papers, int(claim.document_id)),
                        )
                        for claim in sorted(
                            group["negative"],
                            key=lambda c: (
                                int(c.document_id),
                                int(c.chunk_index),
                                c.claim_key,
                                c.evidence_quote,
                            ),
                        )
                    ]
                    missing = sorted(
                        {
                            f"paper:{paper_id}:{field}"
                            for paper_id, assessment in quality.items()
                            for field in assessment.missing_inputs
                        }
                    )
                    assessment = assess_conflict_severity(
                        target_kind="pair",
                        target_id=f"pair:{subject}|{obj}",
                        subject_key=f"{subject}|{obj}",
                        scope_key=f"pipeline_run:{run_id}",
                        supporting=support,
                        opposing=oppose,
                        profile=profile,
                        missing_inputs=missing,
                        metadata_conflict=any(
                            "study_metadata_conflict" in quality_item.warnings
                            for quality_item in quality.values()
                        ),
                    )
                    assessments.append(self._persist_conflict(session, assessment))
            assessments.sort(key=lambda item: (item.target_kind, item.target_id))
            return assessments

    def _persist_falsification(
        self,
        session: Session,
        summary: FalsificationSummary,
    ) -> FalsificationSummary:
        existing = session.scalar(
            select(FalsificationSummaryRow).where(
                FalsificationSummaryRow.subject_kind == summary.subject_kind,
                FalsificationSummaryRow.subject_id == summary.subject_id,
                FalsificationSummaryRow.scoring_profile_hash == summary.scoring_profile_hash,
                FalsificationSummaryRow.inputs_hash == summary.inputs_hash,
            )
        )
        if existing is not None:
            return summary
        row = FalsificationSummaryRow(
            id=str(uuid4()),
            subject_kind=summary.subject_kind,
            subject_id=summary.subject_id,
            scope_key=summary.scope_key,
            scoring_profile_hash=summary.scoring_profile_hash,
            inputs_hash=summary.inputs_hash,
            conclusion=summary.conclusion,
            signals=[item.model_dump(mode="json") for item in summary.signals],
            anchors=summary.anchors,
            inputs=summary.inputs,
            warnings=summary.warnings,
            created_at=self._now(),
        )
        session.add(row)
        session.flush()
        return summary

    def falsification_for_paper(
        self,
        paper_id: int,
        *,
        domain_profile: str | None = None,
    ) -> FalsificationSummary:
        """Build/cache a deterministic falsification summary anchored on one paper."""
        with session_scope(self._engine) as session:
            paper = PaperRepository(session).get(paper_id)
            if paper is None:
                raise CalibrationError(f"paper not found: {paper_id}", code="paper_not_found")
            profile = resolve_domain_profile(domain_profile or "biomedical")
            quality = self._assess_quality_in_session(session, paper, profile)
            unknown_fields = sorted(
                field
                for field in quality.missing_inputs
                if field in {"study_metadata", "pub_year", "retraction_status", "citation_context"}
            )
            summary = build_falsification_summary(
                subject_kind="paper",
                subject_id=str(paper_id),
                scope_key=f"paper:{paper_id}",
                conclusion=paper.title,
                profile=profile,
                quality_assessments=[quality],
                unknown_fields=unknown_fields,
            )
            return self._persist_falsification(session, summary)

    def falsification_for_run(
        self,
        subject_id: str,
        *,
        local: bool = False,
        domain_profile: str | None = None,
    ) -> FalsificationSummary:
        """Build/cache a deterministic falsification summary for a run or hypothesis."""
        with session_scope(self._engine) as session:
            hypothesis = session.get(Hypothesis, subject_id)
            run_id = subject_id
            if hypothesis is not None:
                run_id = hypothesis.run_id
            if local:
                local_run = LocalRunRepository(session).get(run_id)
                if local_run is None:
                    raise CalibrationError(f"local run not found: {run_id}", code="run_not_found")
                profile = resolve_domain_profile(domain_profile or local_run.domain_profile)
                report = local_run.report if isinstance(local_run.report, Mapping) else {}
                raw_hypotheses = report.get("hypotheses")
                conclusion = local_run.query
                if isinstance(raw_hypotheses, list) and raw_hypotheses:
                    first = raw_hypotheses[0]
                    if isinstance(first, Mapping) and first.get("statement"):
                        conclusion = str(first["statement"])
                document_ids = [
                    int(item) for item in (local_run.document_ids or []) if isinstance(item, int)
                ]
                papers = PaperRepository(session).get_many(document_ids)
                quality = [
                    self._assess_quality_in_session(session, paper, profile) for paper in papers
                ]
                conflicts = self._local_conflict_assessments_in_session(session, local_run, profile)
                local_criteria: list[str] = []
                if isinstance(raw_hypotheses, list) and raw_hypotheses:
                    first = raw_hypotheses[0]
                    if isinstance(first, Mapping) and isinstance(
                        first.get("validation_plan"), list
                    ):
                        local_criteria = [
                            str(item) for item in first["validation_plan"] if str(item).strip()
                        ][:3]
                unknown_fields = sorted(
                    {
                        field
                        for assessment in quality
                        for field in assessment.missing_inputs
                        if field
                        in {"study_metadata", "pub_year", "retraction_status", "citation_context"}
                    }
                )
                summary = build_falsification_summary(
                    subject_kind="hypothesis",
                    subject_id=subject_id,
                    scope_key=f"local_run:{run_id}",
                    conclusion=conclusion,
                    profile=profile,
                    confidence_score=None,
                    quality_assessments=quality,
                    conflict_assessment=conflicts[0] if conflicts else None,
                    unknown_fields=unknown_fields,
                    falsification_criteria=local_criteria,
                )
                return self._persist_falsification(session, summary)
            pipeline_run = RunRepository(session).get(run_id)
            if pipeline_run is None:
                raise CalibrationError(f"run not found: {run_id}", code="run_not_found")
            profile = resolve_domain_profile(domain_profile or "biomedical")
            conclusion = f"{pipeline_run.entity_a_text} -> {pipeline_run.entity_c_text}"
            confidence_score: float | None = None
            criteria: list[str] = []
            if hypothesis is None:
                hypotheses = HypothesisRepository(session).list_for_run(run_id)
                hypothesis = hypotheses[-1] if hypotheses else None
            if hypothesis is not None:
                conclusion = hypothesis.hypothesis_text
                if hypothesis.confidence_score is not None:
                    confidence_score = float(hypothesis.confidence_score)
                dossier = hypothesis.dossier if isinstance(hypothesis.dossier, Mapping) else {}
                protocol = dossier.get("experimental_protocol")
                if isinstance(protocol, Mapping):
                    raw_criteria = protocol.get("falsification_criteria")
                    if isinstance(raw_criteria, list):
                        for item in raw_criteria:
                            if isinstance(item, Mapping) and item.get("criterion"):
                                criteria.append(str(item["criterion"]))
                            elif isinstance(item, str):
                                criteria.append(item)
            paper_ids = sorted(set(RunRepository(session).get_paper_ids(run_id) or []))
            papers = PaperRepository(session).get_many(paper_ids)
            quality = [self._assess_quality_in_session(session, paper, profile) for paper in papers]
            conflicts = self._pipeline_conflict_assessments_in_session(
                session, run_id, profile, papers
            )
            unknown_fields = sorted(
                {
                    field
                    for assessment in quality
                    for field in assessment.missing_inputs
                    if field
                    in {"study_metadata", "pub_year", "retraction_status", "citation_context"}
                }
            )
            summary = build_falsification_summary(
                subject_kind="hypothesis",
                subject_id=subject_id,
                scope_key=f"pipeline_run:{run_id}",
                conclusion=conclusion,
                profile=profile,
                confidence_score=confidence_score,
                quality_assessments=quality,
                conflict_assessment=conflicts[0] if conflicts else None,
                unknown_fields=unknown_fields,
                falsification_criteria=criteria,
            )
            return self._persist_falsification(session, summary)

    def _local_conflict_assessments_in_session(
        self,
        session: Session,
        run: LocalRun,
        profile: DomainProfile,
    ) -> list[ConflictSeverityAssessment]:
        report = run.report if isinstance(run.report, Mapping) else {}
        raw_patterns = report.get("patterns")
        patterns = (
            [
                item
                for item in raw_patterns
                if isinstance(item, Mapping) and item.get("kind") == "contradiction"
            ]
            if isinstance(raw_patterns, list)
            else []
        )
        doc_ids = [
            int(evidence["document_id"])
            for pattern in patterns
            for evidence in (pattern.get("evidence") or [])
            if isinstance(evidence, Mapping) and isinstance(evidence.get("document_id"), int)
        ]
        quality = self._quality_for_items(session, doc_ids, profile)
        results: list[ConflictSeverityAssessment] = []
        for pattern in patterns:
            support: list[dict[str, Any]] = []
            oppose: list[dict[str, Any]] = []
            for evidence in pattern.get("evidence") or []:
                if not isinstance(evidence, Mapping):
                    continue
                document_id = evidence.get("document_id")
                if not isinstance(document_id, int):
                    continue
                role = str(evidence.get("role") or "").casefold()
                effective = str(evidence.get("effective_polarity") or "").casefold()
                side = (
                    "supporting"
                    if role == "positive" or effective == "positive"
                    else "opposing"
                    if role == "negative" or effective == "negative"
                    else None
                )
                if side is None:
                    continue
                item = self._quality_item(
                    quality,
                    document_id,
                    quote=str(evidence.get("quote") or "") or None,
                    claim_key=str(evidence.get("claim_key")) if evidence.get("claim_key") else None,
                )
                (support if side == "supporting" else oppose).append(item)
            results.append(
                assess_conflict_severity(
                    target_kind="pattern",
                    target_id=str(pattern.get("pattern_id") or "contradiction"),
                    subject_key=f"{pattern.get('subject')}|{pattern.get('object')}",
                    scope_key=f"local_run:{run.id}",
                    supporting=support,
                    opposing=oppose,
                    profile=profile,
                    missing_inputs=sorted(
                        {
                            f"paper:{paper_id}:{field}"
                            for paper_id, assessment in quality.items()
                            for field in assessment.missing_inputs
                        }
                    ),
                    metadata_conflict=any(
                        "study_metadata_conflict" in assessment.warnings
                        for assessment in quality.values()
                    ),
                )
            )
        return results

    def _pipeline_conflict_assessments_in_session(
        self,
        session: Session,
        run_id: str,
        profile: DomainProfile,
        papers: Sequence[Paper],
    ) -> list[ConflictSeverityAssessment]:
        paper_ids = [int(paper.id) for paper in papers]
        paper_by_id = {int(paper.id): paper for paper in papers}
        claims = LocalKnowledgeRepository(session).get_claims(paper_ids) if paper_ids else []
        groups: dict[tuple[str, str], dict[str, list[Any]]] = {}
        for claim in claims:
            subject = normalize_claim_part(claim.subject)
            obj = normalize_claim_part(claim.object)
            if not subject or not obj or subject == obj:
                continue
            polarity = effective_claim_polarity(claim, profile)
            if polarity not in {"positive", "negative"}:
                continue
            groups.setdefault((subject, obj), {"positive": [], "negative": []})[polarity].append(
                claim
            )
        quality = self._quality_for_items(session, paper_ids, profile)
        results: list[ConflictSeverityAssessment] = []
        for (subject, obj), group in sorted(groups.items()):
            if not group["positive"] or not group["negative"]:
                continue

            def _items(claims: list[Any]) -> list[dict[str, Any]]:
                return [
                    self._quality_item(
                        quality,
                        int(claim.document_id),
                        quote=claim.evidence_quote,
                        claim_key=claim.claim_key or None,
                        pmid=CalibrationService._paper_pmid(paper_by_id, int(claim.document_id)),
                    )
                    for claim in sorted(
                        claims,
                        key=lambda c: (
                            int(c.document_id),
                            int(c.chunk_index),
                            c.claim_key,
                            c.evidence_quote,
                        ),
                    )
                ]

            results.append(
                assess_conflict_severity(
                    target_kind="pair",
                    target_id=f"pair:{subject}|{obj}",
                    subject_key=f"{subject}|{obj}",
                    scope_key=f"pipeline_run:{run_id}",
                    supporting=_items(group["positive"]),
                    opposing=_items(group["negative"]),
                    profile=profile,
                    missing_inputs=sorted(
                        {
                            f"paper:{paper_id}:{field}"
                            for paper_id, assessment in quality.items()
                            for field in assessment.missing_inputs
                        }
                    ),
                    metadata_conflict=any(
                        "study_metadata_conflict" in assessment.warnings
                        for assessment in quality.values()
                    ),
                )
            )
        return results


def create_calibration_service(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
) -> CalibrationService:
    if engine is not None:
        return CalibrationService(engine=engine)
    resolved = settings or get_settings()
    ensure_runtime_dirs(resolved)
    run_migrations(resolved.db.url)
    return CalibrationService(engine=create_db_engine(resolved.db.url))


__all__ = [
    "CalibrationError",
    "CalibrationListView",
    "CalibrationService",
    "create_calibration_service",
]
