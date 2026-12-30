"""Project/collection-scoped longitudinal claim ledger and review history."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from synapse.config import Settings, ensure_runtime_dirs, get_settings
from synapse.core.audit import sha256_json
from synapse.core.evidence import compute_claim_key, normalize_claim_part, quote_hash
from synapse.db.base import ClaimLinkRole, ClaimStance, ClaimStatus, utcnow
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import (
    ClaimEvidence,
    Collection,
    CollectionLocalRun,
    CollectionPaper,
    CollectionRun,
    DocumentClaim,
    Hypothesis,
    LedgerClaim,
    LedgerClaimEvidence,
    LedgerClaimLink,
    LedgerClaimStatusEvent,
    LocalRun,
    Note,
    Paper,
    Run,
    RunPaper,
    SavedPaper,
)

ClaimStatusValue = Literal["proposed", "supported", "contested", "validated", "rejected", "stale"]
ClaimStanceValue = Literal["supporting", "opposing", "context"]
ClaimLinkRoleValue = Literal["supporting", "opposing", "context", "reference"]
ClaimTargetKindValue = Literal["saved_paper", "paper", "run", "local_run", "hypothesis", "pattern"]

ALLOWED_STATUS_TRANSITIONS: dict[str, frozenset[str]] = {
    "proposed": frozenset({"supported", "contested", "validated", "rejected", "stale"}),
    "supported": frozenset({"contested", "validated", "rejected", "stale"}),
    "contested": frozenset({"supported", "validated", "rejected", "stale"}),
    "validated": frozenset({"contested", "rejected", "stale"}),
    "rejected": frozenset({"contested", "stale"}),
    "stale": frozenset({"proposed", "supported", "contested", "validated", "rejected"}),
}


class ClaimLedgerError(Exception):
    """Structured claim ledger error with a stable code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_argument",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClaimEvidenceView(_StrictModel):
    id: str
    document_claim_id: int
    claim_evidence_id: int | None = None
    stance: str
    rationale: str | None = None
    document_id: int
    chunk_index: int
    quote: str
    quote_hash: str
    page: int | None = None
    created_at: str


class ClaimLinkView(_StrictModel):
    id: str
    target_kind: str
    target_id: str
    role: str
    saved_paper_id: str | None = None
    paper_id: int | None = None
    run_id: str | None = None
    local_run_id: str | None = None
    hypothesis_id: str | None = None
    pattern_id: str | None = None
    link_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class ClaimNoteView(_StrictModel):
    id: str
    title: str | None = None
    body: str
    created_at: str
    updated_at: str


class ClaimStatusEventView(_StrictModel):
    id: str
    sequence: int
    from_status: str | None = None
    to_status: str
    reason: str
    reviewer: str
    evidence_counts: dict[str, int] = Field(default_factory=dict)
    evidence_state_hash: str
    previous_event_hash: str | None = None
    event_hash: str
    created_at: str


class ClaimSummary(_StrictModel):
    id: str
    collection_id: str
    claim_key: str
    subject: str
    predicate: str
    object: str
    subject_normalized: str
    predicate_normalized: str
    object_normalized: str
    polarity: str
    qualifiers: list[str] = Field(default_factory=list)
    status: str
    status_changed_at: str
    evidence_state_hash: str
    created_at: str
    updated_at: str
    supporting_count: int = 0
    opposing_count: int = 0
    context_count: int = 0
    note_count: int = 0
    evidence_count: int = 0
    link_count: int = 0
    evidence_counts: dict[str, int] = Field(default_factory=dict)


class ClaimDetail(_StrictModel):
    claim: ClaimSummary
    evidence: list[ClaimEvidenceView] = Field(default_factory=list)
    links: list[ClaimLinkView] = Field(default_factory=list)
    notes: list[ClaimNoteView] = Field(default_factory=list)
    status_history: list[ClaimStatusEventView] = Field(default_factory=list)
    history_verified: bool = True


class ClaimHistoryVerification(_StrictModel):
    claim_id: str
    verified: bool
    event_count: int = 0
    errors: list[str] = Field(default_factory=list)


class ClaimSyncSummary(_StrictModel):
    collection_id: str
    processed_document_claims: int = 0
    created_claims: int = 0
    existing_claims: int = 0
    evidence_links_added: int = 0
    run_links_added: int = 0
    pattern_links_added: int = 0


class ClaimReconcileSummary(_StrictModel):
    collection_id: str
    checked_claims: int = 0
    stale_marked: int = 0
    stale_claim_ids: list[str] = Field(default_factory=list)


class ClaimLedgerService:
    """Canonical claim ledger, links, status transitions, and review history."""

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
            raise ValueError("claim ledger clock must return timezone-aware datetimes")
        return value.astimezone(UTC)

    @staticmethod
    def _require_claim(session: Session, claim_id: str) -> LedgerClaim:
        claim = session.get(LedgerClaim, claim_id)
        if claim is None:
            raise ClaimLedgerError(f"claim not found: {claim_id}", code="claim_not_found")
        return claim

    @staticmethod
    def _require_active_collection(session: Session, collection_id: str) -> Collection:
        collection = session.get(Collection, collection_id)
        if collection is None:
            raise ClaimLedgerError(
                f"collection not found: {collection_id}", code="collection_not_found"
            )
        if collection.archived_at is not None:
            raise ClaimLedgerError(
                f"collection is archived: {collection_id}", code="collection_archived"
            )
        return collection

    @staticmethod
    def _canonicalize(
        subject: str,
        predicate: str,
        object_: str,
        polarity: str = "positive",
        qualifiers: Sequence[str] = (),
    ) -> tuple[str, str, str, str, str, str, str, list[str], str]:
        cleaned_subject = " ".join(subject.split()).strip()
        cleaned_predicate = " ".join(predicate.split()).strip()
        cleaned_object = " ".join(object_.split()).strip()
        if not cleaned_subject or not cleaned_predicate or not cleaned_object:
            raise ClaimLedgerError(
                "subject, predicate, and object must not be empty",
                code="invalid_argument",
            )
        if len(cleaned_subject) > 500 or len(cleaned_predicate) > 200 or len(cleaned_object) > 500:
            raise ClaimLedgerError("claim fields exceed maximum length", code="invalid_argument")
        cleaned_polarity = polarity.strip().casefold() or "positive"
        if cleaned_polarity not in {"positive", "negative", "neutral", "mixed"}:
            raise ClaimLedgerError(f"invalid claim polarity: {polarity}", code="invalid_argument")
        cleaned_qualifiers = sorted(
            {normalize_claim_part(str(item)) for item in qualifiers if str(item).strip()}
        )
        subject_norm = normalize_claim_part(cleaned_subject)
        predicate_norm = normalize_claim_part(cleaned_predicate)
        object_norm = normalize_claim_part(cleaned_object)
        claim_key = compute_claim_key(
            subject=subject_norm,
            predicate=predicate_norm,
            object=object_norm,
            polarity=cleaned_polarity,
            qualifiers=cleaned_qualifiers,
        )
        return (
            cleaned_subject,
            cleaned_predicate,
            cleaned_object,
            subject_norm,
            predicate_norm,
            object_norm,
            cleaned_polarity,
            cleaned_qualifiers,
            claim_key,
        )

    @staticmethod
    def _counts(session: Session, claim_id: str) -> dict[str, int]:
        counts = {
            "supporting": 0,
            "opposing": 0,
            "context": 0,
            "notes": 0,
            "evidence": 0,
            "links": 0,
        }
        for stance, count in session.execute(
            select(LedgerClaimEvidence.stance, func.count())
            .where(LedgerClaimEvidence.ledger_claim_id == claim_id)
            .group_by(LedgerClaimEvidence.stance)
        ).all():
            counts[str(stance)] = counts.get(str(stance), 0) + int(count)
            counts["evidence"] += int(count)
        for role, count in session.execute(
            select(LedgerClaimLink.role, func.count())
            .where(LedgerClaimLink.ledger_claim_id == claim_id)
            .group_by(LedgerClaimLink.role)
        ).all():
            if str(role) in {"supporting", "opposing", "context"}:
                counts[str(role)] = counts.get(str(role), 0) + int(count)
            counts["links"] += int(count)
        counts["notes"] = int(
            session.scalar(
                select(func.count()).select_from(Note).where(Note.ledger_claim_id == claim_id)
            )
            or 0
        )
        return counts

    @staticmethod
    def _evidence_snapshot(session: Session, claim_id: str) -> tuple[str, dict[str, int]]:
        evidence_rows = list(
            session.scalars(
                select(LedgerClaimEvidence)
                .where(LedgerClaimEvidence.ledger_claim_id == claim_id)
                .order_by(LedgerClaimEvidence.id)
            )
        )
        link_rows = list(
            session.scalars(
                select(LedgerClaimLink)
                .where(LedgerClaimLink.ledger_claim_id == claim_id)
                .order_by(LedgerClaimLink.id)
            )
        )
        payload = {
            "evidence": [
                {
                    "document_claim_id": row.document_claim_id,
                    "claim_evidence_id": row.claim_evidence_id,
                    "stance": row.stance,
                }
                for row in evidence_rows
            ],
            "links": [
                {
                    "target_kind": row.target_kind,
                    "role": row.role,
                    "saved_paper_id": row.saved_paper_id,
                    "paper_id": row.paper_id,
                    "run_id": row.run_id,
                    "local_run_id": row.local_run_id,
                    "hypothesis_id": row.hypothesis_id,
                    "pattern_id": row.pattern_id,
                }
                for row in link_rows
            ],
        }
        counts = ClaimLedgerService._counts(session, claim_id)
        return sha256_json(payload), counts

    def _refresh_state(self, session: Session, claim: LedgerClaim) -> tuple[str, dict[str, int]]:
        state_hash, counts = self._evidence_snapshot(session, claim.id)
        claim.evidence_state_hash = state_hash
        claim.updated_at = self._now()
        session.flush()
        return state_hash, counts

    @staticmethod
    def _event_hash(
        *,
        claim_id: str,
        sequence: int,
        from_status: str | None,
        to_status: str,
        reason: str,
        reviewer: str,
        evidence_counts: dict[str, int],
        evidence_state_hash: str,
        previous_event_hash: str | None,
    ) -> str:
        return sha256_json(
            {
                "claim_id": claim_id,
                "sequence": sequence,
                "from_status": from_status,
                "to_status": to_status,
                "reason": reason,
                "reviewer": reviewer,
                "evidence_counts": dict(sorted(evidence_counts.items())),
                "evidence_state_hash": evidence_state_hash,
                "previous_event_hash": previous_event_hash,
            }
        )

    def _append_event(
        self,
        session: Session,
        claim: LedgerClaim,
        *,
        from_status: str | None,
        to_status: str,
        reason: str,
        reviewer: str,
        evidence_counts: dict[str, int],
        evidence_state_hash: str,
        created_at: datetime,
    ) -> LedgerClaimStatusEvent:
        last = session.scalar(
            select(LedgerClaimStatusEvent)
            .where(LedgerClaimStatusEvent.ledger_claim_id == claim.id)
            .order_by(LedgerClaimStatusEvent.sequence.desc())
            .limit(1)
        )
        sequence = (last.sequence + 1) if last is not None else 1
        previous_hash = last.event_hash if last is not None else None
        event_hash = self._event_hash(
            claim_id=claim.id,
            sequence=sequence,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            reviewer=reviewer,
            evidence_counts=evidence_counts,
            evidence_state_hash=evidence_state_hash,
            previous_event_hash=previous_hash,
        )
        event = LedgerClaimStatusEvent(
            id=str(uuid4()),
            ledger_claim_id=claim.id,
            sequence=sequence,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            reviewer=reviewer,
            evidence_counts=dict(sorted(evidence_counts.items())),
            evidence_state_hash=evidence_state_hash,
            previous_event_hash=previous_hash,
            event_hash=event_hash,
            created_at=created_at,
        )
        session.add(event)
        session.flush()
        return event

    def _verify_events(
        self, claim_id: str, events: Sequence[LedgerClaimStatusEvent]
    ) -> ClaimHistoryVerification:
        errors: list[str] = []
        previous_hash: str | None = None
        for expected_sequence, event in enumerate(events, start=1):
            if event.sequence != expected_sequence:
                errors.append(f"sequence gap: expected {expected_sequence}, found {event.sequence}")
            if event.previous_event_hash != previous_hash:
                errors.append(f"previous hash mismatch at sequence {event.sequence}")
            expected_hash = self._event_hash(
                claim_id=claim_id,
                sequence=event.sequence,
                from_status=event.from_status,
                to_status=event.to_status,
                reason=event.reason,
                reviewer=event.reviewer,
                evidence_counts={str(k): int(v) for k, v in (event.evidence_counts or {}).items()},
                evidence_state_hash=event.evidence_state_hash,
                previous_event_hash=event.previous_event_hash,
            )
            if event.event_hash != expected_hash:
                errors.append(f"event hash mismatch at sequence {event.sequence}")
            previous_hash = event.event_hash
        return ClaimHistoryVerification(
            claim_id=claim_id,
            verified=not errors,
            event_count=len(events),
            errors=errors,
        )

    def _summary(self, session: Session, claim: LedgerClaim) -> ClaimSummary:
        counts = self._counts(session, claim.id)
        return ClaimSummary(
            id=claim.id,
            collection_id=claim.collection_id,
            claim_key=claim.claim_key,
            subject=claim.subject,
            predicate=claim.predicate,
            object=claim.object,
            subject_normalized=claim.subject_normalized,
            predicate_normalized=claim.predicate_normalized,
            object_normalized=claim.object_normalized,
            polarity=claim.polarity,
            qualifiers=list(claim.qualifiers or []),
            status=claim.status,
            status_changed_at=claim.status_changed_at.isoformat(),
            evidence_state_hash=claim.evidence_state_hash,
            created_at=claim.created_at.isoformat(),
            updated_at=claim.updated_at.isoformat(),
            supporting_count=counts.get("supporting", 0),
            opposing_count=counts.get("opposing", 0),
            context_count=counts.get("context", 0),
            note_count=counts.get("notes", 0),
            evidence_count=counts.get("evidence", 0),
            link_count=counts.get("links", 0),
            evidence_counts=counts,
        )

    def _detail(self, session: Session, claim: LedgerClaim) -> ClaimDetail:
        evidence_views: list[ClaimEvidenceView] = []
        evidence_rows = list(
            session.scalars(
                select(LedgerClaimEvidence)
                .where(LedgerClaimEvidence.ledger_claim_id == claim.id)
                .order_by(LedgerClaimEvidence.created_at, LedgerClaimEvidence.id)
            )
        )
        for row in evidence_rows:
            doc_claim = session.get(DocumentClaim, row.document_claim_id)
            span = (
                session.get(ClaimEvidence, row.claim_evidence_id) if row.claim_evidence_id else None
            )
            quote = (
                span.quote if span is not None else (doc_claim.evidence_quote if doc_claim else "")
            )
            hash_value = span.quote_hash if span is not None else quote_hash(quote)
            document_id = doc_claim.document_id if doc_claim is not None else 0
            chunk_index = (
                span.chunk_index
                if span is not None
                else (doc_claim.chunk_index if doc_claim else 0)
            )
            evidence_views.append(
                ClaimEvidenceView(
                    id=row.id,
                    document_claim_id=row.document_claim_id,
                    claim_evidence_id=row.claim_evidence_id,
                    stance=row.stance,
                    rationale=row.rationale,
                    document_id=document_id,
                    chunk_index=chunk_index,
                    quote=quote,
                    quote_hash=hash_value,
                    page=span.page if span is not None else None,
                    created_at=row.created_at.isoformat(),
                )
            )
        link_views: list[ClaimLinkView] = []
        link_rows = list(
            session.scalars(
                select(LedgerClaimLink)
                .where(LedgerClaimLink.ledger_claim_id == claim.id)
                .order_by(LedgerClaimLink.created_at, LedgerClaimLink.id)
            )
        )
        for link in link_rows:
            if link.target_kind == "saved_paper":
                target_id = str(link.saved_paper_id)
            elif link.target_kind == "paper":
                target_id = str(link.paper_id)
            elif link.target_kind == "run":
                target_id = str(link.run_id)
            elif link.target_kind == "local_run":
                target_id = str(link.local_run_id)
            elif link.target_kind == "hypothesis":
                target_id = str(link.hypothesis_id)
            else:
                target_id = f"{link.local_run_id}:{link.pattern_id}"
            link_views.append(
                ClaimLinkView(
                    id=link.id,
                    target_kind=link.target_kind,
                    target_id=target_id,
                    role=link.role,
                    saved_paper_id=link.saved_paper_id,
                    paper_id=link.paper_id,
                    run_id=link.run_id,
                    local_run_id=link.local_run_id,
                    hypothesis_id=link.hypothesis_id,
                    pattern_id=link.pattern_id,
                    link_metadata=dict(link.link_metadata or {}),
                    created_at=link.created_at.isoformat(),
                )
            )
        note_rows = list(
            session.scalars(
                select(Note)
                .where(Note.ledger_claim_id == claim.id)
                .order_by(Note.created_at, Note.id)
            )
        )
        events = list(
            session.scalars(
                select(LedgerClaimStatusEvent)
                .where(LedgerClaimStatusEvent.ledger_claim_id == claim.id)
                .order_by(LedgerClaimStatusEvent.sequence)
            )
        )
        history_verification = self._verify_events(claim.id, events)
        return ClaimDetail(
            claim=self._summary(session, claim),
            evidence=evidence_views,
            links=link_views,
            notes=[
                ClaimNoteView(
                    id=note.id,
                    title=note.title,
                    body=note.body,
                    created_at=note.created_at.isoformat(),
                    updated_at=note.updated_at.isoformat(),
                )
                for note in note_rows
            ],
            status_history=[
                ClaimStatusEventView(
                    id=event.id,
                    sequence=event.sequence,
                    from_status=event.from_status,
                    to_status=event.to_status,
                    reason=event.reason,
                    reviewer=event.reviewer,
                    evidence_counts={
                        str(k): int(v) for k, v in (event.evidence_counts or {}).items()
                    },
                    evidence_state_hash=event.evidence_state_hash,
                    previous_event_hash=event.previous_event_hash,
                    event_hash=event.event_hash,
                    created_at=event.created_at.isoformat(),
                )
                for event in events
            ],
            history_verified=history_verification.verified,
        )

    def create_claim(
        self,
        collection_id: str,
        *,
        subject: str,
        predicate: str,
        object_: str,
        polarity: str = "positive",
        qualifiers: Sequence[str] = (),
        reviewer: str = "local",
        reason: str = "claim created",
    ) -> ClaimDetail:
        (
            cleaned_subject,
            cleaned_predicate,
            cleaned_object,
            subject_norm,
            predicate_norm,
            object_norm,
            cleaned_polarity,
            cleaned_qualifiers,
            claim_key,
        ) = self._canonicalize(subject, predicate, object_, polarity, qualifiers)
        now = self._now()
        with session_scope(self._engine) as session:
            self._require_active_collection(session, collection_id)
            existing = session.scalar(
                select(LedgerClaim).where(
                    LedgerClaim.collection_id == collection_id,
                    LedgerClaim.claim_key == claim_key,
                )
            )
            if existing is not None:
                raise ClaimLedgerError(
                    f"claim already exists in collection: {existing.id}",
                    code="claim_conflict",
                    details={"existing_claim_id": existing.id, "claim_key": claim_key},
                )
            claim = LedgerClaim(
                id=str(uuid4()),
                collection_id=collection_id,
                claim_key=claim_key,
                subject=cleaned_subject,
                predicate=cleaned_predicate,
                object=cleaned_object,
                subject_normalized=subject_norm,
                predicate_normalized=predicate_norm,
                object_normalized=object_norm,
                polarity=cleaned_polarity,
                qualifiers=cleaned_qualifiers,
                status="proposed",
                status_changed_at=now,
                evidence_state_hash="",
                created_at=now,
                updated_at=now,
            )
            session.add(claim)
            session.flush()
            state_hash, counts = self._refresh_state(session, claim)
            self._append_event(
                session,
                claim,
                from_status=None,
                to_status="proposed",
                reason=reason.strip() or "claim created",
                reviewer=reviewer.strip() or "local",
                evidence_counts=counts,
                evidence_state_hash=state_hash,
                created_at=now,
            )
            return self._detail(session, claim)

    def get_claim(self, claim_id: str) -> ClaimDetail:
        with session_scope(self._engine) as session:
            claim = self._require_claim(session, claim_id)
            return self._detail(session, claim)

    def list_claims(
        self,
        collection_id: str,
        *,
        status: str | None = None,
        query: str | None = None,
        has_opposing: bool | None = None,
        include_archived: bool = False,
        limit: int = 100,
    ) -> list[ClaimSummary]:
        bounded_limit = max(1, min(int(limit), 500))
        with session_scope(self._engine) as session:
            collection = session.get(Collection, collection_id)
            if collection is None:
                raise ClaimLedgerError(
                    f"collection not found: {collection_id}", code="collection_not_found"
                )
            if collection.archived_at is not None and not include_archived:
                return []
            stmt = select(LedgerClaim).where(LedgerClaim.collection_id == collection_id)
            if status is not None:
                if status not in {item.value for item in ClaimStatus}:
                    raise ClaimLedgerError(
                        f"invalid claim status: {status}", code="invalid_argument"
                    )
                stmt = stmt.where(LedgerClaim.status == status)
            rows = list(
                session.scalars(stmt.order_by(LedgerClaim.updated_at.desc(), LedgerClaim.id.desc()))
            )
            needle = (query or "").strip().casefold()
            summaries: list[ClaimSummary] = []
            for claim in rows:
                if (
                    needle
                    and needle
                    not in " ".join(
                        [claim.subject, claim.predicate, claim.object, *claim.qualifiers]
                    ).casefold()
                ):
                    continue
                summary = self._summary(session, claim)
                if has_opposing is not None and (summary.opposing_count > 0) != has_opposing:
                    continue
                summaries.append(summary)
                if len(summaries) >= bounded_limit:
                    break
            return summaries

    def verify_history(self, claim_id: str) -> ClaimHistoryVerification:
        with session_scope(self._engine) as session:
            claim = self._require_claim(session, claim_id)
            events = list(
                session.scalars(
                    select(LedgerClaimStatusEvent)
                    .where(LedgerClaimStatusEvent.ledger_claim_id == claim.id)
                    .order_by(LedgerClaimStatusEvent.sequence)
                )
            )
            return self._verify_events(claim.id, events)

    def transition_status(
        self,
        claim_id: str,
        to_status: str,
        *,
        reason: str,
        reviewer: str = "local",
    ) -> ClaimDetail:
        cleaned_to = to_status.strip().casefold()
        valid_statuses = {item.value for item in ClaimStatus}
        if cleaned_to not in valid_statuses:
            raise ClaimLedgerError(
                f"invalid claim status: {to_status}", code="invalid_status_transition"
            )
        cleaned_reason = " ".join(reason.split()).strip()
        if not cleaned_reason:
            raise ClaimLedgerError(
                "status transition requires a non-empty reason",
                code="invalid_status_transition",
            )
        if len(cleaned_reason) > 2000:
            raise ClaimLedgerError(
                "status transition reason exceeds 2000 characters",
                code="invalid_status_transition",
            )
        now = self._now()
        with session_scope(self._engine) as session:
            claim = self._require_claim(session, claim_id)
            self._require_active_collection(session, claim.collection_id)
            allowed = ALLOWED_STATUS_TRANSITIONS.get(claim.status, frozenset())
            if cleaned_to == claim.status or cleaned_to not in allowed:
                raise ClaimLedgerError(
                    f"invalid claim status transition: {claim.status} -> {cleaned_to}",
                    code="invalid_status_transition",
                    details={
                        "from_status": claim.status,
                        "to_status": cleaned_to,
                        "allowed": sorted(allowed),
                    },
                )
            state_hash, counts = self._evidence_snapshot(session, claim.id)
            if cleaned_to == "validated" and (
                counts.get("supporting", 0) < 1 or counts.get("opposing", 0) > 0
            ):
                raise ClaimLedgerError(
                    "claim cannot be validated without supporting evidence and no opposing evidence",
                    code="invalid_status_transition",
                    details={"evidence_counts": counts},
                )
            previous = claim.status
            claim.status = cleaned_to
            claim.status_changed_at = now
            claim.updated_at = now
            claim.evidence_state_hash = state_hash
            session.flush()
            self._append_event(
                session,
                claim,
                from_status=previous,
                to_status=cleaned_to,
                reason=cleaned_reason,
                reviewer=reviewer.strip() or "local",
                evidence_counts=counts,
                evidence_state_hash=state_hash,
                created_at=now,
            )
            return self._detail(session, claim)

    def _paper_in_collection(self, session: Session, collection_id: str, paper_id: int) -> bool:
        saved = session.scalar(select(SavedPaper).where(SavedPaper.paper_id == paper_id))
        if (
            saved is not None
            and session.get(CollectionPaper, (collection_id, saved.id)) is not None
        ):
            return True
        # Allow papers that belong to a pipeline run linked to this collection.
        linked_run_ids = list(
            session.scalars(
                select(CollectionRun.run_id).where(CollectionRun.collection_id == collection_id)
            )
        )
        return bool(
            linked_run_ids
            and session.scalar(
                select(RunPaper.paper_id).where(
                    RunPaper.paper_id == paper_id, RunPaper.run_id.in_(linked_run_ids)
                )
            )
        )

    def _link_context_valid(
        self,
        session: Session,
        collection_id: str,
        target_kind: str,
        *,
        saved_paper_id: str | None = None,
        paper_id: int | None = None,
        run_id: str | None = None,
        local_run_id: str | None = None,
        hypothesis_id: str | None = None,
        pattern_id: str | None = None,
    ) -> None:
        if target_kind == "saved_paper":
            if saved_paper_id is None or session.get(SavedPaper, saved_paper_id) is None:
                raise ClaimLedgerError(
                    f"saved paper not found: {saved_paper_id}", code="claim_link_conflict"
                )
            if session.get(CollectionPaper, (collection_id, saved_paper_id)) is None:
                raise ClaimLedgerError(
                    "saved paper is not in the claim's collection", code="claim_link_conflict"
                )
        elif target_kind == "paper":
            if paper_id is None or session.get(Paper, paper_id) is None:
                raise ClaimLedgerError(f"paper not found: {paper_id}", code="claim_link_conflict")
            if not self._paper_in_collection(session, collection_id, paper_id):
                raise ClaimLedgerError(
                    "paper is not in the claim's collection", code="claim_link_conflict"
                )
        elif target_kind == "run":
            if run_id is None or session.get(Run, run_id) is None:
                raise ClaimLedgerError(f"run not found: {run_id}", code="claim_link_conflict")
            if session.get(CollectionRun, (collection_id, run_id)) is None:
                raise ClaimLedgerError(
                    "run is not linked to the claim's collection", code="claim_link_conflict"
                )
        elif target_kind == "local_run":
            if local_run_id is None or session.get(LocalRun, local_run_id) is None:
                raise ClaimLedgerError(
                    f"local run not found: {local_run_id}", code="claim_link_conflict"
                )
            if session.get(CollectionLocalRun, (collection_id, local_run_id)) is None:
                raise ClaimLedgerError(
                    "local run is not linked to the claim's collection",
                    code="claim_link_conflict",
                )
        elif target_kind == "hypothesis":
            hypothesis = session.get(Hypothesis, hypothesis_id) if hypothesis_id else None
            if hypothesis is None:
                raise ClaimLedgerError(
                    f"hypothesis not found: {hypothesis_id}", code="claim_link_conflict"
                )
            if session.get(CollectionRun, (collection_id, hypothesis.run_id)) is None:
                raise ClaimLedgerError(
                    "hypothesis run is not linked to the claim's collection",
                    code="claim_link_conflict",
                )
        elif target_kind == "pattern":
            if local_run_id is None or pattern_id is None:
                raise ClaimLedgerError(
                    "pattern link requires local_run_id and pattern_id",
                    code="claim_link_conflict",
                )
            local_run = session.get(LocalRun, local_run_id)
            if local_run is None:
                raise ClaimLedgerError(
                    f"local run not found: {local_run_id}", code="claim_link_conflict"
                )
            if session.get(CollectionLocalRun, (collection_id, local_run_id)) is None:
                raise ClaimLedgerError(
                    "local run is not linked to the claim's collection",
                    code="claim_link_conflict",
                )
            report = local_run.report if isinstance(local_run.report, dict) else {}
            raw_patterns = report.get("patterns")
            patterns = raw_patterns if isinstance(raw_patterns, list) else []
            if not any(
                isinstance(item, dict) and str(item.get("pattern_id")) == pattern_id
                for item in patterns
            ):
                raise ClaimLedgerError(
                    f"pattern not found in local run report: {pattern_id}",
                    code="claim_link_conflict",
                )

    def link_evidence(
        self,
        claim_id: str,
        document_claim_id: int,
        *,
        stance: str = "supporting",
        claim_evidence_id: int | None = None,
        rationale: str | None = None,
    ) -> ClaimDetail:
        cleaned_stance = stance.strip().casefold()
        if cleaned_stance not in {item.value for item in ClaimStance}:
            raise ClaimLedgerError(f"invalid evidence stance: {stance}", code="invalid_argument")
        now = self._now()
        with session_scope(self._engine) as session:
            claim = self._require_claim(session, claim_id)
            self._require_active_collection(session, claim.collection_id)
            doc_claim = session.get(DocumentClaim, document_claim_id)
            if doc_claim is None:
                raise ClaimLedgerError(
                    f"document claim not found: {document_claim_id}",
                    code="claim_evidence_missing",
                )
            if not self._paper_in_collection(session, claim.collection_id, doc_claim.document_id):
                raise ClaimLedgerError(
                    "document claim paper is not in the claim's collection",
                    code="claim_evidence_missing",
                )
            if claim_evidence_id is not None:
                span = session.get(ClaimEvidence, claim_evidence_id)
                if span is None or span.claim_id != document_claim_id:
                    raise ClaimLedgerError(
                        f"claim evidence span not found for document claim: {claim_evidence_id}",
                        code="claim_evidence_missing",
                    )
            existing = session.scalar(
                select(LedgerClaimEvidence).where(
                    LedgerClaimEvidence.ledger_claim_id == claim.id,
                    LedgerClaimEvidence.document_claim_id == document_claim_id,
                    (
                        LedgerClaimEvidence.claim_evidence_id == claim_evidence_id
                        if claim_evidence_id is not None
                        else LedgerClaimEvidence.claim_evidence_id.is_(None)
                    ),
                )
            )
            if existing is not None:
                if existing.stance != cleaned_stance:
                    raise ClaimLedgerError(
                        "evidence link already exists with a different stance",
                        code="claim_link_conflict",
                        details={"existing_link_id": existing.id},
                    )
                return self._detail(session, claim)
            link = LedgerClaimEvidence(
                id=str(uuid4()),
                ledger_claim_id=claim.id,
                document_claim_id=document_claim_id,
                claim_evidence_id=claim_evidence_id,
                stance=cleaned_stance,
                rationale=(rationale.strip() if rationale else None),
                created_at=now,
            )
            session.add(link)
            session.flush()
            self._refresh_state(session, claim)
            return self._detail(session, claim)

    def _link_target(
        self,
        claim_id: str,
        target_kind: str,
        role: str,
        *,
        saved_paper_id: str | None = None,
        paper_id: int | None = None,
        run_id: str | None = None,
        local_run_id: str | None = None,
        hypothesis_id: str | None = None,
        pattern_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[ClaimDetail, bool]:
        cleaned_role = role.strip().casefold()
        if cleaned_role not in {item.value for item in ClaimLinkRole}:
            raise ClaimLedgerError(f"invalid claim link role: {role}", code="invalid_argument")
        if target_kind not in {
            "saved_paper",
            "paper",
            "run",
            "local_run",
            "hypothesis",
            "pattern",
        }:
            raise ClaimLedgerError(
                f"invalid claim link target: {target_kind}", code="invalid_argument"
            )
        now = self._now()
        with session_scope(self._engine) as session:
            claim = self._require_claim(session, claim_id)
            self._require_active_collection(session, claim.collection_id)
            self._link_context_valid(
                session,
                claim.collection_id,
                target_kind,
                saved_paper_id=saved_paper_id,
                paper_id=paper_id,
                run_id=run_id,
                local_run_id=local_run_id,
                hypothesis_id=hypothesis_id,
                pattern_id=pattern_id,
            )
            filters = [
                LedgerClaimLink.ledger_claim_id == claim.id,
                LedgerClaimLink.target_kind == target_kind,
            ]
            for column, value in (
                (LedgerClaimLink.saved_paper_id, saved_paper_id),
                (LedgerClaimLink.paper_id, paper_id),
                (LedgerClaimLink.run_id, run_id),
                (LedgerClaimLink.local_run_id, local_run_id),
                (LedgerClaimLink.hypothesis_id, hypothesis_id),
                (LedgerClaimLink.pattern_id, pattern_id),
            ):
                filters.append(column == value if value is not None else column.is_(None))
            existing = session.scalar(select(LedgerClaimLink).where(*filters))
            if existing is not None:
                if existing.role != cleaned_role:
                    raise ClaimLedgerError(
                        "claim link already exists with a different role",
                        code="claim_link_conflict",
                        details={"existing_link_id": existing.id},
                    )
                return self._detail(session, claim), False
            link = LedgerClaimLink(
                id=str(uuid4()),
                ledger_claim_id=claim.id,
                target_kind=target_kind,
                role=cleaned_role,
                saved_paper_id=saved_paper_id,
                paper_id=paper_id,
                run_id=run_id,
                local_run_id=local_run_id,
                hypothesis_id=hypothesis_id,
                pattern_id=pattern_id,
                link_metadata=dict(metadata or {}),
                created_at=now,
            )
            session.add(link)
            session.flush()
            self._refresh_state(session, claim)
            return self._detail(session, claim), True

    def link_saved_paper(
        self, claim_id: str, saved_paper_id: str, *, role: str = "reference"
    ) -> ClaimDetail:
        return self._link_target(claim_id, "saved_paper", role, saved_paper_id=saved_paper_id)[0]

    def link_paper(self, claim_id: str, paper_id: int, *, role: str = "reference") -> ClaimDetail:
        return self._link_target(claim_id, "paper", role, paper_id=paper_id)[0]

    def link_run(self, claim_id: str, run_id: str, *, role: str = "reference") -> ClaimDetail:
        return self._link_target(claim_id, "run", role, run_id=run_id)[0]

    def link_local_run(
        self, claim_id: str, local_run_id: str, *, role: str = "reference"
    ) -> ClaimDetail:
        return self._link_target(claim_id, "local_run", role, local_run_id=local_run_id)[0]

    def link_hypothesis(
        self, claim_id: str, hypothesis_id: str, *, role: str = "reference"
    ) -> ClaimDetail:
        return self._link_target(claim_id, "hypothesis", role, hypothesis_id=hypothesis_id)[0]

    def link_pattern(
        self,
        claim_id: str,
        local_run_id: str,
        pattern_id: str,
        *,
        role: str = "reference",
    ) -> ClaimDetail:
        return self._link_target(
            claim_id,
            "pattern",
            role,
            local_run_id=local_run_id,
            pattern_id=pattern_id,
        )[0]

    def unlink_evidence(self, claim_id: str, link_id: str) -> ClaimDetail:
        with session_scope(self._engine) as session:
            claim = self._require_claim(session, claim_id)
            self._require_active_collection(session, claim.collection_id)
            link = session.get(LedgerClaimEvidence, link_id)
            if link is None or link.ledger_claim_id != claim.id:
                raise ClaimLedgerError(
                    f"claim evidence link not found: {link_id}", code="not_found"
                )
            session.delete(link)
            session.flush()
            self._refresh_state(session, claim)
            return self._detail(session, claim)

    def unlink_link(self, claim_id: str, link_id: str) -> ClaimDetail:
        with session_scope(self._engine) as session:
            claim = self._require_claim(session, claim_id)
            self._require_active_collection(session, claim.collection_id)
            link = session.get(LedgerClaimLink, link_id)
            if link is None or link.ledger_claim_id != claim.id:
                raise ClaimLedgerError(f"claim link not found: {link_id}", code="not_found")
            session.delete(link)
            session.flush()
            self._refresh_state(session, claim)
            return self._detail(session, claim)

    def add_note(
        self,
        claim_id: str,
        *,
        body: str,
        title: str | None = None,
    ) -> ClaimDetail:
        cleaned_body = body.strip()
        if not cleaned_body:
            raise ClaimLedgerError("note body must not be empty", code="invalid_argument")
        now = self._now()
        with session_scope(self._engine) as session:
            claim = self._require_claim(session, claim_id)
            self._require_active_collection(session, claim.collection_id)
            note = Note(
                id=str(uuid4()),
                title=(title.strip() if title else None),
                body=cleaned_body,
                ledger_claim_id=claim.id,
                created_at=now,
                updated_at=now,
            )
            session.add(note)
            claim.updated_at = now
            session.flush()
            return self._detail(session, claim)

    def sync_collection_claims(
        self,
        collection_id: str,
        *,
        run_id: str | None = None,
        local_run_id: str | None = None,
    ) -> ClaimSyncSummary:
        with session_scope(self._engine) as session:
            self._require_active_collection(session, collection_id)
            document_ids: list[int] = []
            if local_run_id is not None:
                local_run = session.get(LocalRun, local_run_id)
                if local_run is None:
                    raise ClaimLedgerError(f"local run not found: {local_run_id}", code="not_found")
                document_ids = [int(value) for value in (local_run.document_ids or [])]
            elif run_id is not None:
                if session.get(Run, run_id) is None:
                    raise ClaimLedgerError(f"run not found: {run_id}", code="run_not_found")
                document_ids = [
                    int(value)
                    for value in session.scalars(
                        select(RunPaper.paper_id).where(RunPaper.run_id == run_id)
                    )
                ]
            else:
                rows = session.execute(
                    select(Paper.id)
                    .join(SavedPaper, SavedPaper.paper_id == Paper.id)
                    .join(CollectionPaper, CollectionPaper.saved_paper_id == SavedPaper.id)
                    .where(CollectionPaper.collection_id == collection_id)
                ).all()
                document_ids = sorted({int(row[0]) for row in rows})
            doc_claims = (
                list(
                    session.scalars(
                        select(DocumentClaim)
                        .where(DocumentClaim.document_id.in_(sorted(set(document_ids))))
                        .order_by(DocumentClaim.id)
                    )
                )
                if document_ids
                else []
            )
            summary = ClaimSyncSummary(collection_id=collection_id)
            touched_claim_ids: list[str] = []
            now = self._now()
            for doc_claim in doc_claims:
                summary.processed_document_claims += 1
                polarity = (
                    doc_claim.polarity
                    if doc_claim.polarity in {"positive", "negative", "neutral", "mixed"}
                    else "positive"
                )
                (
                    cleaned_subject,
                    cleaned_predicate,
                    cleaned_object,
                    subject_norm,
                    predicate_norm,
                    object_norm,
                    cleaned_polarity,
                    cleaned_qualifiers,
                    claim_key,
                ) = self._canonicalize(
                    doc_claim.subject,
                    doc_claim.predicate,
                    doc_claim.object,
                    polarity,
                    list(doc_claim.qualifiers or []),
                )
                claim = session.scalar(
                    select(LedgerClaim).where(
                        LedgerClaim.collection_id == collection_id,
                        LedgerClaim.claim_key == claim_key,
                    )
                )
                if claim is None:
                    claim = LedgerClaim(
                        id=str(uuid4()),
                        collection_id=collection_id,
                        claim_key=claim_key,
                        subject=cleaned_subject,
                        predicate=cleaned_predicate,
                        object=cleaned_object,
                        subject_normalized=subject_norm,
                        predicate_normalized=predicate_norm,
                        object_normalized=object_norm,
                        polarity=cleaned_polarity,
                        qualifiers=cleaned_qualifiers,
                        status="proposed",
                        status_changed_at=now,
                        evidence_state_hash="",
                        created_at=now,
                        updated_at=now,
                    )
                    session.add(claim)
                    session.flush()
                    self._refresh_state(session, claim)
                    self._append_event(
                        session,
                        claim,
                        from_status=None,
                        to_status="proposed",
                        reason="synced from extracted document claims",
                        reviewer="local",
                        evidence_counts=self._counts(session, claim.id),
                        evidence_state_hash=claim.evidence_state_hash,
                        created_at=now,
                    )
                    summary.created_claims += 1
                else:
                    summary.existing_claims += 1
                if claim.id not in touched_claim_ids:
                    touched_claim_ids.append(claim.id)
                existing_evidence = session.scalar(
                    select(LedgerClaimEvidence).where(
                        LedgerClaimEvidence.ledger_claim_id == claim.id,
                        LedgerClaimEvidence.document_claim_id == doc_claim.id,
                        LedgerClaimEvidence.claim_evidence_id.is_(None),
                    )
                )
                if existing_evidence is None:
                    session.add(
                        LedgerClaimEvidence(
                            id=str(uuid4()),
                            ledger_claim_id=claim.id,
                            document_claim_id=doc_claim.id,
                            claim_evidence_id=None,
                            stance="supporting",
                            rationale=None,
                            created_at=now,
                        )
                    )
                    summary.evidence_links_added += 1
                    self._refresh_state(session, claim)

            def _ensure_link(
                claim: LedgerClaim,
                target_kind: str,
                *,
                run_id_value: str | None = None,
                local_run_id_value: str | None = None,
                pattern_id_value: str | None = None,
            ) -> bool:
                existing_link = session.scalar(
                    select(LedgerClaimLink).where(
                        LedgerClaimLink.ledger_claim_id == claim.id,
                        LedgerClaimLink.target_kind == target_kind,
                        LedgerClaimLink.run_id == run_id_value,
                        LedgerClaimLink.local_run_id == local_run_id_value,
                        LedgerClaimLink.pattern_id == pattern_id_value,
                    )
                )
                if existing_link is not None:
                    return False
                session.add(
                    LedgerClaimLink(
                        id=str(uuid4()),
                        ledger_claim_id=claim.id,
                        target_kind=target_kind,
                        role="reference",
                        run_id=run_id_value,
                        local_run_id=local_run_id_value,
                        pattern_id=pattern_id_value,
                        link_metadata={},
                        created_at=now,
                    )
                )
                session.flush()
                self._refresh_state(session, claim)
                return True

            if run_id is not None or local_run_id is not None:
                for claim_id in touched_claim_ids:
                    claim = session.get(LedgerClaim, claim_id)
                    if claim is None:
                        continue
                    if (
                        run_id is not None
                        and session.get(CollectionRun, (collection_id, run_id)) is not None
                        and _ensure_link(claim, "run", run_id_value=run_id)
                    ):
                        summary.run_links_added += 1
                    if (
                        local_run_id is not None
                        and session.get(CollectionLocalRun, (collection_id, local_run_id))
                        is not None
                    ):
                        if _ensure_link(claim, "local_run", local_run_id_value=local_run_id):
                            summary.run_links_added += 1
                        local_run = session.get(LocalRun, local_run_id)
                        report = (
                            local_run.report
                            if local_run and isinstance(local_run.report, dict)
                            else {}
                        )
                        for pattern in report.get("patterns", []):
                            if not isinstance(pattern, dict):
                                continue
                            claim_keys = pattern.get("claim_keys")
                            pattern_id = str(pattern.get("pattern_id") or "")
                            if (
                                pattern_id
                                and isinstance(claim_keys, list)
                                and claim.claim_key in {str(item) for item in claim_keys}
                                and _ensure_link(
                                    claim,
                                    "pattern",
                                    local_run_id_value=local_run_id,
                                    pattern_id_value=pattern_id,
                                )
                            ):
                                summary.pattern_links_added += 1
            return summary

    def reconcile_collection(self, collection_id: str) -> ClaimReconcileSummary:
        now = self._now()
        with session_scope(self._engine) as session:
            self._require_active_collection(session, collection_id)
            claims = list(
                session.scalars(
                    select(LedgerClaim).where(LedgerClaim.collection_id == collection_id)
                )
            )
            summary = ClaimReconcileSummary(collection_id=collection_id)
            for claim in claims:
                summary.checked_claims += 1
                state_hash, counts = self._evidence_snapshot(session, claim.id)
                last = session.scalar(
                    select(LedgerClaimStatusEvent)
                    .where(LedgerClaimStatusEvent.ledger_claim_id == claim.id)
                    .order_by(LedgerClaimStatusEvent.sequence.desc())
                    .limit(1)
                )
                changed = last is not None and last.evidence_state_hash != state_hash
                if changed and claim.status in {"supported", "validated", "contested"}:
                    previous = claim.status
                    claim.status = "stale"
                    claim.status_changed_at = now
                    claim.updated_at = now
                    claim.evidence_state_hash = state_hash
                    session.flush()
                    self._append_event(
                        session,
                        claim,
                        from_status=previous,
                        to_status="stale",
                        reason="evidence_changed",
                        reviewer="local",
                        evidence_counts=counts,
                        evidence_state_hash=state_hash,
                        created_at=now,
                    )
                    summary.stale_marked += 1
                    summary.stale_claim_ids.append(claim.id)
                elif changed:
                    claim.evidence_state_hash = state_hash
                    claim.updated_at = now
                    session.flush()
            return summary


def create_claim_ledger_service(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
) -> ClaimLedgerService:
    """Create a claim ledger service backed by the configured database."""
    if engine is not None:
        return ClaimLedgerService(engine=engine)
    resolved = settings or get_settings()
    ensure_runtime_dirs(resolved)
    run_migrations(resolved.db.url)
    return ClaimLedgerService(engine=create_db_engine(resolved.db.url))
