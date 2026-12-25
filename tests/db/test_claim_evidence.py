"""Tests for persisted claim evidence spans."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from synapse.db.models import ClaimEvidence, DocumentClaim, Paper
from synapse.db.repositories import LocalKnowledgeRepository
from synapse.domains.base import EvidenceSpan, StoredClaim


def _span(chunk_index: int, start: int, end: int, quote: str, *, page: int = 1) -> EvidenceSpan:
    return EvidenceSpan(
        chunk_index=chunk_index,
        section_index=0,
        page=page,
        quote=quote,
        quote_hash=f"hash-{chunk_index}-{start}-{end}",
        start_char=start,
        end_char=end,
        document_start_offset=1000 + start,
        document_end_offset=1000 + end,
        verification_method="exact",
        verified=True,
    )


def test_claim_evidence_roundtrip_and_deduplication(
    session: Session,
    make_paper: Callable[..., Paper],
) -> None:
    paper = make_paper("doc-1")
    repo = LocalKnowledgeRepository(session)
    claim = StoredClaim(
        document_id=paper.id,
        subject="Coolant Flow",
        predicate="improves",
        object="Battery Stability",
        subject_normalized="coolant flow",
        object_normalized="battery stability",
        confidence=0.9,
        chunk_index=0,
        evidence_quote="Coolant flow improves battery stability.",
        polarity="positive",
        qualifiers=["steady state", "low temperature"],
        evidence=[
            _span(0, 0, 42, "Coolant flow improves battery stability."),
            _span(0, 0, 42, "Coolant flow improves battery stability."),
            _span(1, 10, 48, "Stable cooling protects battery packs.", page=2),
        ],
    )

    repo.replace_claims(paper.id, [claim])
    session.flush()

    stored = repo.get_claims([paper.id])
    assert len(stored) == 1
    assert stored[0].claim_key
    assert len(stored[0].claim_key) == 64
    assert stored[0].polarity == "positive"
    assert stored[0].qualifiers == ["steady state", "low temperature"]
    assert stored[0].subject_canonical == "coolant flow"
    assert stored[0].object_canonical == "battery stability"
    assert len(stored[0].evidence) == 2
    first, second = stored[0].evidence
    assert first.chunk_index == 0
    assert first.start_char == 0
    assert first.end_char == 42
    assert first.quote_hash == "hash-0-0-42"
    assert first.verification_method == "exact"
    assert first.verified is True
    assert second.page == 2

    assert session.scalar(select(func.count()).select_from(ClaimEvidence)) == 2

    replacement = claim.model_copy(
        update={
            "subject": "Coolant Flow",
            "predicate": "prevents",
            "object": "Thermal Runaway",
            "evidence": [_span(2, 0, 31, "Coolant flow prevents thermal runaway")],
        }
    )
    repo.replace_claims(paper.id, [replacement])
    session.flush()

    stored = repo.get_claims([paper.id])
    assert [item.predicate for item in stored] == ["prevents"]
    assert session.scalar(select(func.count()).select_from(ClaimEvidence)) == 1

    row = session.scalar(select(DocumentClaim))
    assert row is not None
    session.delete(row)
    session.flush()
    assert session.scalar(select(func.count()).select_from(ClaimEvidence)) == 0


def test_legacy_claim_without_evidence_gets_safe_defaults(
    session: Session,
    make_paper: Callable[..., Paper],
) -> None:
    paper = make_paper("doc-2")
    repo = LocalKnowledgeRepository(session)
    legacy = StoredClaim(
        document_id=paper.id,
        subject="Pump",
        predicate="causes",
        object="Coolant Flow",
        subject_normalized="pump",
        object_normalized="coolant flow",
        confidence=0.8,
        chunk_index=0,
        evidence_quote="Pump forces coolant flow.",
    )
    repo.replace_claims(paper.id, [legacy])
    session.flush()

    stored = repo.get_claims([paper.id])
    assert len(stored) == 1
    assert stored[0].polarity == "positive"
    assert stored[0].qualifiers == []
    assert stored[0].evidence == []
    assert stored[0].claim_key
    assert stored[0].subject_canonical == "pump"
    assert stored[0].object_canonical == "coolant flow"
    assert session.scalar(select(func.count()).select_from(ClaimEvidence)) == 0


def test_claim_evidence_columns_present(engine: Any) -> None:
    from sqlalchemy import inspect

    inspector = inspect(engine)
    claim_columns = {column["name"] for column in inspector.get_columns("document_claims")}
    assert {
        "claim_key",
        "polarity",
        "qualifiers",
        "subject_canonical",
        "object_canonical",
    } <= claim_columns
    evidence_columns = {column["name"] for column in inspector.get_columns("claim_evidence")}
    assert {
        "claim_id",
        "document_id",
        "chunk_index",
        "quote",
        "quote_hash",
        "start_char",
        "end_char",
        "document_start_offset",
        "document_end_offset",
        "verification_method",
        "verified",
    } <= evidence_columns
