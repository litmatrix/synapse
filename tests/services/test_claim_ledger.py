"""Claim ledger canonicalization, status matrix, links, cascades, and history tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from synapse.core.evidence import compute_claim_key, quote_hash
from synapse.db.base import CollectionKind, PaperSource
from synapse.db.engine import session_scope
from synapse.db.models import (
    ClaimEvidence,
    Collection,
    DocumentClaim,
    Hypothesis,
    LedgerClaim,
    LedgerClaimStatusEvent,
    LocalRun,
    Note,
    Paper,
    Run,
)
from synapse.db.repositories import (
    LocalRunRepository,
    PaperRepository,
    RunRepository,
)
from synapse.services import (
    ClaimLedgerError,
    ClaimLedgerService,
    CollectionCreate,
    DeletionService,
    LibraryService,
    NoteCreate,
    export_library,
    import_export,
)


def _tick_clock() -> Any:
    current = [datetime(2026, 1, 1, tzinfo=UTC)]

    def now() -> datetime:
        value = current[0]
        current[0] = value + timedelta(seconds=1)
        return value

    return now


def _seed(engine: Engine) -> dict[str, Any]:
    library = LibraryService(engine=engine)
    collection = library.create_collection(
        CollectionCreate(name="Claim Project", kind=CollectionKind.PROJECT)
    )
    with session_scope(engine) as session:
        paper = PaperRepository(session).upsert(
            source=PaperSource.MANUAL,
            source_id="doc-1",
            title="Coolant Study",
            abstract="Coolant flow prevents thermal runaway.",
        )
        paper_id = paper.id
        run = RunRepository(session).create_run("fish oil", "raynaud")
        run_id = run.id
        hypothesis = Hypothesis(
            id="hyp-1",
            run_id=run_id,
            hypothesis_text="Coolant flow prevents runaway.",
            causal_chain=[],
            model="fake",
            prompt_template_version="v1",
            pipeline_version="0.1.0",
        )
        session.add(hypothesis)
        local_run = LocalRunRepository(session).create_run(
            query="Coolant flow?",
            domain_profile="engineering",
            document_ids=[paper_id],
        )
        local_run_id = local_run.id
    saved = library.add_paper_to_collection(collection.id, paper_id)
    library.link_run(collection.id, run_id)
    library.link_local_run(collection.id, local_run_id)
    with session_scope(engine) as session:
        local_run = session.get(LocalRun, local_run_id)
        assert local_run is not None
        local_run.report = {
            "patterns": [
                {
                    "pattern_id": "contradiction:1",
                    "claim_keys": [
                        compute_claim_key(
                            subject="coolant flow",
                            predicate="prevents",
                            object="thermal runaway",
                            polarity="positive",
                            qualifiers=[],
                        )
                    ],
                }
            ]
        }
        doc_claim = DocumentClaim(
            document_id=paper_id,
            subject="Coolant Flow",
            predicate="prevents",
            object="Thermal Runaway",
            subject_normalized="coolant flow",
            object_normalized="thermal runaway",
            confidence=0.9,
            chunk_index=0,
            evidence_quote="Coolant flow prevents thermal runaway.",
            claim_key=compute_claim_key(
                subject="coolant flow",
                predicate="prevents",
                object="thermal runaway",
                polarity="positive",
                qualifiers=[],
            ),
            polarity="positive",
            qualifiers=[],
        )
        session.add(doc_claim)
        session.flush()
        evidence = ClaimEvidence(
            claim_id=doc_claim.id,
            document_id=paper_id,
            chunk_index=0,
            quote="Coolant flow prevents thermal runaway.",
            quote_hash=quote_hash("Coolant flow prevents thermal runaway."),
        )
        session.add(evidence)
        session.flush()
        doc_claim_id = doc_claim.id
        evidence_id = evidence.id
    return {
        "library": library,
        "collection_id": collection.id,
        "paper_id": paper_id,
        "saved_paper_id": saved.saved_paper_id,
        "run_id": run_id,
        "local_run_id": local_run_id,
        "hypothesis_id": "hyp-1",
        "document_claim_id": doc_claim_id,
        "claim_evidence_id": evidence_id,
    }


def _new_claim(
    service: ClaimLedgerService,
    collection_id: str,
    *,
    subject: str = "Coolant Flow",
    predicate: str = "prevents",
    object_: str = "Thermal Runaway",
) -> Any:
    return service.create_claim(
        collection_id,
        subject=subject,
        predicate=predicate,
        object_=object_,
    )


def test_canonical_identity_and_duplicate_conflict(engine: Engine) -> None:
    ids = _seed(engine)
    service = ClaimLedgerService(engine=engine, clock=_tick_clock())
    detail = service.create_claim(
        ids["collection_id"],
        subject="  Coolant   Flow ",
        predicate=" PREVENTS ",
        object_="Thermal Runaway",
        qualifiers=["B", "a", "a"],
    )
    claim = detail.claim
    assert claim.subject == "Coolant Flow"
    assert claim.predicate == "PREVENTS"
    assert claim.qualifiers == ["a", "b"]
    assert claim.polarity == "positive"
    assert claim.status == "proposed"
    assert claim.claim_key == compute_claim_key(
        subject="coolant flow",
        predicate="prevents",
        object="thermal runaway",
        polarity="positive",
        qualifiers=["a", "b"],
    )
    # predicate differs => distinct canonical identity
    other = service.create_claim(
        ids["collection_id"],
        subject="coolant flow",
        predicate="prevent",
        object_="thermal runaway",
        qualifiers=["b", "a"],
    )
    assert other.claim.id != claim.id
    with pytest.raises(ClaimLedgerError) as duplicate:
        service.create_claim(
            ids["collection_id"],
            subject="Coolant Flow",
            predicate="PREVENTS",
            object_="Thermal Runaway",
            qualifiers=["b", "a"],
        )
    assert duplicate.value.code == "claim_conflict"
    # A different collection can hold the same canonical claim.
    library = ids["library"]
    other_collection = library.create_collection(CollectionCreate(name="Other"))
    second = service.create_claim(
        other_collection.id,
        subject="Coolant Flow",
        predicate="PREVENTS",
        object_="Thermal Runaway",
        qualifiers=["a", "b"],
    )
    assert second.claim.claim_key == claim.claim_key


def test_status_transition_matrix_and_history_verification(engine: Engine) -> None:
    ids = _seed(engine)
    service = ClaimLedgerService(engine=engine, clock=_tick_clock())
    statuses = ["proposed", "supported", "contested", "validated", "rejected", "stale"]
    allowed = {
        "proposed": {"supported", "contested", "validated", "rejected", "stale"},
        "supported": {"contested", "validated", "rejected", "stale"},
        "contested": {"supported", "validated", "rejected", "stale"},
        "validated": {"contested", "rejected", "stale"},
        "rejected": {"contested", "stale"},
        "stale": {"proposed", "supported", "contested", "validated", "rejected"},
    }
    paths_to = {
        "proposed": [],
        "supported": ["supported"],
        "contested": ["contested"],
        "validated": ["validated"],
        "rejected": ["rejected"],
        "stale": ["stale"],
    }
    for from_status in statuses:
        for to_status in statuses:
            detail = _new_claim(
                service,
                ids["collection_id"],
                subject=f"s-{from_status}-{to_status}",
                predicate="affects",
                object_="endpoint",
            )
            service.link_evidence(
                detail.claim.id,
                ids["document_claim_id"],
                stance="supporting",
                claim_evidence_id=ids["claim_evidence_id"],
            )
            for step in paths_to[from_status]:
                service.transition_status(
                    detail.claim.id, step, reason=f"reach {step}", reviewer="reviewer"
                )
            if to_status == from_status or to_status not in allowed[from_status]:
                with pytest.raises(ClaimLedgerError) as invalid:
                    service.transition_status(
                        detail.claim.id,
                        to_status,
                        reason="should fail",
                    )
                assert invalid.value.code == "invalid_status_transition"
            else:
                updated = service.transition_status(
                    detail.claim.id,
                    to_status,
                    reason=f"transition {from_status}->{to_status}",
                )
                assert updated.claim.status == to_status
                assert updated.status_history[-1].from_status == from_status
                assert updated.status_history[-1].to_status == to_status
                assert updated.history_verified is True
                verification = service.verify_history(detail.claim.id)
                assert verification.verified is True
                assert verification.event_count == len(updated.status_history)

    # Reason is required; validation requires supporting evidence and no opposing evidence.
    no_reason = _new_claim(service, ids["collection_id"], subject="no reason")
    with pytest.raises(ClaimLedgerError) as missing_reason:
        service.transition_status(no_reason.claim.id, "supported", reason="   ")
    assert missing_reason.value.code == "invalid_status_transition"

    no_evidence = _new_claim(service, ids["collection_id"], subject="no evidence")
    with pytest.raises(ClaimLedgerError) as unable_validate:
        service.transition_status(no_evidence.claim.id, "validated", reason="validated")
    assert unable_validate.value.code == "invalid_status_transition"

    # Tampering an event hash is detected.
    detail = _new_claim(service, ids["collection_id"], subject="tamper")
    service.transition_status(detail.claim.id, "supported", reason="supported")
    with session_scope(engine) as session:
        event = session.scalars(
            select(LedgerClaimStatusEvent)
            .where(LedgerClaimStatusEvent.ledger_claim_id == detail.claim.id)
            .order_by(LedgerClaimStatusEvent.sequence.desc())
        ).first()
        assert event is not None
        event.event_hash = "0" * 64
    verification = service.verify_history(detail.claim.id)
    assert verification.verified is False
    assert any("event hash mismatch" in error for error in verification.errors)


def test_links_idempotency_notes_validation_and_sync(engine: Engine) -> None:
    ids = _seed(engine)
    service = ClaimLedgerService(engine=engine, clock=_tick_clock())
    detail = _new_claim(service, ids["collection_id"])
    claim_id = detail.claim.id

    linked = service.link_evidence(
        claim_id,
        ids["document_claim_id"],
        stance="supporting",
        claim_evidence_id=ids["claim_evidence_id"],
    )
    assert linked.claim.supporting_count == 1
    assert linked.evidence[0].quote == "Coolant flow prevents thermal runaway."
    again = service.link_evidence(
        claim_id,
        ids["document_claim_id"],
        stance="supporting",
        claim_evidence_id=ids["claim_evidence_id"],
    )
    assert again.claim.supporting_count == 1
    assert len(again.evidence) == 1
    with pytest.raises(ClaimLedgerError) as conflict:
        service.link_evidence(
            claim_id,
            ids["document_claim_id"],
            stance="opposing",
            claim_evidence_id=ids["claim_evidence_id"],
        )
    assert conflict.value.code == "claim_link_conflict"

    linked = service.link_saved_paper(claim_id, str(ids["saved_paper_id"]))
    linked = service.link_paper(claim_id, int(ids["paper_id"]))
    linked = service.link_run(claim_id, str(ids["run_id"]), role="supporting")
    linked = service.link_local_run(claim_id, str(ids["local_run_id"]))
    linked = service.link_hypothesis(claim_id, str(ids["hypothesis_id"]))
    linked = service.link_pattern(
        claim_id, str(ids["local_run_id"]), "contradiction:1", role="opposing"
    )
    assert {link.target_kind for link in linked.links} == {
        "saved_paper",
        "paper",
        "run",
        "local_run",
        "hypothesis",
        "pattern",
    }
    assert linked.claim.supporting_count == 2  # evidence + supporting run link
    assert linked.claim.opposing_count == 1  # opposing pattern link
    # Idempotent existing link returns same state; role conflict is rejected.
    service.link_run(claim_id, str(ids["run_id"]), role="supporting")
    with pytest.raises(ClaimLedgerError) as role_conflict:
        service.link_run(claim_id, str(ids["run_id"]), role="reference")
    assert role_conflict.value.code == "claim_link_conflict"

    noted = service.add_note(claim_id, title="Review", body="Needs replication.")
    assert noted.claim.note_count == 1
    assert noted.notes[0].body == "Needs replication."
    # LibraryService also supports notes targeted to claims.
    note = ids["library"].create_note(NoteCreate(ledger_claim_id=claim_id, body="Library note"))
    assert note.target_kind == "ledger_claim"
    assert note.target_id == claim_id
    listed = ids["library"].list_notes(ledger_claim_id=claim_id)
    assert len(listed) == 2

    # Sync creates canonical claims and links evidence/runs/patterns idempotently.
    summary = service.sync_collection_claims(
        ids["collection_id"], local_run_id=str(ids["local_run_id"])
    )
    assert summary.processed_document_claims >= 1
    assert summary.existing_claims >= 1
    assert summary.evidence_links_added >= 1
    assert summary.pattern_links_added >= 0
    second_sync = service.sync_collection_claims(
        ids["collection_id"], local_run_id=str(ids["local_run_id"])
    )
    assert second_sync.created_claims == 0
    assert second_sync.evidence_links_added == 0


def test_cascades_archive_reconcile_and_export(engine: Engine, tmp_path: Path) -> None:
    ids = _seed(engine)
    service = ClaimLedgerService(engine=engine, clock=_tick_clock())
    detail = _new_claim(service, ids["collection_id"])
    claim_id = detail.claim.id
    service.link_evidence(
        claim_id,
        ids["document_claim_id"],
        stance="supporting",
        claim_evidence_id=ids["claim_evidence_id"],
    )
    service.link_run(claim_id, str(ids["run_id"]))
    service.link_local_run(claim_id, str(ids["local_run_id"]))
    service.link_hypothesis(claim_id, str(ids["hypothesis_id"]))
    service.link_pattern(claim_id, str(ids["local_run_id"]), "contradiction:1")
    service.add_note(claim_id, body="Review note")
    service.transition_status(claim_id, "supported", reason="evidence added")

    # Archive blocks mutations and hides by default, reads still available.
    ids["library"].archive_collection(ids["collection_id"])
    with pytest.raises(ClaimLedgerError) as archived:
        service.transition_status(claim_id, "validated", reason="try")
    assert archived.value.code == "collection_archived"
    assert service.list_claims(ids["collection_id"]) == []
    archived_claims = service.list_claims(ids["collection_id"], include_archived=True)
    assert [item.id for item in archived_claims] == [claim_id]
    ids["library"].unarchive_collection(ids["collection_id"])

    # Deleting a run cascades its direct/hypothesis links, not the ledger claim.
    with session_scope(engine) as session:
        run = session.get(Run, ids["run_id"])
        assert run is not None
        session.delete(run)
    remaining = service.get_claim(claim_id)
    assert remaining.claim.status == "supported"
    assert {link.target_kind for link in remaining.links} == {"local_run", "pattern"}

    # Deleting a local run cascades local/pattern links.
    with session_scope(engine) as session:
        local_run = session.get(LocalRun, ids["local_run_id"])
        assert local_run is not None
        session.delete(local_run)
    remaining = service.get_claim(claim_id)
    assert remaining.claim.status == "supported"
    assert remaining.links == []

    # Deleting the paper cascades document claims/evidence links; reconcile marks stale.
    with session_scope(engine) as session:
        paper = session.get(Paper, ids["paper_id"])
        assert paper is not None
        session.delete(paper)
    remaining = service.get_claim(claim_id)
    assert remaining.claim.status == "supported"
    assert remaining.evidence == []
    reconcile = service.reconcile_collection(ids["collection_id"])
    assert claim_id in reconcile.stale_claim_ids
    stale_detail = service.get_claim(claim_id)
    assert stale_detail.claim.status == "stale"
    assert stale_detail.status_history[-1].reason == "evidence_changed"
    assert stale_detail.history_verified is True

    # Library export/import round-trips ledger claims, history, links, and notes.
    export_path = tmp_path / "claims.zip"
    export_library(engine, export_path)
    from synapse.db.engine import create_db_engine
    from synapse.db.migrations import run_migrations

    target_url = f"sqlite:///{tmp_path / 'claims-target.db'}"
    run_migrations(target_url)
    target_engine = create_db_engine(target_url)
    try:
        import_export(target_engine, export_path)
        with session_scope(target_engine) as session:
            assert session.get(LedgerClaim, claim_id) is not None
            assert (
                session.scalar(select(func.count()).select_from(LedgerClaimStatusEvent)) or 0
            ) >= 2
            assert (session.scalar(select(func.count()).select_from(Note)) or 0) >= 1
    finally:
        target_engine.dispose()

    # Deleting the collection cascades all ledger data.
    deletion = DeletionService(engine=engine)
    manifest = deletion.prepare_delete("collection", ids["collection_id"])
    affected_tables = {item.table for item in manifest.affected}
    assert {"ledger_claims", "ledger_claim_status_events"} <= affected_tables
    deletion.execute_delete("collection", ids["collection_id"], manifest.confirmation_token)
    with session_scope(engine) as session:
        assert session.get(Collection, ids["collection_id"]) is None
        assert session.scalar(select(func.count()).select_from(LedgerClaim)) == 0
        assert session.scalar(select(func.count()).select_from(LedgerClaimStatusEvent)) == 0
        assert (
            session.scalar(
                select(func.count()).select_from(Note).where(Note.ledger_claim_id == claim_id)
            )
            == 0
        )
