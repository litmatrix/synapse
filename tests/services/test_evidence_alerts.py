"""Deterministic baseline snapshot, alert delta, lifecycle, and audit tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.engine import Engine

from synapse.core.alerts import (
    AlertError,
    alert_sort_key,
    classify_alert_deltas,
    compute_snapshot_hash,
)
from synapse.core.evidence import compute_claim_key, quote_hash
from synapse.db.base import CollectionKind, PaperSource
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import (
    AlertBaseline,
    AlertComparison,
    AlertRecord,
    ClaimEvidence,
    Collection,
    DocumentClaim,
    IngestionJob,
    LocalRun,
    Paper,
)
from synapse.db.repositories import (
    IngestionRepository,
    LocalRunRepository,
    PaperRepository,
)
from synapse.services import (
    AlertService,
    CollectionCreate,
    DeletionService,
    LibraryService,
    export_library,
    import_export,
)


def _seed(engine: Engine) -> dict[str, Any]:
    library = LibraryService(engine=engine)
    collection = library.create_collection(
        CollectionCreate(name="Alert Project", kind=CollectionKind.PROJECT)
    )
    with session_scope(engine) as session:
        paper = PaperRepository(session).upsert(
            source=PaperSource.MANUAL,
            source_id="doc-1",
            title="Coolant Study",
            abstract="Coolant flow prevents thermal runaway.",
        )
        paper_id = paper.id
        job_repo = IngestionRepository(session)
        job = job_repo.create_job(
            filename="doc-1.txt",
            media_type="text/plain",
            content_sha256="1" * 64,
            byte_size=42,
            file_path="/tmp/doc-1.txt",
        )
        job_repo.mark_completed(
            job.id,
            document_id=paper_id,
            parsed_metadata={"title": "Coolant Study", "format": "text", "page_count": 1},
            warnings=[],
            pages_processed=1,
            total_pages=1,
            ocr_used=False,
        )
        claim = _add_claim_row(
            session,
            paper_id,
            quote="Coolant flow prevents thermal runaway.",
        )
        local_run = LocalRunRepository(session).create_run(
            query="Coolant flow?",
            domain_profile="engineering",
            document_ids=[paper_id],
        )
        local_run_id = local_run.id
        _complete_local_run(session, local_run_id, query="Coolant flow?")
    membership = library.add_paper_to_collection(collection.id, paper_id)
    library.link_local_run(collection.id, local_run_id)
    return {
        "library": library,
        "collection_id": collection.id,
        "paper_id": paper_id,
        "saved_paper_id": membership.saved_paper_id,
        "local_run_id": local_run_id,
        "document_claim_id": claim,
    }


def _add_claim_row(
    session: Any,
    paper_id: int,
    *,
    quote: str,
    subject: str = "Coolant Flow",
    predicate: str = "prevents",
    object_: str = "Thermal Runaway",
    polarity: str = "positive",
    chunk_index: int = 1,
) -> int:
    claim = DocumentClaim(
        document_id=paper_id,
        subject=subject,
        predicate=predicate,
        object=object_,
        subject_normalized=" ".join(subject.split()).casefold(),
        object_normalized=" ".join(object_.split()).casefold(),
        confidence=0.9,
        chunk_index=chunk_index,
        evidence_quote=quote,
        claim_key=compute_claim_key(
            subject=subject,
            predicate=predicate,
            object=object_,
            polarity=polarity,
            qualifiers=[],
        ),
        polarity=polarity,
        qualifiers=[],
    )
    session.add(claim)
    session.flush()
    session.add(
        ClaimEvidence(
            claim_id=claim.id,
            document_id=paper_id,
            chunk_index=chunk_index,
            quote=quote,
            quote_hash=quote_hash(quote),
            verified=True,
        )
    )
    session.flush()
    return int(claim.id)


def _complete_local_run(
    session: Any,
    local_run_id: str,
    *,
    query: str = "Coolant flow?",
    domain_profile: str = "engineering",
    domain_profile_version: str = "1",
    pattern_version: str = "pattern-v1",
    patterns: list[dict[str, Any]] | None = None,
    document_ids: list[int] | None = None,
) -> None:
    run = session.get(LocalRun, local_run_id)
    assert run is not None
    report = {
        "schema_version": "local-discovery-v1",
        "query": query,
        "domain_profile": domain_profile,
        "domain_profile_version": domain_profile_version,
        "pattern_version": pattern_version,
        "document_ids": document_ids or list(run.document_ids or []),
        "generated_at": "2026-01-01T00:00:00+00:00",
        "warnings": [],
        "patterns": patterns or [],
    }
    run.status = "completed"
    run.report = report
    run.warnings = []


def _pattern(
    pattern_id: str,
    kind: str,
    *,
    document_id: int,
    quote: str,
    subject: str,
    object_: str,
    relation: str | None = None,
    claim_keys: list[str] | None = None,
    chunk_index: int = 0,
) -> dict[str, Any]:
    return {
        "pattern_id": pattern_id,
        "kind": kind,
        "title": f"{kind}: {subject} / {object_}",
        "summary": f"{kind} for {subject} and {object_}.",
        "score": 0.8,
        "confidence": 0.8,
        "subject": subject,
        "object": object_,
        "relation": relation,
        "concepts": [subject, object_],
        "document_ids": [document_id],
        "claim_keys": claim_keys or [],
        "evidence": [
            {
                "document_id": document_id,
                "chunk_index": chunk_index,
                "quote": quote,
                "role": "support",
                "claim_key": (claim_keys or [None])[0],
                "subject": subject,
                "predicate": relation,
                "object": object_,
                "claim_polarity": "positive",
                "relation_polarity": "positive",
                "effective_polarity": "positive",
                "confidence": 0.8,
            }
        ],
        "metadata": {},
    }


def _count(engine: Engine, model: Any) -> int:
    with session_scope(engine) as session:
        return int(session.scalar(select(func.count()).select_from(model)) or 0)


def test_baseline_capture_is_idempotent_and_noop_compare_emits_no_alerts(
    engine: Engine,
) -> None:
    ids = _seed(engine)
    service = AlertService(engine=engine)
    baseline = service.capture_baseline(ids["collection_id"], label="initial")
    again = service.capture_baseline(ids["collection_id"])
    assert again.id == baseline.id
    assert again.snapshot_hash == baseline.snapshot_hash
    assert baseline.counts["documents"] == 1
    assert baseline.counts["claims"] == 1
    assert baseline.counts["evidence"] == 1

    # Volatile timestamps, report generation time, and cache fields are ignored.
    with session_scope(engine) as session:
        paper = session.get(Paper, ids["paper_id"])
        assert paper is not None
        paper.updated_at = paper.updated_at.replace(year=2030)
        run = session.get(LocalRun, ids["local_run_id"])
        assert run is not None
        report = dict(run.report or {})
        report["generated_at"] = "2031-01-01T00:00:00+00:00"
        run.report = report
    unchanged = service.capture_baseline(ids["collection_id"])
    assert unchanged.id == baseline.id
    assert unchanged.snapshot_hash == baseline.snapshot_hash

    first = service.compare_baseline(baseline.id)
    assert first.created is True
    assert first.alerts == []
    assert first.baseline_snapshot_hash == baseline.snapshot_hash
    assert first.new_snapshot_hash == baseline.snapshot_hash
    assert first.warnings == ["no_material_changes"]
    assert first.counts["total"] == 0
    assert first.counts["by_kind"]["new_supporting_evidence"] == 0
    second = service.compare_baseline(baseline.id)
    assert second.created is False
    assert second.comparison_id == first.comparison_id
    assert second.alerts == []
    assert _count(engine, AlertRecord) == 0


def test_new_supporting_and_opposing_evidence_alerts_with_exact_provenance(
    engine: Engine,
) -> None:
    ids = _seed(engine)
    service = AlertService(engine=engine)
    baseline = service.capture_baseline(ids["collection_id"])
    quote_support = "Coolant flow strongly prevents thermal runaway."
    quote_oppose = "Coolant flow fails to prevent thermal runaway."
    with session_scope(engine) as session:
        _add_claim_row(session, ids["paper_id"], quote=quote_support, chunk_index=2)
    support_result = service.compare_baseline(baseline.id)
    support_alerts = [
        alert for alert in support_result.alerts if alert.alert_kind == "new_supporting_evidence"
    ]
    assert len(support_alerts) == 1
    alert = support_alerts[0]
    assert alert.status == "open"
    assert alert.document_id == ids["paper_id"]
    assert alert.paper_id == ids["paper_id"]
    assert alert.claim_key == compute_claim_key(
        subject="Coolant Flow",
        predicate="prevents",
        object="Thermal Runaway",
        polarity="positive",
        qualifiers=[],
    )
    assert len(alert.alert_key) == 64
    assert alert.evidence[0]["quote"] == quote_support
    assert alert.evidence[0]["quote_hash"] == quote_hash(quote_support)
    assert alert.evidence[0]["document_id"] == ids["paper_id"]
    assert alert.evidence[0]["chunk_index"] == 2
    assert alert.evidence[0]["document_claim_id"] == ids["document_claim_id"] + 1
    assert alert.provenance["baseline_snapshot_hash"] == baseline.snapshot_hash
    assert alert.provenance["new_snapshot_hash"] == support_result.new_snapshot_hash
    assert alert.provenance["scope_key"] == f"collection:{ids['collection_id']}"
    assert alert.provenance["baseline_id"] == baseline.id
    assert alert.provenance["comparison_id"] == support_result.comparison_id

    # Re-running the same comparison returns persisted alerts without duplicates.
    repeated = service.compare_baseline(baseline.id)
    assert repeated.created is False
    assert [item.id for item in repeated.alerts] == [item.id for item in support_result.alerts]
    assert _count(engine, AlertComparison) == 1
    assert _count(engine, AlertRecord) == 1

    with session_scope(engine) as session:
        _add_claim_row(
            session,
            ids["paper_id"],
            quote=quote_oppose,
            polarity="negative",
            chunk_index=3,
        )
    opposing_result = service.compare_baseline(baseline.id)
    kinds = [alert.alert_kind for alert in opposing_result.alerts]
    assert "new_opposing_evidence" in kinds
    assert "new_contradiction" in kinds
    opposing = next(
        alert for alert in opposing_result.alerts if alert.alert_kind == "new_opposing_evidence"
    )
    assert opposing.evidence[0]["quote"] == quote_oppose
    assert opposing.evidence[0]["quote_hash"] == quote_hash(quote_oppose)
    contradiction = next(
        alert for alert in opposing_result.alerts if alert.alert_kind == "new_contradiction"
    )
    assert contradiction.provenance["change_type"] == "opposite_polarity_claim"
    assert contradiction.provenance["contradicts_claim_key"] == alert.claim_key

    listed = service.list_alerts(ids["collection_id"])
    all_alert_keys = [alert.alert_key for alert in listed]
    assert len(listed) == 3
    assert len(all_alert_keys) == len(set(all_alert_keys))
    assert [alert.alert_key for alert in listed] == [
        alert.alert_key
        for alert in sorted(listed, key=lambda item: alert_sort_key(item.model_dump(mode="json")))
    ]


def test_pattern_fixture_deltas_cover_contradiction_gap_fill_and_transfer(
    engine: Engine,
) -> None:
    ids = _seed(engine)
    paper_id = ids["paper_id"]
    gap_filled = _pattern(
        "gap:filled",
        "gap",
        document_id=paper_id,
        quote="Coolant flow depends on pump pressure.",
        subject="Coolant Flow",
        object_="Pump Pressure",
    )
    gap_resolved = _pattern(
        "gap:resolved",
        "gap",
        document_id=paper_id,
        quote="Coolant flow and valve wear co-occur.",
        subject="Coolant Flow",
        object_="Valve Wear",
    )
    with session_scope(engine) as session:
        _complete_local_run(
            session,
            ids["local_run_id"],
            patterns=[gap_filled, gap_resolved],
        )
    service = AlertService(engine=engine)
    baseline = service.capture_baseline(ids["collection_id"])
    assert baseline.counts["patterns"] == 2

    with session_scope(engine) as session:
        _add_claim_row(
            session,
            paper_id,
            quote="Coolant flow affects pump pressure.",
            subject="Coolant Flow",
            predicate="affects",
            object_="Pump Pressure",
            chunk_index=2,
        )
        contradiction = _pattern(
            "contradiction:fixture",
            "contradiction",
            document_id=paper_id,
            quote="Coolant flow never prevents thermal runaway.",
            subject="Coolant Flow",
            object_="Thermal Runaway",
            relation="prevents vs fails-prevent",
            claim_keys=[
                compute_claim_key(
                    subject="coolant flow",
                    predicate="prevents",
                    object="thermal runaway",
                    polarity="negative",
                    qualifiers=[],
                )
            ],
        )
        transfer = _pattern(
            "cross_domain_transfer:fixture",
            "cross_domain_transfer",
            document_id=paper_id,
            quote="Pump pressure transfers coolant flow control.",
            subject="Coolant Flow",
            object_="Thermal Runaway",
            relation="depends_on->prevents",
        )
        _complete_local_run(
            session,
            ids["local_run_id"],
            patterns=[contradiction, transfer],
        )
    result = service.compare_baseline(baseline.id)
    kinds = [alert.alert_kind for alert in result.alerts]
    assert kinds.count("gap_filled") == 2
    assert "new_contradiction" in kinds
    assert "new_transfer_candidate" in kinds
    gaps = {alert.pattern_id: alert for alert in result.alerts if alert.alert_kind == "gap_filled"}
    assert gaps["gap:filled"].provenance["change_type"] == "filled"
    assert gaps["gap:filled"].provenance["resolution"] == "filled"
    assert gaps["gap:filled"].provenance["filled_by_claim_keys"]
    assert gaps["gap:resolved"].provenance["change_type"] == "resolved"
    assert gaps["gap:resolved"].provenance["reason"] == "corpus_changed_or_gap_no_longer_detected"
    contradiction_alert = next(
        alert for alert in result.alerts if alert.pattern_id == "contradiction:fixture"
    )
    assert contradiction_alert.evidence[0]["quote_hash"] == quote_hash(
        "Coolant flow never prevents thermal runaway."
    )
    transfer_alert = next(
        alert for alert in result.alerts if alert.pattern_id == "cross_domain_transfer:fixture"
    )
    assert transfer_alert.provenance["pattern_kind"] == "cross_domain_transfer"
    assert result.counts["by_kind"]["gap_filled"] == 2
    assert result.counts["by_kind"]["new_transfer_candidate"] == 1


def test_source_document_changed_retracted_and_removed_alerts(engine: Engine) -> None:
    ids = _seed(engine)
    service = AlertService(engine=engine)
    baseline = service.capture_baseline(ids["collection_id"])
    with session_scope(engine) as session:
        paper = session.get(Paper, ids["paper_id"])
        assert paper is not None
        paper.content_hash = "f" * 64
        paper.title = "Coolant Study Revised"
    changed = service.compare_baseline(baseline.id)
    changed_alerts = [
        alert for alert in changed.alerts if alert.alert_kind == "source_document_changed"
    ]
    assert len(changed_alerts) == 1
    alert = changed_alerts[0]
    assert alert.document_id == ids["paper_id"]
    assert alert.provenance["change_type"] == "content_changed"
    assert "content_hash" in alert.provenance["changed_fields"]
    assert "title" in alert.provenance["changed_fields"]
    evidence_by_role = {item["role"]: item for item in alert.evidence}
    assert set(evidence_by_role) == {"before", "after"}
    assert evidence_by_role["before"]["content_hash"] != evidence_by_role["after"]["content_hash"]
    assert evidence_by_role["after"]["content_hash"] == "f" * 64

    refreshed = service.capture_baseline(ids["collection_id"])
    assert refreshed.id != baseline.id
    with session_scope(engine) as session:
        job = session.scalar(
            select(IngestionJob).where(IngestionJob.document_id == ids["paper_id"])
        )
        assert job is not None
        job.parsed_metadata = {
            **dict(job.parsed_metadata or {}),
            "retracted": True,
            "retraction_reason": "Publisher retraction notice",
        }
    retracted = service.compare_baseline(refreshed.id)
    retracted_alerts = [
        alert for alert in retracted.alerts if alert.alert_kind == "source_document_retracted"
    ]
    assert len(retracted_alerts) == 1
    assert retracted_alerts[0].provenance["reason"] == "Publisher retraction notice"
    retraction_evidence = {item["role"]: item for item in retracted_alerts[0].evidence}
    assert retraction_evidence["before"]["retracted"] is False
    assert retraction_evidence["after"]["retracted"] is True

    with session_scope(engine) as session:
        extra = PaperRepository(session).upsert(
            source=PaperSource.MANUAL,
            source_id="doc-2",
            title="Extra Study",
            abstract="Extra abstract.",
        )
        extra_id = extra.id
        _add_claim_row(
            session,
            extra_id,
            quote="Coolant flow boosts pump pressure.",
            predicate="boosts",
            object_="Pump Pressure",
        )
    ids["library"].add_paper_to_collection(ids["collection_id"], extra_id)
    with_extra = service.capture_baseline(ids["collection_id"])
    ids["library"].remove_paper_from_collection(ids["collection_id"], extra_id)
    removed = service.compare_baseline(with_extra.id)
    removed_alerts = [
        alert for alert in removed.alerts if alert.alert_kind == "source_document_changed"
    ]
    assert any(
        alert.document_id == extra_id and alert.provenance["change_type"] == "removed"
        for alert in removed_alerts
    )


def test_query_baseline_compare_config_incompatibility_and_refresh(engine: Engine) -> None:
    ids = _seed(engine)
    service = AlertService(engine=engine)
    baseline = service.capture_baseline(query="Coolant flow?", local_run_id=ids["local_run_id"])
    assert baseline.scope_kind == "query"
    assert baseline.query == "Coolant flow?"
    assert baseline.source_kind == "local_run"
    assert baseline.source_local_run_id == ids["local_run_id"]
    assert baseline.snapshot_hash == compute_snapshot_hash(baseline.snapshot)
    no_op = service.compare_baseline(baseline.id)
    assert no_op.alerts == []
    assert no_op.warnings == ["no_material_changes"]

    with session_scope(engine) as session:
        paper2 = PaperRepository(session).upsert(
            source=PaperSource.MANUAL,
            source_id="doc-2",
            title="Second study",
            abstract="Coolant flow supports pump pressure.",
        )
        paper2_id = paper2.id
        _add_claim_row(
            session,
            paper2_id,
            quote="Coolant flow supports pump pressure.",
            predicate="supports",
            object_="Pump Pressure",
        )
        run2 = LocalRunRepository(session).create_run(
            query="Coolant flow?",
            domain_profile="engineering",
            document_ids=[ids["paper_id"], paper2_id],
        )
        run2_id = run2.id
        _complete_local_run(
            session,
            run2_id,
            document_ids=[ids["paper_id"], paper2_id],
        )
        run_bad_config = LocalRunRepository(session).create_run(
            query="Coolant flow?",
            domain_profile="engineering",
            document_ids=[ids["paper_id"]],
        )
        run_bad_config_id = run_bad_config.id
        _complete_local_run(
            session,
            run_bad_config_id,
            domain_profile_version="2",
            document_ids=[ids["paper_id"]],
        )
        run_other_query = LocalRunRepository(session).create_run(
            query="Different question?",
            domain_profile="engineering",
            document_ids=[ids["paper_id"]],
        )
        run_other_query_id = run_other_query.id
        _complete_local_run(
            session,
            run_other_query_id,
            query="Different question?",
            document_ids=[ids["paper_id"]],
        )

    new_result = service.compare_baseline(baseline.id, local_run_id=run2_id)
    assert new_result.created is True
    assert any(alert.alert_kind == "new_supporting_evidence" for alert in new_result.alerts)
    assert any(alert.document_id == paper2_id for alert in new_result.alerts)
    repeated = service.compare_baseline(baseline.id, local_run_id=run2_id)
    assert repeated.created is False
    assert repeated.comparison_id == new_result.comparison_id

    with pytest.raises(AlertError) as incompatible:
        service.compare_baseline(baseline.id, local_run_id=run_bad_config_id)
    assert incompatible.value.code == "alert_config_incompatible"
    with pytest.raises(AlertError) as invalid_scope:
        service.compare_baseline(baseline.id, local_run_id=run_other_query_id)
    assert invalid_scope.value.code == "alert_scope_invalid"
    with pytest.raises(AlertError) as missing_query:
        service.capture_baseline(query="Coolant flow?")
    assert missing_query.value.code == "alert_scope_invalid"

    refreshed = service.compare_baseline(baseline.id, local_run_id=run2_id, refresh=True)
    assert refreshed.refreshed_baseline_id is not None
    assert refreshed.refreshed_baseline_id != baseline.id
    stored_baselines = service.list_baselines(query="Coolant flow?")
    assert len(stored_baselines) == 2
    old = service.get_baseline(baseline.id)
    assert old.snapshot_hash == baseline.snapshot_hash
    assert old.snapshot == baseline.snapshot


def test_alert_lifecycle_archived_collection_and_malformed_provenance(
    engine: Engine,
) -> None:
    ids = _seed(engine)
    service = AlertService(engine=engine)
    baseline = service.capture_baseline(ids["collection_id"])
    with session_scope(engine) as session:
        _add_claim_row(
            session,
            ids["paper_id"],
            quote="Coolant flow has new supporting evidence.",
            chunk_index=3,
        )
    result = service.compare_baseline(baseline.id)
    assert len(result.alerts) == 1
    alert_id = result.alerts[0].id
    assert service.get_alert(result.alerts[0].alert_key).id == alert_id

    acknowledged = service.acknowledge_alert(alert_id, reviewer="reviewer-a", note="Triaged")
    assert acknowledged.status == "acknowledged"
    assert acknowledged.reviewer == "reviewer-a"
    assert acknowledged.review_note == "Triaged"
    with pytest.raises(AlertError) as empty_reason:
        service.dismiss_alert(alert_id, "   ")
    assert empty_reason.value.code == "invalid_argument"
    dismissed = service.dismiss_alert(alert_id, reason="Duplicate evidence", reviewer="reviewer-a")
    assert dismissed.status == "dismissed"
    assert dismissed.review_note == "Duplicate evidence"
    with pytest.raises(AlertError) as relaunch:
        service.acknowledge_alert(alert_id)
    assert relaunch.value.code == "invalid_status_transition"
    assert service.list_alerts(ids["collection_id"], status="dismissed")[0].id == alert_id
    assert service.list_alerts(ids["collection_id"], kind="new_supporting_evidence")

    ids["library"].archive_collection(ids["collection_id"])
    assert service.list_alerts(ids["collection_id"])[0].id == alert_id
    with pytest.raises(AlertError) as archived:
        service.capture_baseline(ids["collection_id"])
    assert archived.value.code == "collection_archived"
    with pytest.raises(AlertError) as archived_compare:
        service.compare_baseline(baseline.id)
    assert archived_compare.value.code == "collection_archived"
    with pytest.raises(AlertError) as archived_mutation:
        service.acknowledge_alert(alert_id)
    assert archived_mutation.value.code == "collection_archived"
    ids["library"].unarchive_collection(ids["collection_id"])

    pure = dict(baseline.snapshot)
    tampered = {
        **baseline.snapshot,
        "evidence": {
            key: {**value, "quote_hash": "0" * 64}
            for key, value in baseline.snapshot["evidence"].items()
        },
    }
    assert pure["schema_version"] == "alert-baseline-v1"
    with pytest.raises(AlertError) as malformed:
        classify_alert_deltas(baseline.snapshot, tampered)
    assert malformed.value.code == "alert_compare_failed"
    with pytest.raises(AlertError) as not_found:
        service.compare_baseline("missing")
    assert not_found.value.code == "alert_baseline_not_found"


def test_alert_collection_cascade_export_roundtrip_and_source_retention(
    engine: Engine, tmp_path: Path
) -> None:
    ids = _seed(engine)
    service = AlertService(engine=engine)
    baseline = service.capture_baseline(ids["collection_id"])
    with session_scope(engine) as session:
        _add_claim_row(
            session,
            ids["paper_id"],
            quote="Coolant flow gains supporting evidence after baseline.",
            chunk_index=4,
        )
    result = service.compare_baseline(baseline.id)
    assert result.alerts

    archive_path = tmp_path / "alerts-library.zip"
    exported = export_library(engine, archive_path)
    assert exported.manifest.counts["alert_baselines"] == 1
    assert exported.manifest.counts["alert_comparisons"] == 1
    assert exported.manifest.counts["alert_records"] == len(result.alerts)

    target_url = f"sqlite:///{tmp_path / 'imported.db'}"
    run_migrations(target_url)
    target_engine = create_db_engine(target_url)
    try:
        imported = import_export(target_engine, archive_path)
        assert imported.imported_counts["alert_records"] == len(result.alerts)
        imported_service = AlertService(engine=target_engine)
        imported_alerts = imported_service.list_alerts(ids["collection_id"])
        assert [item.alert_key for item in imported_alerts] == [
            item.alert_key for item in result.alerts
        ]
    finally:
        target_engine.dispose()

    deletion = DeletionService(engine=engine)
    manifest = deletion.prepare_delete("collection", ids["collection_id"])
    affected = {item.table: item.count for item in manifest.affected}
    assert affected["alert_baselines"] == 1
    assert affected["alert_comparisons"] == 1
    assert affected["alert_records"] == len(result.alerts)
    deletion.execute_delete("collection", ids["collection_id"], manifest.confirmation_token)
    with session_scope(engine) as session:
        assert session.get(Collection, ids["collection_id"]) is None
    assert _count(engine, AlertBaseline) == 0
    assert _count(engine, AlertComparison) == 0
    assert _count(engine, AlertRecord) == 0
    with engine.connect() as conn:
        assert conn.execute(text("PRAGMA foreign_key_check")).all() == []


def test_saved_paper_deletion_retains_historical_alert_records(engine: Engine) -> None:
    ids = _seed(engine)
    service = AlertService(engine=engine)
    baseline = service.capture_baseline(ids["collection_id"])
    with session_scope(engine) as session:
        _add_claim_row(
            session,
            ids["paper_id"],
            quote="Coolant flow gains new evidence before paper deletion.",
            chunk_index=5,
        )
    result = service.compare_baseline(baseline.id)
    assert result.alerts
    alert_count = _count(engine, AlertRecord)
    baseline_count = _count(engine, AlertBaseline)
    deletion = DeletionService(engine=engine)
    manifest = deletion.prepare_delete("saved_paper", ids["saved_paper_id"])
    assert not {
        "alert_baselines",
        "alert_comparisons",
        "alert_records",
    } & {item.table for item in manifest.affected}
    deletion.execute_delete(
        "saved_paper",
        ids["saved_paper_id"],
        manifest.confirmation_token,
    )
    assert _count(engine, AlertRecord) == alert_count
    assert _count(engine, AlertBaseline) == baseline_count
    assert [item.id for item in service.list_alerts(ids["collection_id"])] == [
        item.id for item in result.alerts
    ]
