"""Deterministic new-evidence baseline snapshots, alert comparisons, and feed lifecycle."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from synapse.config import Settings, ensure_runtime_dirs, get_settings
from synapse.core.alerts import (
    ALERT_BASELINE_SCHEMA_VERSION,
    ALERT_KIND_SET,
    AlertCandidate,
    AlertError,
    alert_sort_key,
    classify_alert_deltas,
    compute_snapshot_hash,
)
from synapse.core.audit import canonical_json, sha256_json
from synapse.core.evidence import compute_claim_key, normalize_claim_part, quote_hash
from synapse.db.base import AlertScopeKind, AlertSourceKind, AlertStatus, utcnow
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import (
    AlertBaseline,
    AlertComparison,
    AlertRecord,
    ClaimEvidence,
    Collection,
    CollectionLocalRun,
    CollectionRun,
    DocumentClaim,
    IngestionJob,
    LedgerClaim,
    LedgerClaimEvidence,
    LocalRun,
    Paper,
    Run,
)
from synapse.db.repositories import (
    CollectionRepository,
    IngestionRepository,
    PaperRepository,
    RunRepository,
)

AlertStatusValue = Literal["open", "acknowledged", "dismissed"]
AlertKindLiteral = Literal[
    "new_supporting_evidence",
    "new_opposing_evidence",
    "new_contradiction",
    "gap_filled",
    "new_transfer_candidate",
    "source_document_changed",
    "source_document_retracted",
]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AlertBaselineSummary(_StrictModel):
    id: str
    collection_id: str | None = None
    scope_kind: str
    scope_key: str
    label: str | None = None
    query: str | None = None
    source_kind: str
    source_run_id: str | None = None
    source_local_run_id: str | None = None
    schema_version: str
    snapshot_hash: str
    counts: dict[str, int] = Field(default_factory=dict)
    created_at: str


class AlertBaselineDetail(AlertBaselineSummary):
    snapshot: dict[str, Any] = Field(default_factory=dict)


class AlertRecordView(_StrictModel):
    id: str
    alert_key: str
    collection_id: str | None = None
    baseline_id: str
    comparison_id: str
    alert_kind: AlertKindLiteral
    status: AlertStatusValue
    title: str
    summary: str
    claim_key: str | None = None
    pattern_id: str | None = None
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None
    polarity: str | None = None
    document_id: int | None = None
    paper_id: int | None = None
    run_id: str | None = None
    local_run_id: str | None = None
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    reviewer: str | None = None
    review_note: str | None = None
    reviewed_at: str | None = None
    created_at: str
    updated_at: str


class AlertComparisonResult(_StrictModel):
    baseline_id: str
    comparison_id: str
    collection_id: str | None = None
    baseline_snapshot_hash: str
    new_snapshot_hash: str
    alerts: list[AlertRecordView] = Field(default_factory=list)
    counts: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    config_provenance: dict[str, Any] = Field(default_factory=dict)
    created: bool = True
    refreshed_baseline_id: str | None = None


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _collection_scope_key(collection_id: str) -> str:
    return f"collection:{collection_id}"


def _query_scope_key(query: str) -> str:
    normalized = normalize_claim_part(query)
    return f"query:{sha256_json({'query': normalized})}"


def _source_value(value: Any) -> str:
    return value.value if hasattr(value, "value") else str(value)


def _truthy_marker(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().casefold() in {"1", "true", "yes", "retracted", "withdrawn"}
    return False


def _retraction_state(metadata: Mapping[str, Any]) -> tuple[bool, str | None]:
    status = str(metadata.get("retraction_status") or "").strip().casefold()
    retracted = (
        _truthy_marker(metadata.get("retracted"))
        or _truthy_marker(metadata.get("is_retracted"))
        or status in {"retracted", "retraction", "withdrawn"}
    )
    if not retracted:
        return False, None
    reason = (
        metadata.get("retraction_reason")
        or metadata.get("retraction_notice")
        or metadata.get("retraction_status")
    )
    return True, str(reason) if reason is not None else None


def _stable_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "format",
        "page_count",
        "title",
        "authors",
        "publication_year",
        "doi",
        "retracted",
        "is_retracted",
        "retraction_status",
        "retraction_reason",
        "retraction_notice",
    )
    return {key: metadata.get(key) for key in keys if key in metadata}


def _document_payload(paper: Paper, job: IngestionJob | None) -> dict[str, Any]:
    metadata = dict(job.parsed_metadata or {}) if job is not None else {}
    retracted, retraction_reason = _retraction_state(metadata)
    return {
        "document_id": int(paper.id),
        "paper_id": int(paper.id),
        "source": _source_value(paper.source),
        "source_id": paper.source_id,
        "pmid": paper.pmid,
        "doi": paper.doi,
        "title": paper.title,
        "content_hash": paper.content_hash,
        "is_local_document": job is not None,
        "document_content_sha256": job.content_sha256 if job is not None else None,
        "retracted": retracted,
        "retraction_reason": retraction_reason,
        "metadata_sha256": sha256_json(_stable_metadata(metadata)),
    }


def _stance_from_polarity(polarity: str | None) -> str:
    cleaned = str(polarity or "positive").casefold()
    if cleaned == "negative":
        return "opposing"
    if cleaned in {"neutral", "mixed"}:
        return "context"
    return "supporting"


def _config_provenance(
    *,
    domain_profiles: Sequence[str] = (),
    domain_profile_versions: Sequence[str] = (),
    pattern_versions: Sequence[str] = (),
    validation_templates: Sequence[str] = (),
    scoring_profile_hashes: Sequence[str] = (),
    claim_schemas: Sequence[str] = (),
    pipeline_versions: Sequence[str] = (),
    config_fingerprints: Sequence[str] = (),
    scope_fingerprint: str | None = None,
    observed: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "domain_profiles": sorted({str(item) for item in domain_profiles if str(item)}),
        "domain_profile_versions": sorted(
            {str(item) for item in domain_profile_versions if str(item)}
        ),
        "pattern_versions": sorted({str(item) for item in pattern_versions if str(item)}),
        "validation_templates": sorted({str(item) for item in validation_templates if str(item)}),
        "scoring_profile_hashes": sorted(
            {str(item) for item in scoring_profile_hashes if str(item)}
        ),
        "claim_schemas": sorted({str(item) for item in claim_schemas if str(item)}),
        "pipeline_versions": sorted({str(item) for item in pipeline_versions if str(item)}),
        "config_fingerprints": sorted({str(item) for item in config_fingerprints if str(item)}),
        "scope_fingerprint": scope_fingerprint,
    }
    if observed:
        payload["observed"] = {
            key: sorted({str(item) for item in value if str(item)})
            if isinstance(value, (list, tuple, set, frozenset))
            else value
            for key, value in sorted(observed.items())
        }
    return payload


def _normalize_pattern_evidence(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    quote = entry.get("quote")
    if not isinstance(quote, str) or not quote:
        return None
    raw_document_id = entry.get("document_id")
    if isinstance(raw_document_id, bool) or not isinstance(raw_document_id, int):
        return None
    raw_chunk = entry.get("chunk_index", 0)
    try:
        chunk_index = max(0, int(raw_chunk))
    except (TypeError, ValueError):
        chunk_index = 0
    confidence = entry.get("confidence")
    return {
        "document_id": raw_document_id,
        "chunk_index": chunk_index,
        "quote": quote,
        "quote_hash": quote_hash(quote),
        "role": str(entry.get("role") or "support"),
        "claim_key": str(entry.get("claim_key")) if entry.get("claim_key") is not None else None,
        "subject": str(entry.get("subject")) if entry.get("subject") is not None else None,
        "predicate": str(entry.get("predicate")) if entry.get("predicate") is not None else None,
        "object": str(entry.get("object")) if entry.get("object") is not None else None,
        "claim_polarity": str(entry.get("claim_polarity") or "positive"),
        "relation_polarity": str(entry.get("relation_polarity") or "neutral"),
        "effective_polarity": str(entry.get("effective_polarity") or "neutral"),
        "confidence": float(confidence) if isinstance(confidence, (int, float)) else None,
    }


def _pattern_evidence_key(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        entry.get("document_id"),
        entry.get("chunk_index"),
        entry.get("role"),
        entry.get("claim_key"),
        entry.get("quote_hash"),
    )


def _fallback_pattern_id(kind: str, raw: Mapping[str, Any], claim_keys: Sequence[str]) -> str:
    digest = sha256_json(
        {
            "kind": kind,
            "subject": str(raw.get("subject") or ""),
            "object": str(raw.get("object") or ""),
            "relation": str(raw.get("relation") or ""),
            "claim_keys": sorted(claim_keys),
        }
    )
    return f"{kind}:{digest[:16]}"


def _patterns_from_reports(reports: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    patterns: dict[str, dict[str, Any]] = {}
    for report in sorted(reports, key=canonical_json):
        raw_patterns = report.get("patterns")
        if not isinstance(raw_patterns, list):
            continue
        for raw in sorted(
            (item for item in raw_patterns if isinstance(item, Mapping)),
            key=canonical_json,
        ):
            kind = str(raw.get("kind") or "")
            if not kind:
                continue
            raw_evidence = raw.get("evidence")
            evidence: list[dict[str, Any]] = []
            if isinstance(raw_evidence, Sequence) and not isinstance(raw_evidence, (str, bytes)):
                for item in raw_evidence:
                    if not isinstance(item, Mapping):
                        continue
                    normalized = _normalize_pattern_evidence(item)
                    if normalized is not None:
                        evidence.append(normalized)
            if not evidence:
                continue
            raw_claim_keys = raw.get("claim_keys")
            claim_keys = sorted(
                {
                    str(item)
                    for item in (
                        raw_claim_keys
                        if isinstance(raw_claim_keys, Sequence)
                        and not isinstance(raw_claim_keys, (str, bytes))
                        else []
                    )
                    if item is not None and str(item)
                }
            )
            raw_document_ids = raw.get("document_ids")
            document_ids = sorted(
                {
                    int(item)
                    for item in (
                        raw_document_ids
                        if isinstance(raw_document_ids, Sequence)
                        and not isinstance(raw_document_ids, (str, bytes))
                        else []
                    )
                    if isinstance(item, int) and not isinstance(item, bool)
                }
            )
            if not document_ids:
                document_ids = sorted({int(item["document_id"]) for item in evidence})
            pattern_id = str(raw.get("pattern_id") or _fallback_pattern_id(kind, raw, claim_keys))
            concepts = sorted(
                {str(item) for item in raw.get("concepts") or [] if item is not None and str(item)}
            )
            evidence_by_key = {_pattern_evidence_key(item): item for item in evidence}
            metadata = raw.get("metadata")
            metadata_payload = dict(metadata) if isinstance(metadata, Mapping) else {}
            existing = patterns.get(pattern_id)
            if existing is not None:
                merged_evidence = {
                    _pattern_evidence_key(item): item for item in existing["evidence"]
                }
                merged_evidence.update(evidence_by_key)
                existing["evidence"] = sorted(
                    merged_evidence.values(),
                    key=lambda item: (
                        int(item["document_id"]),
                        int(item["chunk_index"]),
                        str(item.get("role") or ""),
                        str(item.get("claim_key") or ""),
                        str(item.get("quote_hash") or ""),
                    ),
                )
                existing["document_ids"] = sorted(set(existing["document_ids"]) | set(document_ids))
                existing["claim_keys"] = sorted(set(existing["claim_keys"]) | set(claim_keys))
                existing["concepts"] = sorted(set(existing["concepts"]) | set(concepts))
                continue
            patterns[pattern_id] = {
                "pattern_id": pattern_id,
                "kind": kind,
                "title": str(raw.get("title") or f"{kind}: {pattern_id}"),
                "summary": str(raw.get("summary") or ""),
                "subject": str(raw.get("subject") or ""),
                "object": str(raw.get("object") or ""),
                "relation": str(raw.get("relation")) if raw.get("relation") is not None else None,
                "concepts": concepts,
                "document_ids": document_ids,
                "claim_keys": claim_keys,
                "evidence": sorted(
                    evidence_by_key.values(),
                    key=lambda item: (
                        int(item["document_id"]),
                        int(item["chunk_index"]),
                        str(item.get("role") or ""),
                        str(item.get("claim_key") or ""),
                        str(item.get("quote_hash") or ""),
                    ),
                ),
                "metadata": metadata_payload,
            }
    return patterns


def _local_report(run: LocalRun) -> dict[str, Any]:
    if isinstance(run.report, Mapping):
        return dict(run.report)
    raw_path = run.report_json_path
    if raw_path:
        path = Path(str(raw_path))
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                loaded = None
            if isinstance(loaded, Mapping):
                return dict(loaded)
    return {}


def _build_knowledge_sections(
    session: Session,
    paper_ids: Sequence[int],
    *,
    ledger_collection_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    sorted_paper_ids = sorted({int(item) for item in paper_ids})
    papers = (
        sorted(
            PaperRepository(session).get_many(sorted_paper_ids),
            key=lambda paper: int(paper.id),
        )
        if sorted_paper_ids
        else []
    )
    ingestion = IngestionRepository(session)
    documents: dict[str, Any] = {}
    doc_source_hash: dict[int, str] = {}
    for paper in papers:
        job = ingestion.get_completed_by_document_id(int(paper.id))
        payload = _document_payload(paper, job)
        documents[str(paper.id)] = payload
        doc_source_hash[int(paper.id)] = str(
            payload.get("document_content_sha256") or payload.get("content_hash") or ""
        )

    ledger_payload: dict[str, Any] = {}
    stance_overrides: dict[tuple[int, int | None], str] = {}
    ledger_evidence_rows: list[LedgerClaimEvidence] = []
    ledger_key_by_id: dict[str, str] = {}
    if ledger_collection_id is not None:
        ledger_claims = list(
            session.scalars(
                select(LedgerClaim)
                .where(LedgerClaim.collection_id == ledger_collection_id)
                .order_by(LedgerClaim.claim_key, LedgerClaim.id)
            )
        )
        ledger_key_by_id = {
            ledger_claim.id: ledger_claim.claim_key for ledger_claim in ledger_claims
        }
        for ledger_claim in ledger_claims:
            ledger_payload[ledger_claim.claim_key] = {
                "claim_key": ledger_claim.claim_key,
                "subject": ledger_claim.subject,
                "predicate": ledger_claim.predicate,
                "object": ledger_claim.object,
                "subject_normalized": ledger_claim.subject_normalized,
                "object_normalized": ledger_claim.object_normalized,
                "polarity": ledger_claim.polarity,
                "qualifiers": sorted(str(item) for item in (ledger_claim.qualifiers or [])),
                "status": ledger_claim.status,
                "evidence_counts": {"supporting": 0, "opposing": 0, "context": 0},
            }
        if ledger_claims:
            ledger_ids = [ledger_claim.id for ledger_claim in ledger_claims]
            ledger_evidence_rows = list(
                session.scalars(
                    select(LedgerClaimEvidence)
                    .where(LedgerClaimEvidence.ledger_claim_id.in_(ledger_ids))
                    .order_by(
                        LedgerClaimEvidence.ledger_claim_id,
                        LedgerClaimEvidence.document_claim_id,
                        LedgerClaimEvidence.claim_evidence_id,
                        LedgerClaimEvidence.id,
                    )
                )
            )
            for row in ledger_evidence_rows:
                claim_key = ledger_key_by_id.get(row.ledger_claim_id)
                if claim_key is None:
                    continue
                stance_overrides[(int(row.document_claim_id), row.claim_evidence_id)] = row.stance
                counts = ledger_payload[claim_key]["evidence_counts"]
                counts[row.stance] = int(counts.get(row.stance, 0)) + 1

    doc_claim_ids: set[int] = set()
    doc_claims: list[DocumentClaim] = []
    if sorted_paper_ids:
        doc_claims = list(
            session.scalars(
                select(DocumentClaim)
                .where(DocumentClaim.document_id.in_(sorted_paper_ids))
                .order_by(DocumentClaim.document_id, DocumentClaim.id)
            )
        )
        doc_claim_ids.update(int(claim.id) for claim in doc_claims)
    extra_doc_claim_ids = sorted(
        {int(row.document_claim_id) for row in ledger_evidence_rows} - doc_claim_ids
    )
    if extra_doc_claim_ids:
        doc_claims.extend(
            session.scalars(
                select(DocumentClaim)
                .where(DocumentClaim.id.in_(extra_doc_claim_ids))
                .order_by(DocumentClaim.document_id, DocumentClaim.id)
            )
        )
    doc_claims.sort(key=lambda claim: (int(claim.document_id), int(claim.id)))
    claim_ids = [int(claim.id) for claim in doc_claims]
    evidence_by_claim: dict[int, list[ClaimEvidence]] = {}
    if claim_ids:
        for span in session.scalars(
            select(ClaimEvidence)
            .where(ClaimEvidence.claim_id.in_(claim_ids))
            .order_by(ClaimEvidence.claim_id, ClaimEvidence.id)
        ):
            evidence_by_claim.setdefault(int(span.claim_id), []).append(span)

    claims: dict[str, Any] = {}
    evidence: dict[str, Any] = {}
    for claim in doc_claims:
        claim_key = claim.claim_key or compute_claim_key(
            subject=claim.subject_normalized or claim.subject,
            predicate=claim.predicate,
            object=claim.object_normalized or claim.object,
            polarity=claim.polarity or "positive",
            qualifiers=claim.qualifiers or [],
        )
        claim_payload = claims.setdefault(
            claim_key,
            {
                "claim_key": claim_key,
                "subject": claim.subject,
                "predicate": claim.predicate,
                "object": claim.object,
                "subject_normalized": claim.subject_normalized,
                "object_normalized": claim.object_normalized,
                "polarity": claim.polarity or "positive",
                "qualifiers": sorted(str(item) for item in (claim.qualifiers or [])),
                "document_ids": [],
                "evidence_keys": [],
                "confidence": float(claim.confidence),
            },
        )
        if int(claim.document_id) not in claim_payload["document_ids"]:
            claim_payload["document_ids"] = sorted(
                {*claim_payload["document_ids"], int(claim.document_id)}
            )
        claim_payload["confidence"] = max(
            float(claim_payload["confidence"]), float(claim.confidence)
        )
        spans = evidence_by_claim.get(int(claim.id), [])
        if spans:
            span_specs: list[
                tuple[int | None, int | None, int | None, int, str, bool, int | None]
            ] = [
                (
                    int(span.id),
                    span.section_index,
                    span.page,
                    int(span.chunk_index),
                    span.quote,
                    bool(span.verified),
                    int(span.id),
                )
                for span in sorted(spans, key=lambda item: (int(item.chunk_index), int(item.id)))
                if span.quote
            ]
        else:
            span_specs = [
                (
                    None,
                    None,
                    None,
                    int(claim.chunk_index),
                    claim.evidence_quote,
                    True,
                    None,
                )
            ]
        for (
            claim_evidence_id,
            section_index,
            page,
            chunk_index,
            quote,
            verified,
            _,
        ) in span_specs:
            stance = (
                stance_overrides.get((int(claim.id), claim_evidence_id))
                or stance_overrides.get((int(claim.id), None))
                or _stance_from_polarity(claim.polarity)
            )
            digest = quote_hash(quote)
            evidence_id = sha256_json(
                {
                    "document_id": int(claim.document_id),
                    "claim_key": claim_key,
                    "chunk_index": chunk_index,
                    "quote_hash": digest,
                    "stance": stance,
                }
            )
            if evidence_id not in evidence:
                evidence[evidence_id] = {
                    "evidence_id": evidence_id,
                    "document_id": int(claim.document_id),
                    "paper_id": int(claim.document_id),
                    "chunk_index": chunk_index,
                    "section_index": section_index,
                    "page": page,
                    "quote": quote,
                    "quote_hash": digest,
                    "claim_key": claim_key,
                    "stance": stance,
                    "document_claim_id": int(claim.id),
                    "claim_evidence_id": claim_evidence_id,
                    "subject": claim.subject,
                    "predicate": claim.predicate,
                    "object": claim.object,
                    "polarity": claim.polarity or "positive",
                    "confidence": float(claim.confidence),
                    "verified": verified,
                    "source_content_hash": doc_source_hash.get(int(claim.document_id), ""),
                }
            if evidence_id not in claim_payload["evidence_keys"]:
                claim_payload["evidence_keys"] = sorted(
                    {*claim_payload["evidence_keys"], evidence_id}
                )
    return documents, claims, evidence, ledger_payload


def _collection_scope_fingerprint(documents: Mapping[str, Any]) -> str:
    return sha256_json(
        sorted(
            (
                {
                    "document_id": payload.get("document_id"),
                    "content_hash": payload.get("content_hash"),
                    "document_content_sha256": payload.get("document_content_sha256"),
                }
                for payload in documents.values()
            ),
            key=lambda item: int(item["document_id"]) if item["document_id"] is not None else -1,
        )
    )


def _run_summary_local(run: LocalRun, report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": "local_run",
        "query": str(report.get("query") or run.query),
        "domain_profile": str(report.get("domain_profile") or run.domain_profile),
        "domain_profile_version": str(report.get("domain_profile_version") or ""),
        "pattern_version": str(report.get("pattern_version") or "pattern-v1"),
        "report_schema_version": str(report.get("schema_version") or ""),
        "document_ids": sorted(
            int(item)
            for item in (report.get("document_ids") or run.document_ids or [])
            if isinstance(item, int) and not isinstance(item, bool)
        ),
    }


def _run_summary_pipeline(run: Run) -> dict[str, Any]:
    return {
        "kind": "pipeline_run",
        "pipeline_version": run.pipeline_version,
        "config_hash": run.config_hash,
        "entity_a": run.entity_a_text,
        "entity_c": run.entity_c_text,
    }


def _build_collection_snapshot(session: Session, collection: Collection) -> dict[str, Any]:
    rows = CollectionRepository(session).list_paper_rows(collection.id)
    paper_ids = sorted({int(paper.id) for _, _, paper in rows})
    documents, claims, evidence, ledger_payload = _build_knowledge_sections(
        session,
        paper_ids,
        ledger_collection_id=collection.id,
    )
    local_runs = list(
        session.scalars(
            select(LocalRun)
            .join(CollectionLocalRun, CollectionLocalRun.local_run_id == LocalRun.id)
            .where(CollectionLocalRun.collection_id == collection.id)
            .order_by(LocalRun.id)
        )
    )
    reports = [_local_report(run) for run in local_runs]
    patterns = _patterns_from_reports(reports)
    pipeline_runs = list(
        session.scalars(
            select(Run)
            .join(CollectionRun, CollectionRun.run_id == Run.id)
            .where(CollectionRun.collection_id == collection.id)
            .order_by(Run.id)
        )
    )
    run_summaries_raw = [
        *(_run_summary_local(run, report) for run, report in zip(local_runs, reports, strict=True)),
        *(_run_summary_pipeline(run) for run in pipeline_runs),
    ]
    run_summaries = sorted(
        {canonical_json(item): item for item in run_summaries_raw}.values(),
        key=canonical_json,
    )
    pattern_versions = sorted(
        {str(report.get("pattern_version")) for report in reports if report.get("pattern_version")}
    ) or ["pattern-v1"]
    config = _config_provenance(
        pattern_versions=pattern_versions,
        claim_schemas=["claim-v1"],
        scope_fingerprint=_collection_scope_fingerprint(documents),
        observed={
            "domain_profiles": [
                *(str(run.domain_profile) for run in local_runs),
                *(str(report.get("domain_profile") or "") for report in reports),
            ],
            "pipeline_versions": [str(run.pipeline_version) for run in pipeline_runs],
            "config_fingerprints": [
                str(run.config_hash) for run in pipeline_runs if run.config_hash
            ],
        },
    )
    return {
        "schema_version": ALERT_BASELINE_SCHEMA_VERSION,
        "scope": {
            "scope_kind": AlertScopeKind.COLLECTION.value,
            "scope_key": _collection_scope_key(collection.id),
            "collection_id": collection.id,
            "collection_name": collection.name,
            "collection_kind": _source_value(collection.kind),
            "query": None,
            "source_kind": AlertSourceKind.COLLECTION.value,
        },
        "config_provenance": config,
        "documents": documents,
        "claims": claims,
        "evidence": evidence,
        "ledger_claims": ledger_payload,
        "patterns": patterns,
        "runs": run_summaries,
        "warnings": [],
    }


def _build_local_query_snapshot(
    session: Session,
    run: LocalRun,
    query_text: str,
    *,
    collection_id: str | None,
) -> dict[str, Any]:
    if run.status != "completed":
        raise AlertError(
            f"local run {run.id} is not completed (status={run.status})",
            code="subject_not_completed",
        )
    report = _local_report(run)
    documents, claims, evidence, ledger_payload = _build_knowledge_sections(
        session,
        run.document_ids or [],
        ledger_collection_id=collection_id,
    )
    patterns = _patterns_from_reports([report])
    warnings: list[str] = []
    raw_warnings = report.get("warnings")
    if isinstance(raw_warnings, Sequence) and not isinstance(raw_warnings, (str, bytes)):
        warnings = sorted({str(item) for item in raw_warnings if item is not None and str(item)})
    if not report:
        warnings.append("local_report_missing")
    config = _config_provenance(
        domain_profiles=[str(report.get("domain_profile") or run.domain_profile)],
        domain_profile_versions=[str(report.get("domain_profile_version") or "")],
        pattern_versions=[str(report.get("pattern_version") or "pattern-v1")],
        validation_templates=[str(report.get("validation_template") or "")],
        scoring_profile_hashes=[str(report.get("scoring_profile_hash") or "")],
        claim_schemas=[str(report.get("claim_schema") or "")],
        pipeline_versions=[],
        config_fingerprints=[],
        scope_fingerprint=run.scope_fingerprint,
    )
    return {
        "schema_version": ALERT_BASELINE_SCHEMA_VERSION,
        "scope": {
            "scope_kind": AlertScopeKind.QUERY.value,
            "scope_key": _query_scope_key(query_text),
            "collection_id": collection_id,
            "collection_name": None,
            "collection_kind": None,
            "query": query_text,
            "source_kind": AlertSourceKind.LOCAL_RUN.value,
        },
        "config_provenance": config,
        "documents": documents,
        "claims": claims,
        "evidence": evidence,
        "ledger_claims": ledger_payload,
        "patterns": patterns,
        "runs": [_run_summary_local(run, report)],
        "warnings": sorted(set(warnings)),
    }


def _pipeline_config_provenance(run: Run) -> dict[str, Any]:
    config_snapshot = dict(run.config_snapshot or {})
    raw_config = config_snapshot.get("config")
    config = dict(raw_config) if isinstance(raw_config, Mapping) else config_snapshot
    raw_domain_profile = config.get("domain_profile")
    if isinstance(raw_domain_profile, Mapping):
        domain_profile = str(
            raw_domain_profile.get("name") or raw_domain_profile.get("domain_profile") or ""
        )
    else:
        domain_profile = str(raw_domain_profile or "")
    domain_profile_version = str(
        config.get("domain_profile_version")
        or (raw_domain_profile.get("version") if isinstance(raw_domain_profile, Mapping) else "")
    )
    return _config_provenance(
        domain_profiles=[domain_profile],
        domain_profile_versions=[domain_profile_version],
        pattern_versions=[],
        validation_templates=[str(config.get("validation_template") or "")],
        scoring_profile_hashes=[],
        claim_schemas=[str(config.get("claim_schema") or "")],
        pipeline_versions=[str(run.pipeline_version)],
        config_fingerprints=[str(run.config_hash)] if run.config_hash else [],
    )


def _build_pipeline_query_snapshot(
    session: Session,
    run: Run,
    query_text: str,
    *,
    collection_id: str | None,
) -> dict[str, Any]:
    status = _source_value(run.status)
    if status != "completed":
        raise AlertError(
            f"run {run.id} is not completed (status={status})",
            code="subject_not_completed",
        )
    run_papers = RunRepository(session).get_papers(run.id)
    paper_ids = sorted({int(row.paper_id) for row in run_papers})
    documents, claims, evidence, ledger_payload = _build_knowledge_sections(
        session,
        paper_ids,
        ledger_collection_id=collection_id,
    )
    config = _pipeline_config_provenance(run)
    config["scope_fingerprint"] = None
    return {
        "schema_version": ALERT_BASELINE_SCHEMA_VERSION,
        "scope": {
            "scope_kind": AlertScopeKind.QUERY.value,
            "scope_key": _query_scope_key(query_text),
            "collection_id": collection_id,
            "collection_name": None,
            "collection_kind": None,
            "query": query_text,
            "source_kind": AlertSourceKind.PIPELINE_RUN.value,
        },
        "config_provenance": config,
        "documents": documents,
        "claims": claims,
        "evidence": evidence,
        "ledger_claims": ledger_payload,
        "patterns": {},
        "runs": [_run_summary_pipeline(run)],
        "warnings": [],
    }


def _baseline_counts(snapshot: Mapping[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for section in ("documents", "claims", "evidence", "ledger_claims", "patterns"):
        value = snapshot.get(section)
        counts[section] = len(value) if isinstance(value, (Mapping, Sequence)) else 0
    return counts


def _baseline_summary(row: AlertBaseline) -> AlertBaselineSummary:
    snapshot = dict(row.snapshot or {})
    return AlertBaselineSummary(
        id=row.id,
        collection_id=row.collection_id,
        scope_kind=row.scope_kind,
        scope_key=row.scope_key,
        label=row.label,
        query=row.query,
        source_kind=row.source_kind,
        source_run_id=row.source_run_id,
        source_local_run_id=row.source_local_run_id,
        schema_version=row.schema_version,
        snapshot_hash=row.snapshot_hash,
        counts=_baseline_counts(snapshot),
        created_at=row.created_at.isoformat(),
    )


def _baseline_detail(row: AlertBaseline) -> AlertBaselineDetail:
    snapshot = dict(row.snapshot or {})
    return AlertBaselineDetail(
        **_baseline_summary(row).model_dump(),
        snapshot=snapshot,
    )


def _record_view(row: AlertRecord) -> AlertRecordView:
    return AlertRecordView(
        id=row.id,
        alert_key=row.alert_key,
        collection_id=row.collection_id,
        baseline_id=row.baseline_id,
        comparison_id=row.comparison_id,
        alert_kind=row.alert_kind,  # type: ignore[arg-type]
        status=row.status,  # type: ignore[arg-type]
        title=row.title,
        summary=row.summary,
        claim_key=row.claim_key,
        pattern_id=row.pattern_id,
        subject=row.subject,
        predicate=row.predicate,
        object=row.object,
        polarity=row.polarity,
        document_id=row.document_id,
        paper_id=row.paper_id,
        run_id=row.run_id,
        local_run_id=row.local_run_id,
        evidence=[dict(item) for item in (row.evidence or [])],
        provenance=dict(row.provenance or {}),
        reviewer=row.reviewer,
        review_note=row.review_note,
        reviewed_at=_iso(row.reviewed_at),
        created_at=row.created_at.isoformat(),
        updated_at=row.updated_at.isoformat(),
    )


class AlertService:
    """Deterministic new-evidence baselines, comparisons, and alert feed management."""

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
            raise ValueError("alert clock must return timezone-aware datetimes")
        return value.astimezone(UTC)

    @staticmethod
    def _require_collection(session: Session, collection_id: str) -> Collection:
        collection = session.get(Collection, collection_id)
        if collection is None:
            raise AlertError(f"collection not found: {collection_id}", code="collection_not_found")
        return collection

    @classmethod
    def _require_active_collection(cls, session: Session, collection_id: str) -> Collection:
        collection = cls._require_collection(session, collection_id)
        if collection.archived_at is not None:
            raise AlertError(
                f"collection is archived: {collection_id}",
                code="collection_archived",
            )
        return collection

    @staticmethod
    def _require_baseline(session: Session, baseline_id: str) -> AlertBaseline:
        baseline = session.get(AlertBaseline, baseline_id)
        if baseline is None:
            raise AlertError(
                f"alert baseline not found: {baseline_id}", code="alert_baseline_not_found"
            )
        return baseline

    @staticmethod
    def _require_alert(session: Session, alert_id: str) -> AlertRecord:
        row = session.get(AlertRecord, alert_id)
        if row is None:
            row = session.scalar(select(AlertRecord).where(AlertRecord.alert_key == alert_id))
        if row is None:
            raise AlertError(f"alert not found: {alert_id}", code="alert_not_found")
        return row

    @classmethod
    def _require_mutable_alert(cls, session: Session, row: AlertRecord) -> None:
        if row.collection_id is not None:
            cls._require_active_collection(session, row.collection_id)

    def capture_baseline(
        self,
        collection_id: str | None = None,
        *,
        query: str | None = None,
        run_id: str | None = None,
        local_run_id: str | None = None,
        label: str | None = None,
    ) -> AlertBaselineDetail:
        """Capture an immutable deterministic snapshot for a collection or query."""
        with session_scope(self._engine) as session:
            association: Collection | None = None
            if collection_id is not None:
                association = self._require_active_collection(session, collection_id)
            query_based = query is not None or run_id is not None or local_run_id is not None
            if query_based:
                if (run_id is None) == (local_run_id is None):
                    raise AlertError(
                        "query baseline requires exactly one of run_id or local_run_id",
                        code="alert_scope_invalid",
                    )
                query_text = (query or "").strip()
                if run_id is not None:
                    run = session.get(Run, run_id)
                    if run is None:
                        raise AlertError(f"run not found: {run_id}", code="run_not_found")
                    if not query_text:
                        query_text = f"{run.entity_a_text} -> {run.entity_c_text}"
                    if not query_text:
                        raise AlertError(
                            "query baseline requires a non-empty query",
                            code="alert_scope_invalid",
                        )
                    snapshot = _build_pipeline_query_snapshot(
                        session,
                        run,
                        query_text,
                        collection_id=association.id if association is not None else None,
                    )
                    source_kind = AlertSourceKind.PIPELINE_RUN.value
                    source_run_id: str | None = run.id
                    source_local_run_id: str | None = None
                    collection_assoc = association.id if association is not None else None
                else:
                    if local_run_id is None:
                        raise AlertError(
                            "query baseline requires a local_run_id",
                            code="alert_scope_invalid",
                        )
                    local_run = session.get(LocalRun, local_run_id)
                    if local_run is None:
                        raise AlertError(
                            f"local run not found: {local_run_id}", code="run_not_found"
                        )
                    if not query_text:
                        query_text = local_run.query.strip()
                    if not query_text:
                        raise AlertError(
                            "query baseline requires a non-empty query",
                            code="alert_scope_invalid",
                        )
                    if normalize_claim_part(query_text) != normalize_claim_part(local_run.query):
                        raise AlertError(
                            "query text does not match the supplied local run query",
                            code="alert_scope_invalid",
                        )
                    collection_assoc = (
                        association.id if association is not None else local_run.scope_collection_id
                    )
                    if (
                        collection_assoc is not None
                        and session.get(Collection, collection_assoc) is None
                    ):
                        collection_assoc = None
                    snapshot = _build_local_query_snapshot(
                        session,
                        local_run,
                        query_text,
                        collection_id=collection_assoc,
                    )
                    source_kind = AlertSourceKind.LOCAL_RUN.value
                    source_run_id = None
                    source_local_run_id = local_run.id
                scope_kind = AlertScopeKind.QUERY.value
                scope_key = _query_scope_key(query_text)
                stored_query: str | None = query_text
            else:
                if association is None:
                    raise AlertError(
                        "collection baseline requires a collection_id",
                        code="alert_scope_invalid",
                    )
                snapshot = _build_collection_snapshot(session, association)
                scope_kind = AlertScopeKind.COLLECTION.value
                scope_key = _collection_scope_key(association.id)
                stored_query = None
                source_kind = AlertSourceKind.COLLECTION.value
                source_run_id = None
                source_local_run_id = None
                collection_assoc = association.id
            snapshot_hash = compute_snapshot_hash(snapshot)
            existing = session.scalar(
                select(AlertBaseline).where(
                    AlertBaseline.scope_key == scope_key,
                    AlertBaseline.snapshot_hash == snapshot_hash,
                )
            )
            if existing is not None:
                return _baseline_detail(existing)
            now = self._now()
            row = AlertBaseline(
                id=str(uuid4()),
                collection_id=collection_assoc,
                scope_kind=scope_kind,
                scope_key=scope_key,
                label=label.strip() if isinstance(label, str) and label.strip() else None,
                query=stored_query,
                source_kind=source_kind,
                source_run_id=source_run_id,
                source_local_run_id=source_local_run_id,
                schema_version=ALERT_BASELINE_SCHEMA_VERSION,
                snapshot_hash=snapshot_hash,
                snapshot=snapshot,
                created_at=now,
            )
            session.add(row)
            session.flush()
            return _baseline_detail(row)

    def list_baselines(
        self,
        collection_id: str | None = None,
        *,
        query: str | None = None,
    ) -> list[AlertBaselineSummary]:
        with session_scope(self._engine) as session:
            stmt = select(AlertBaseline)
            if collection_id is not None:
                self._require_collection(session, collection_id)
                stmt = stmt.where(AlertBaseline.collection_id == collection_id)
            rows = list(session.scalars(stmt.order_by(AlertBaseline.created_at, AlertBaseline.id)))
            if query is not None:
                normalized = normalize_claim_part(query)
                rows = [
                    row
                    for row in rows
                    if row.query is not None and normalize_claim_part(row.query) == normalized
                ]
            return [_baseline_summary(row) for row in rows]

    def get_baseline(self, baseline_id: str) -> AlertBaselineDetail:
        with session_scope(self._engine) as session:
            return _baseline_detail(self._require_baseline(session, baseline_id))

    def compare_baseline(
        self,
        baseline_id: str,
        *,
        run_id: str | None = None,
        local_run_id: str | None = None,
        refresh: bool = False,
    ) -> AlertComparisonResult:
        """Compare a baseline against current collection state or a specified run."""
        with session_scope(self._engine) as session:
            baseline = self._require_baseline(session, baseline_id)
            collection: Collection | None = None
            if baseline.collection_id is not None:
                collection = self._require_active_collection(session, baseline.collection_id)
            if run_id is not None and local_run_id is not None:
                raise AlertError(
                    "provide at most one of run_id or local_run_id",
                    code="alert_scope_invalid",
                )
            if baseline.scope_kind == AlertScopeKind.COLLECTION.value:
                if run_id is not None or local_run_id is not None:
                    raise AlertError(
                        "collection baseline compare does not accept run ids",
                        code="alert_scope_invalid",
                    )
                if collection is None:
                    raise AlertError(
                        "collection baseline is missing its collection",
                        code="alert_scope_invalid",
                    )
                snapshot = _build_collection_snapshot(session, collection)
                refreshed_source_run_id = baseline.source_run_id
                refreshed_source_local_run_id = baseline.source_local_run_id
            else:
                query_text = baseline.query or ""
                if run_id is None and local_run_id is None:
                    if (
                        baseline.source_kind == AlertSourceKind.LOCAL_RUN.value
                        and baseline.source_local_run_id is not None
                    ):
                        local_run_id = baseline.source_local_run_id
                    elif (
                        baseline.source_kind == AlertSourceKind.PIPELINE_RUN.value
                        and baseline.source_run_id is not None
                    ):
                        run_id = baseline.source_run_id
                    else:
                        raise AlertError(
                            "query baseline has no source run to compare",
                            code="alert_scope_invalid",
                        )
                collection_assoc = baseline.collection_id
                if run_id is not None:
                    run = session.get(Run, run_id)
                    if run is None:
                        raise AlertError(f"run not found: {run_id}", code="run_not_found")
                    snapshot = _build_pipeline_query_snapshot(
                        session,
                        run,
                        query_text or f"{run.entity_a_text} -> {run.entity_c_text}",
                        collection_id=collection_assoc,
                    )
                    refreshed_source_run_id = run.id
                    refreshed_source_local_run_id = None
                else:
                    if local_run_id is None:
                        raise AlertError(
                            "query baseline compare requires a local run",
                            code="alert_scope_invalid",
                        )
                    local_run = session.get(LocalRun, local_run_id)
                    if local_run is None:
                        raise AlertError(
                            f"local run not found: {local_run_id}", code="run_not_found"
                        )
                    if query_text and normalize_claim_part(query_text) != normalize_claim_part(
                        local_run.query
                    ):
                        raise AlertError(
                            "query text does not match the supplied local run query",
                            code="alert_scope_invalid",
                        )
                    snapshot = _build_local_query_snapshot(
                        session,
                        local_run,
                        query_text or local_run.query.strip(),
                        collection_id=collection_assoc,
                    )
                    refreshed_source_run_id = None
                    refreshed_source_local_run_id = local_run.id
            new_snapshot_hash = compute_snapshot_hash(snapshot)
            existing_comparison = session.scalar(
                select(AlertComparison).where(
                    AlertComparison.baseline_id == baseline.id,
                    AlertComparison.new_snapshot_hash == new_snapshot_hash,
                )
            )
            if existing_comparison is not None:
                alerts = self._alerts_for_comparison(session, existing_comparison.id)
                refreshed_id = (
                    self._ensure_refreshed_baseline(
                        session,
                        baseline,
                        snapshot,
                        new_snapshot_hash,
                        source_run_id=refreshed_source_run_id,
                        source_local_run_id=refreshed_source_local_run_id,
                    )
                    if refresh
                    else None
                )
                return AlertComparisonResult(
                    baseline_id=baseline.id,
                    comparison_id=existing_comparison.id,
                    collection_id=existing_comparison.collection_id,
                    baseline_snapshot_hash=baseline.snapshot_hash,
                    new_snapshot_hash=existing_comparison.new_snapshot_hash,
                    alerts=alerts,
                    counts=dict(existing_comparison.counts or {}),
                    warnings=list(existing_comparison.warnings or []),
                    config_provenance=dict(existing_comparison.config_provenance or {}),
                    created=False,
                    refreshed_baseline_id=refreshed_id,
                )
            delta = classify_alert_deltas(baseline.snapshot, snapshot)
            now = self._now()
            comparison = AlertComparison(
                id=str(uuid4()),
                baseline_id=baseline.id,
                collection_id=baseline.collection_id,
                new_snapshot_hash=new_snapshot_hash,
                new_snapshot=snapshot,
                counts=delta.counts,
                warnings=delta.warnings,
                config_provenance=delta.config_provenance,
                created_at=now,
            )
            session.add(comparison)
            session.flush()
            created_views: list[AlertRecordView] = []
            for candidate in delta.alerts:
                existing_alert = session.scalar(
                    select(AlertRecord).where(AlertRecord.alert_key == candidate.alert_key)
                )
                if existing_alert is not None:
                    created_views.append(_record_view(existing_alert))
                    continue
                row = self._create_alert_record(
                    session,
                    candidate,
                    baseline=baseline,
                    comparison=comparison,
                    created_at=now,
                    source_run_id=refreshed_source_run_id,
                    source_local_run_id=refreshed_source_local_run_id,
                )
                session.add(row)
                session.flush()
                created_views.append(_record_view(row))
            created_views.sort(key=lambda view: alert_sort_key(view.model_dump(mode="json")))
            refreshed_id = (
                self._ensure_refreshed_baseline(
                    session,
                    baseline,
                    snapshot,
                    new_snapshot_hash,
                    source_run_id=refreshed_source_run_id,
                    source_local_run_id=refreshed_source_local_run_id,
                )
                if refresh
                else None
            )
            return AlertComparisonResult(
                baseline_id=baseline.id,
                comparison_id=comparison.id,
                collection_id=comparison.collection_id,
                baseline_snapshot_hash=baseline.snapshot_hash,
                new_snapshot_hash=new_snapshot_hash,
                alerts=created_views,
                counts=delta.counts,
                warnings=delta.warnings,
                config_provenance=delta.config_provenance,
                created=True,
                refreshed_baseline_id=refreshed_id,
            )

    def _ensure_refreshed_baseline(
        self,
        session: Session,
        baseline: AlertBaseline,
        snapshot: dict[str, Any],
        snapshot_hash: str,
        *,
        source_run_id: str | None,
        source_local_run_id: str | None,
    ) -> str:
        if snapshot_hash == baseline.snapshot_hash:
            return baseline.id
        existing = session.scalar(
            select(AlertBaseline).where(
                AlertBaseline.scope_key == baseline.scope_key,
                AlertBaseline.snapshot_hash == snapshot_hash,
            )
        )
        if existing is not None:
            return existing.id
        row = AlertBaseline(
            id=str(uuid4()),
            collection_id=baseline.collection_id,
            scope_kind=baseline.scope_kind,
            scope_key=baseline.scope_key,
            label=baseline.label,
            query=baseline.query,
            source_kind=baseline.source_kind,
            source_run_id=source_run_id,
            source_local_run_id=source_local_run_id,
            schema_version=ALERT_BASELINE_SCHEMA_VERSION,
            snapshot_hash=snapshot_hash,
            snapshot=snapshot,
            created_at=self._now(),
        )
        session.add(row)
        session.flush()
        return row.id

    def _create_alert_record(
        self,
        session: Session,
        candidate: AlertCandidate,
        *,
        baseline: AlertBaseline,
        comparison: AlertComparison,
        created_at: datetime,
        source_run_id: str | None,
        source_local_run_id: str | None,
    ) -> AlertRecord:
        del session
        provenance = dict(candidate.provenance)
        provenance["baseline_id"] = baseline.id
        provenance["comparison_id"] = comparison.id
        if baseline.source_kind:
            provenance["baseline_source_kind"] = baseline.source_kind
        if baseline.source_run_id:
            provenance["baseline_source_run_id"] = baseline.source_run_id
        if baseline.source_local_run_id:
            provenance["baseline_source_local_run_id"] = baseline.source_local_run_id
        return AlertRecord(
            id=str(uuid4()),
            alert_key=candidate.alert_key,
            collection_id=baseline.collection_id,
            baseline_id=baseline.id,
            comparison_id=comparison.id,
            alert_kind=candidate.alert_kind,
            status=AlertStatus.OPEN.value,
            title=candidate.title,
            summary=candidate.summary,
            claim_key=candidate.claim_key,
            pattern_id=candidate.pattern_id,
            subject=candidate.subject,
            predicate=candidate.predicate,
            object=candidate.object,
            polarity=candidate.polarity,
            document_id=candidate.document_id,
            paper_id=candidate.paper_id,
            run_id=candidate.run_id or source_run_id,
            local_run_id=candidate.local_run_id or source_local_run_id,
            evidence=candidate.evidence,
            provenance=provenance,
            created_at=created_at,
            updated_at=created_at,
        )

    def _alerts_for_comparison(self, session: Session, comparison_id: str) -> list[AlertRecordView]:
        rows = list(
            session.scalars(select(AlertRecord).where(AlertRecord.comparison_id == comparison_id))
        )
        views = [_record_view(row) for row in rows]
        views.sort(key=lambda view: alert_sort_key(view.model_dump(mode="json")))
        return views

    def list_alerts(
        self,
        collection_id: str | None = None,
        *,
        status: str | None = None,
        kind: str | None = None,
        baseline_id: str | None = None,
        comparison_id: str | None = None,
        query: str | None = None,
        limit: int = 100,
    ) -> list[AlertRecordView]:
        if status is not None and status not in {
            AlertStatus.OPEN.value,
            AlertStatus.ACKNOWLEDGED.value,
            AlertStatus.DISMISSED.value,
        }:
            raise AlertError(f"invalid alert status: {status}", code="invalid_argument")
        if kind is not None and kind not in ALERT_KIND_SET:
            raise AlertError(f"invalid alert kind: {kind}", code="invalid_argument")
        with session_scope(self._engine) as session:
            stmt = select(AlertRecord)
            if collection_id is not None:
                self._require_collection(session, collection_id)
                stmt = stmt.where(AlertRecord.collection_id == collection_id)
            if status is not None:
                stmt = stmt.where(AlertRecord.status == status)
            if kind is not None:
                stmt = stmt.where(AlertRecord.alert_kind == kind)
            if baseline_id is not None:
                stmt = stmt.where(AlertRecord.baseline_id == baseline_id)
            if comparison_id is not None:
                stmt = stmt.where(AlertRecord.comparison_id == comparison_id)
            rows = list(session.scalars(stmt))
            views = [_record_view(row) for row in rows]
            if query is not None and query.strip():
                needle = query.strip().casefold()
                views = [
                    view
                    for view in views
                    if needle
                    in " ".join(
                        part
                        for part in (
                            view.title,
                            view.summary,
                            view.claim_key or "",
                            view.pattern_id or "",
                            view.subject or "",
                            view.predicate or "",
                            view.object or "",
                        )
                        if part
                    ).casefold()
                ]
            views.sort(key=lambda view: alert_sort_key(view.model_dump(mode="json")))
            return views[: max(1, min(int(limit), 500))]

    def get_alert(self, alert_id: str) -> AlertRecordView:
        with session_scope(self._engine) as session:
            return _record_view(self._require_alert(session, alert_id))

    def acknowledge_alert(
        self,
        alert_id: str,
        *,
        reviewer: str = "local",
        note: str | None = None,
    ) -> AlertRecordView:
        with session_scope(self._engine) as session:
            row = self._require_alert(session, alert_id)
            self._require_mutable_alert(session, row)
            if row.status == AlertStatus.DISMISSED.value:
                raise AlertError(
                    "dismissed alerts cannot be acknowledged",
                    code="invalid_status_transition",
                )
            now = self._now()
            row.status = AlertStatus.ACKNOWLEDGED.value
            row.reviewer = (reviewer.strip() or "local")[:64]
            row.review_note = note.strip() if isinstance(note, str) and note.strip() else None
            row.reviewed_at = now
            row.updated_at = now
            session.flush()
            return _record_view(row)

    def dismiss_alert(
        self,
        alert_id: str,
        reason: str,
        *,
        reviewer: str = "local",
    ) -> AlertRecordView:
        cleaned_reason = " ".join(str(reason).split()).strip()
        if not cleaned_reason:
            raise AlertError("dismissal reason is required", code="invalid_argument")
        with session_scope(self._engine) as session:
            row = self._require_alert(session, alert_id)
            self._require_mutable_alert(session, row)
            if row.status == AlertStatus.DISMISSED.value:
                raise AlertError("alert is already dismissed", code="invalid_status_transition")
            now = self._now()
            row.status = AlertStatus.DISMISSED.value
            row.reviewer = (reviewer.strip() or "local")[:64]
            row.review_note = cleaned_reason
            row.reviewed_at = now
            row.updated_at = now
            session.flush()
            return _record_view(row)


def create_alert_service(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
) -> AlertService:
    """Create an alert service backed by the configured database."""
    if engine is not None:
        return AlertService(engine=engine)
    resolved = settings or get_settings()
    ensure_runtime_dirs(resolved)
    run_migrations(resolved.db.url)
    return AlertService(engine=create_db_engine(resolved.db.url))


__all__ = [
    "AlertBaselineDetail",
    "AlertBaselineSummary",
    "AlertComparisonResult",
    "AlertError",
    "AlertRecordView",
    "AlertService",
    "create_alert_service",
]
