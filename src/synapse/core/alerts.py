"""Deterministic baseline snapshots, delta classification, and alert records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from synapse.core.audit import canonical_json, sha256_json
from synapse.core.evidence import normalize_claim_part, quote_hash

ALERT_BASELINE_SCHEMA_VERSION: Literal["alert-baseline-v1"] = "alert-baseline-v1"
ALERT_COMPARISON_SCHEMA_VERSION: Literal["alert-comparison-v1"] = "alert-comparison-v1"
ALERT_RECORD_SCHEMA_VERSION: Literal["alert-record-v1"] = "alert-record-v1"

AlertKindValue = Literal[
    "new_supporting_evidence",
    "new_opposing_evidence",
    "new_contradiction",
    "gap_filled",
    "new_transfer_candidate",
    "source_document_changed",
    "source_document_retracted",
]
ALERT_KINDS: tuple[AlertKindValue, ...] = (
    "new_supporting_evidence",
    "new_opposing_evidence",
    "new_contradiction",
    "gap_filled",
    "new_transfer_candidate",
    "source_document_changed",
    "source_document_retracted",
)
ALERT_KIND_SET = frozenset(ALERT_KINDS)
SOURCE_DOCUMENT_ALERT_KINDS = frozenset({"source_document_changed", "source_document_retracted"})
CONFIG_COMPATIBILITY_KEYS: tuple[str, ...] = (
    "domain_profiles",
    "domain_profile_versions",
    "pattern_versions",
    "validation_templates",
    "scoring_profile_hashes",
    "claim_schemas",
    "pipeline_versions",
    "config_fingerprints",
)


class AlertError(Exception):
    """Structured alert error with a stable code."""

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


class AlertCandidate(_StrictModel):
    """One deterministic alert produced by comparing two canonical snapshots."""

    alert_key: str
    alert_kind: AlertKindValue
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


class AlertDeltaResult(_StrictModel):
    """Deterministic result of classifying alert-relevant snapshot deltas."""

    baseline_snapshot_hash: str
    new_snapshot_hash: str
    alerts: list[AlertCandidate] = Field(default_factory=list)
    counts: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    config_provenance: dict[str, Any] = Field(default_factory=dict)


def compute_snapshot_hash(snapshot: Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 hash of one baseline snapshot payload."""
    return sha256_json(dict(snapshot))


def _config_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple, set, frozenset)):
        return sorted(str(item) for item in value if item is not None and str(item))
    return [canonical_json(value)]


def config_incompatibilities(baseline: Mapping[str, Any], new: Mapping[str, Any]) -> list[str]:
    """Return semantic config/provenance fields that differ between snapshots."""
    baseline_config = baseline.get("config_provenance")
    new_config = new.get("config_provenance")
    baseline_map = baseline_config if isinstance(baseline_config, Mapping) else {}
    new_map = new_config if isinstance(new_config, Mapping) else {}
    mismatched: list[str] = []
    for key in CONFIG_COMPATIBILITY_KEYS:
        if _config_values(baseline_map.get(key)) != _config_values(new_map.get(key)):
            mismatched.append(key)
    return mismatched


def validate_snapshot(snapshot: Mapping[str, Any], *, label: str = "snapshot") -> None:
    if not isinstance(snapshot, Mapping):
        raise AlertError(f"{label} must be a mapping", code="alert_compare_failed")
    if snapshot.get("schema_version") != ALERT_BASELINE_SCHEMA_VERSION:
        raise AlertError(
            f"{label} has unsupported schema version: {snapshot.get('schema_version')!r}",
            code="alert_compare_failed",
        )


def _normalize_config_provenance(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, Any] = {}
    for key in sorted(value, key=str):
        item = value[key]
        if key in CONFIG_COMPATIBILITY_KEYS:
            result[str(key)] = _config_values(item)
        elif isinstance(item, Mapping):
            result[str(key)] = _normalize_config_provenance(item)
        elif isinstance(item, list):
            result[str(key)] = sorted(
                (sub for sub in item),
                key=lambda sub: canonical_json(sub),
            )
        else:
            result[str(key)] = item
    return result


def _structured_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _structured_value(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_structured_value(item) for item in value]
        return sorted(items, key=lambda item: canonical_json(item))
    return value


def _index_section(snapshot: Mapping[str, Any], name: str) -> dict[str, dict[str, Any]]:
    raw = snapshot.get(name)
    indexed: dict[str, dict[str, Any]] = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            if isinstance(value, Mapping):
                indexed[str(key)] = dict(value)
        return indexed
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for position, value in enumerate(raw):
            if not isinstance(value, Mapping):
                continue
            payload = dict(value)
            identity = (
                payload.get("evidence_id")
                or payload.get("pattern_id")
                or payload.get("claim_key")
                or payload.get("alert_key")
                or f"{name}:{position}"
            )
            indexed[str(identity)] = payload
    return indexed


def _document_index(snapshot: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    raw = snapshot.get("documents")
    indexed: dict[str, dict[str, Any]] = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            if isinstance(value, Mapping):
                indexed[str(value.get("document_id", key))] = dict(value)
        return indexed
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for value in raw:
            if not isinstance(value, Mapping):
                continue
            payload = dict(value)
            if payload.get("document_id") is not None:
                indexed[str(payload["document_id"])] = payload
    return indexed


def _entry_quote_hash(entry: Mapping[str, Any]) -> str | None:
    quote = entry.get("quote")
    if not isinstance(quote, str) or not quote:
        return None
    stored = entry.get("quote_hash") or entry.get("quote_sha256")
    computed = quote_hash(quote)
    if isinstance(stored, str) and stored and stored != computed:
        raise AlertError(
            f"evidence quote hash mismatch for document {entry.get('document_id')!r}",
            code="alert_compare_failed",
        )
    return computed


def _validate_quote_evidence(entry: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(entry)
    digest = _entry_quote_hash(payload)
    if digest is None:
        raise AlertError(
            "alert evidence is missing a grounded quote",
            code="alert_compare_failed",
        )
    payload["quote_hash"] = digest
    payload.pop("quote_sha256", None)
    return payload


def _evidence_sort_key(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    document_id = entry.get("document_id")
    chunk_index = entry.get("chunk_index")
    return (
        document_id if isinstance(document_id, int) else 10**9,
        chunk_index if isinstance(chunk_index, int) else 10**9,
        str(entry.get("claim_key") or ""),
        str(entry.get("stance") or entry.get("role") or ""),
        str(entry.get("quote_hash") or entry.get("content_hash") or ""),
        str(entry.get("quote") or ""),
        canonical_json(entry),
    )


def _normalize_evidence(
    kind: AlertKindValue,
    evidence: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if kind in SOURCE_DOCUMENT_ALERT_KINDS:
        payloads = [_structured_value(dict(item)) for item in evidence if isinstance(item, Mapping)]
    else:
        payloads = [
            _validate_quote_evidence(item) for item in evidence if isinstance(item, Mapping)
        ]
    return sorted(payloads, key=_evidence_sort_key)


def _candidate(
    *,
    kind: AlertKindValue,
    baseline_snapshot_hash: str,
    new_snapshot_hash: str,
    scope: Mapping[str, Any],
    config_provenance: Mapping[str, Any],
    title: str,
    summary: str,
    evidence: Sequence[Mapping[str, Any]] = (),
    provenance: Mapping[str, Any] | None = None,
    claim_key: str | None = None,
    pattern_id: str | None = None,
    subject: str | None = None,
    predicate: str | None = None,
    object_: str | None = None,
    polarity: str | None = None,
    document_id: int | None = None,
    paper_id: int | None = None,
) -> AlertCandidate:
    normalized_evidence = _normalize_evidence(kind, evidence)
    base_provenance: dict[str, Any] = {
        "baseline_snapshot_hash": baseline_snapshot_hash,
        "new_snapshot_hash": new_snapshot_hash,
        "scope_key": scope.get("scope_key"),
        "scope_kind": scope.get("scope_kind"),
        "config_provenance": _normalize_config_provenance(config_provenance),
    }
    if provenance:
        for key, value in provenance.items():
            base_provenance[key] = _structured_value(value)
    target_payload = {
        "claim_key": claim_key,
        "pattern_id": pattern_id,
        "subject": subject,
        "predicate": predicate,
        "object": object_,
        "polarity": polarity,
        "document_id": document_id,
        "paper_id": paper_id,
    }
    evidence_identity = []
    for item in normalized_evidence:
        evidence_identity.append(
            {
                "document_id": item.get("document_id"),
                "paper_id": item.get("paper_id"),
                "chunk_index": item.get("chunk_index"),
                "quote_hash": item.get("quote_hash"),
                "claim_key": item.get("claim_key"),
                "stance": item.get("stance") or item.get("role"),
                "content_hash": item.get("content_hash"),
                "document_content_sha256": item.get("document_content_sha256"),
                "change_type": item.get("change_type"),
            }
        )
    source_hashes = sorted(
        {
            str(
                item.get("source_content_hash")
                or item.get("content_hash")
                or item.get("document_content_sha256")
                or ""
            )
            for item in normalized_evidence
            if item.get("source_content_hash")
            or item.get("content_hash")
            or item.get("document_content_sha256")
        }
    )
    alert_key = sha256_json(
        {
            "alert_kind": kind,
            "baseline_snapshot_hash": baseline_snapshot_hash,
            "target": target_payload,
            "evidence": evidence_identity,
            "source_hashes": source_hashes,
        }
    )
    return AlertCandidate(
        alert_key=alert_key,
        alert_kind=kind,
        title=title,
        summary=summary,
        claim_key=claim_key,
        pattern_id=pattern_id,
        subject=subject,
        predicate=predicate,
        object=object_,
        polarity=polarity,
        document_id=document_id,
        paper_id=paper_id,
        evidence=normalized_evidence,
        provenance=base_provenance,
    )


def _claim_evidence(
    claim: Mapping[str, Any],
    evidence_index: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    keys = claim.get("evidence_keys") or claim.get("evidence_ids")
    if isinstance(keys, Sequence) and not isinstance(keys, (str, bytes)):
        for key in keys:
            entry = evidence_index.get(str(key))
            if entry is not None:
                items.append(dict(entry))
    embedded = claim.get("evidence")
    if isinstance(embedded, Sequence) and not isinstance(embedded, (str, bytes)):
        for entry in embedded:
            if isinstance(entry, Mapping):
                items.append(dict(entry))
    if not items:
        for key in ("quote", "quote_hash"):
            if key in claim:
                items.append(dict(claim))
                break
    return sorted(items, key=_evidence_sort_key)


def _claim_pair(claim: Mapping[str, Any]) -> tuple[str, str]:
    subject = claim.get("subject_normalized") or normalize_claim_part(
        str(claim.get("subject") or "")
    )
    object_ = claim.get("object_normalized") or normalize_claim_part(str(claim.get("object") or ""))
    return subject, object_


def _claim_target_fields(claim: Mapping[str, Any]) -> dict[str, Any]:
    document_ids = claim.get("document_ids")
    document_id: int | None = None
    if isinstance(document_ids, Sequence) and not isinstance(document_ids, (str, bytes)):
        ints = sorted(int(item) for item in document_ids if isinstance(item, int))
        if ints:
            document_id = ints[0]
    if document_id is None and isinstance(claim.get("document_id"), int):
        document_id = int(claim["document_id"])
    return {
        "subject": str(claim["subject"]) if claim.get("subject") is not None else None,
        "predicate": str(claim["predicate"]) if claim.get("predicate") is not None else None,
        "object_": str(claim["object"]) if claim.get("object") is not None else None,
        "polarity": str(claim["polarity"]) if claim.get("polarity") is not None else None,
        "document_id": document_id,
        "paper_id": document_id,
    }


def _document_evidence_entry(
    document: Mapping[str, Any],
    *,
    role: str,
    change_type: str,
) -> dict[str, Any]:
    payload = {
        key: document.get(key)
        for key in (
            "document_id",
            "paper_id",
            "source",
            "source_id",
            "pmid",
            "doi",
            "title",
            "content_hash",
            "document_content_sha256",
            "metadata_sha256",
            "retracted",
            "retraction_reason",
        )
        if key in document
    }
    payload["role"] = role
    payload["change_type"] = change_type
    return payload


def classify_alert_deltas(
    baseline: Mapping[str, Any],
    new: Mapping[str, Any],
) -> AlertDeltaResult:
    """Classify deterministic scientific/source alerts between two snapshots."""
    validate_snapshot(baseline, label="baseline snapshot")
    validate_snapshot(new, label="new snapshot")
    mismatched = config_incompatibilities(baseline, new)
    if mismatched:
        raise AlertError(
            "baseline and new snapshot config/provenance are incompatible: "
            + ", ".join(mismatched),
            code="alert_config_incompatible",
            details={"fields": mismatched},
        )
    baseline_hash = compute_snapshot_hash(baseline)
    new_hash = compute_snapshot_hash(new)
    scope = baseline.get("scope")
    scope_map = scope if isinstance(scope, Mapping) else {}
    config_provenance = new.get("config_provenance")
    config_map = config_provenance if isinstance(config_provenance, Mapping) else {}

    baseline_docs = _document_index(baseline)
    new_docs = _document_index(new)
    baseline_claims = _index_section(baseline, "claims")
    new_claims = _index_section(new, "claims")
    baseline_evidence = _index_section(baseline, "evidence")
    new_evidence = _index_section(new, "evidence")
    baseline_patterns = _index_section(baseline, "patterns")
    new_patterns = _index_section(new, "patterns")
    baseline_ledger = _index_section(baseline, "ledger_claims")
    new_ledger = _index_section(new, "ledger_claims")

    # Validate exact quote provenance for every stored evidence/pattern entry.
    for collection in (baseline_evidence, new_evidence):
        for entry in collection.values():
            _validate_quote_evidence(entry)
    for pattern_collection in (baseline_patterns, new_patterns):
        for pattern in pattern_collection.values():
            raw_evidence = pattern.get("evidence")
            if isinstance(raw_evidence, Sequence) and not isinstance(raw_evidence, (str, bytes)):
                for entry in raw_evidence:
                    if isinstance(entry, Mapping):
                        _validate_quote_evidence(entry)

    alerts: list[AlertCandidate] = []
    seen_keys: set[str] = set()

    def add(candidate: AlertCandidate) -> None:
        if candidate.alert_key in seen_keys:
            return
        seen_keys.add(candidate.alert_key)
        alerts.append(candidate)

    # New grounded supporting/opposing evidence.
    baseline_supported_claims = {
        str(entry.get("claim_key"))
        for entry in baseline_evidence.values()
        if entry.get("stance") == "supporting" and entry.get("claim_key")
    }
    new_supported_claims = {
        str(entry.get("claim_key"))
        for entry in new_evidence.values()
        if entry.get("stance") == "supporting" and entry.get("claim_key")
    }
    for key in sorted(set(new_evidence) - set(baseline_evidence)):
        entry = new_evidence[key]
        stance = entry.get("stance")
        if stance not in {"supporting", "opposing"}:
            continue
        validated = _validate_quote_evidence(entry)
        claim_key = str(validated["claim_key"]) if validated.get("claim_key") else None
        document_id = validated.get("document_id")
        paper_id = validated.get("paper_id", document_id)
        subject = validated.get("subject")
        predicate = validated.get("predicate")
        object_ = validated.get("object")
        if stance == "supporting":
            kind: AlertKindValue = "new_supporting_evidence"
            title = f"New supporting evidence: {subject or claim_key or 'claim'}"
            summary = (
                f"New supporting evidence from document {document_id} "
                f"({validated.get('chunk_index')}) supports "
                f"{subject or ''} {predicate or ''} {object_ or ''}".strip()
                + "."
            )
        else:
            kind = "new_opposing_evidence"
            title = f"New opposing evidence: {subject or claim_key or 'claim'}"
            summary = (
                f"New opposing evidence from document {document_id} "
                f"({validated.get('chunk_index')}) challenges "
                f"{subject or ''} {predicate or ''} {object_ or ''}".strip()
                + "."
            )
        add(
            _candidate(
                kind=kind,
                baseline_snapshot_hash=baseline_hash,
                new_snapshot_hash=new_hash,
                scope=scope_map,
                config_provenance=config_map,
                title=title,
                summary=summary,
                evidence=[validated],
                provenance={"change_type": "new_evidence", "evidence_key": key},
                claim_key=claim_key,
                subject=str(subject) if subject is not None else None,
                predicate=str(predicate) if predicate is not None else None,
                object_=str(object_) if object_ is not None else None,
                polarity=str(validated["polarity"]) if validated.get("polarity") else None,
                document_id=document_id if isinstance(document_id, int) else paper_id,
                paper_id=paper_id if isinstance(paper_id, int) else None,
            )
        )
        if (
            stance == "opposing"
            and claim_key
            and (claim_key in baseline_supported_claims or claim_key in new_supported_claims)
        ):
            add(
                _candidate(
                    kind="new_contradiction",
                    baseline_snapshot_hash=baseline_hash,
                    new_snapshot_hash=new_hash,
                    scope=scope_map,
                    config_provenance=config_map,
                    title=f"Contradiction: {subject or ''} / {object_ or ''}".strip(),
                    summary=(
                        f"New opposing evidence for claim {claim_key} conflicts with "
                        "existing supporting evidence."
                    ),
                    evidence=[validated],
                    provenance={
                        "change_type": "opposing_evidence_conflict",
                        "reason": "opposing_evidence_against_supported_claim",
                    },
                    claim_key=claim_key,
                    subject=str(subject) if subject is not None else None,
                    predicate=str(predicate) if predicate is not None else None,
                    object_=str(object_) if object_ is not None else None,
                    polarity=str(validated["polarity"]) if validated.get("polarity") else None,
                    document_id=document_id if isinstance(document_id, int) else paper_id,
                    paper_id=paper_id if isinstance(paper_id, int) else None,
                )
            )

    # New claims with opposite polarity on the same concept pair create contradictions.
    baseline_claim_rows = {key: claim for key, claim in baseline_claims.items()}
    for key in sorted(set(new_claims) - set(baseline_claims)):
        new_claim = new_claims[key]
        polarity = str(new_claim.get("polarity") or "positive")
        if polarity not in {"positive", "negative"}:
            continue
        pair = _claim_pair(new_claim)
        if not pair[0] or not pair[1]:
            continue
        conflicts = sorted(
            (base_key, base_claim)
            for base_key, base_claim in baseline_claim_rows.items()
            if _claim_pair(base_claim) == pair
            and str(base_claim.get("polarity") or "positive") in {"positive", "negative"}
            and str(base_claim.get("polarity") or "positive") != polarity
        )
        if not conflicts:
            continue
        new_evidence_items = _claim_evidence(new_claim, new_evidence)
        base_evidence_items = _claim_evidence(conflicts[0][1], baseline_evidence)
        target = _claim_target_fields(new_claim)
        subject = str(new_claim.get("subject") or pair[0])
        object_ = str(new_claim.get("object") or pair[1])
        add(
            _candidate(
                kind="new_contradiction",
                baseline_snapshot_hash=baseline_hash,
                new_snapshot_hash=new_hash,
                scope=scope_map,
                config_provenance=config_map,
                title=f"Contradiction: {subject} / {object_}",
                summary=(
                    f"New claim {key} ({polarity}) contradicts baseline claim "
                    f"{conflicts[0][0]} for {subject} and {object_}."
                ),
                evidence=[*new_evidence_items, *base_evidence_items],
                provenance={
                    "change_type": "opposite_polarity_claim",
                    "contradicts_claim_key": conflicts[0][0],
                    "contradicting_claim_keys": [base_key for base_key, _ in conflicts],
                    "baseline_evidence_quote_hashes": sorted(
                        str(item.get("quote_hash") or item.get("quote_sha256") or "")
                        for item in base_evidence_items
                    ),
                },
                claim_key=key,
                subject=target["subject"],
                predicate=target["predicate"],
                object_=target["object_"],
                polarity=polarity,
                document_id=target["document_id"],
                paper_id=target["paper_id"],
            )
        )

    # New or removed deterministic discovery patterns.
    for key in sorted(set(new_patterns) - set(baseline_patterns)):
        pattern = new_patterns[key]
        kind_value = str(pattern.get("kind") or "")
        if kind_value not in {"contradiction", "cross_domain_transfer"}:
            continue
        raw_evidence = pattern.get("evidence")
        evidence_items = (
            [dict(entry) for entry in raw_evidence if isinstance(entry, Mapping)]
            if isinstance(raw_evidence, Sequence) and not isinstance(raw_evidence, (str, bytes))
            else []
        )
        if not evidence_items:
            raise AlertError(
                f"pattern {key} is missing grounded evidence",
                code="alert_compare_failed",
            )
        pattern_id = str(pattern.get("pattern_id") or key)
        claim_keys = pattern.get("claim_keys")
        claim_key = (
            sorted(str(item) for item in claim_keys)[0]
            if isinstance(claim_keys, Sequence)
            and not isinstance(claim_keys, (str, bytes))
            and claim_keys
            else None
        )
        kind = "new_contradiction" if kind_value == "contradiction" else "new_transfer_candidate"
        title = str(pattern.get("title") or f"{kind_value}: {pattern_id}")
        summary = str(
            pattern.get("summary") or f"New {kind_value} pattern {pattern_id} was detected."
        )
        add(
            _candidate(
                kind=kind,
                baseline_snapshot_hash=baseline_hash,
                new_snapshot_hash=new_hash,
                scope=scope_map,
                config_provenance=config_map,
                title=title,
                summary=summary,
                evidence=evidence_items,
                provenance={
                    "change_type": "new_pattern",
                    "pattern_kind": kind_value,
                    "claim_keys": sorted(str(item) for item in claim_keys)
                    if isinstance(claim_keys, Sequence) and not isinstance(claim_keys, (str, bytes))
                    else [],
                    "document_ids": sorted(
                        int(item)
                        for item in (pattern.get("document_ids") or [])
                        if isinstance(item, int)
                    ),
                },
                claim_key=claim_key,
                pattern_id=pattern_id,
                subject=str(pattern["subject"]) if pattern.get("subject") is not None else None,
                predicate=str(pattern["relation"]) if pattern.get("relation") is not None else None,
                object_=str(pattern["object"]) if pattern.get("object") is not None else None,
                document_id=(
                    int(pattern["document_ids"][0])
                    if isinstance(pattern.get("document_ids"), Sequence)
                    and not isinstance(pattern.get("document_ids"), (str, bytes))
                    and pattern["document_ids"]
                    and isinstance(pattern["document_ids"][0], int)
                    else None
                ),
            )
        )

    baseline_claims_set = set(baseline_claims)
    for key in sorted(set(baseline_patterns) - set(new_patterns)):
        pattern = baseline_patterns[key]
        if str(pattern.get("kind") or "") != "gap":
            continue
        raw_evidence = pattern.get("evidence")
        evidence_items = (
            [dict(entry) for entry in raw_evidence if isinstance(entry, Mapping)]
            if isinstance(raw_evidence, Sequence) and not isinstance(raw_evidence, (str, bytes))
            else []
        )
        if not evidence_items:
            raise AlertError(
                f"gap pattern {key} is missing grounded evidence",
                code="alert_compare_failed",
            )
        gap_pair = {
            normalize_claim_part(str(pattern.get("subject") or "")),
            normalize_claim_part(str(pattern.get("object") or "")),
        }
        filled_by: list[str] = []
        for claim_key in sorted(set(new_claims) - baseline_claims_set):
            claim = new_claims[claim_key]
            if set(_claim_pair(claim)) == gap_pair:
                filled_by.append(claim_key)
        resolution = "filled" if filled_by else "resolved"
        reason = (
            "new_claim_connects_gap_concepts"
            if filled_by
            else "corpus_changed_or_gap_no_longer_detected"
        )
        pattern_id = str(pattern.get("pattern_id") or key)
        subject = str(pattern["subject"]) if pattern.get("subject") is not None else None
        object_ = str(pattern["object"]) if pattern.get("object") is not None else None
        add(
            _candidate(
                kind="gap_filled",
                baseline_snapshot_hash=baseline_hash,
                new_snapshot_hash=new_hash,
                scope=scope_map,
                config_provenance=config_map,
                title=str(pattern.get("title") or f"Gap filled: {pattern_id}"),
                summary=(
                    f"Baseline gap {pattern_id} ({subject or ''} / {object_ or ''}) is "
                    f"{resolution} in the new snapshot ({reason})."
                ),
                evidence=evidence_items,
                provenance={
                    "change_type": resolution,
                    "resolution": resolution,
                    "reason": reason,
                    "filled_by_claim_keys": filled_by,
                },
                pattern_id=pattern_id,
                subject=subject,
                object_=object_,
                document_id=(
                    int(pattern["document_ids"][0])
                    if isinstance(pattern.get("document_ids"), Sequence)
                    and not isinstance(pattern.get("document_ids"), (str, bytes))
                    and pattern["document_ids"]
                    and isinstance(pattern["document_ids"][0], int)
                    else None
                ),
            )
        )

    # Source document changes, removals, and retractions.
    for doc_key in sorted(set(baseline_docs) | set(new_docs)):
        before = baseline_docs.get(doc_key)
        after = new_docs.get(doc_key)
        if before is None:
            continue
        document_id_value = after.get("document_id") if after else before.get("document_id")
        document_id = (
            int(document_id_value)
            if isinstance(document_id_value, int)
            else int(doc_key)
            if doc_key.isdigit()
            else None
        )
        paper_value = after.get("paper_id", document_id) if after is not None else document_id
        paper_id = int(paper_value) if isinstance(paper_value, int) else document_id
        subject = str(before.get("title") or f"document {doc_key}")
        base_evidence_entry = _document_evidence_entry(
            before, role="before", change_type="baseline"
        )
        if after is None:
            evidence_items = [{**base_evidence_entry, "change_type": "removed"}]
            add(
                _candidate(
                    kind="source_document_changed",
                    baseline_snapshot_hash=baseline_hash,
                    new_snapshot_hash=new_hash,
                    scope=scope_map,
                    config_provenance=config_map,
                    title=f"Source document removed: {subject}",
                    summary=(
                        f"Source document {doc_key} ({subject}) is missing from the new snapshot."
                    ),
                    evidence=evidence_items,
                    provenance={
                        "change_type": "removed",
                        "changed_fields": ["document"],
                    },
                    subject=subject,
                    document_id=document_id,
                    paper_id=paper_id,
                )
            )
            continue
        after_evidence_entry = _document_evidence_entry(after, role="after", change_type="changed")
        before_retracted = bool(before.get("retracted"))
        after_retracted = bool(after.get("retracted"))
        if not before_retracted and after_retracted:
            evidence_items = [
                {**base_evidence_entry, "change_type": "retracted"},
                {**after_evidence_entry, "change_type": "retracted"},
            ]
            reason = str(
                after.get("retraction_reason")
                or before.get("retraction_reason")
                or "retraction_marker_added"
            )
            add(
                _candidate(
                    kind="source_document_retracted",
                    baseline_snapshot_hash=baseline_hash,
                    new_snapshot_hash=new_hash,
                    scope=scope_map,
                    config_provenance=config_map,
                    title=f"Source document retracted: {subject}",
                    summary=f"Source document {doc_key} ({subject}) was retracted ({reason}).",
                    evidence=evidence_items,
                    provenance={
                        "change_type": "retracted",
                        "reason": reason,
                        "changed_fields": ["retracted"],
                    },
                    subject=subject,
                    document_id=document_id,
                    paper_id=paper_id,
                )
            )
            continue
        changed_fields = [
            field
            for field in (
                "content_hash",
                "document_content_sha256",
                "title",
                "doi",
                "metadata_sha256",
                "retracted",
            )
            if before.get(field) != after.get(field)
        ]
        if changed_fields:
            content_changed = any(
                field in {"content_hash", "document_content_sha256"} for field in changed_fields
            )
            change_type = "content_changed" if content_changed else "metadata_changed"
            if before_retracted and not after_retracted:
                change_type = "retraction_cleared"
            evidence_items = [
                {**base_evidence_entry, "change_type": change_type},
                {**after_evidence_entry, "change_type": change_type},
            ]
            add(
                _candidate(
                    kind="source_document_changed",
                    baseline_snapshot_hash=baseline_hash,
                    new_snapshot_hash=new_hash,
                    scope=scope_map,
                    config_provenance=config_map,
                    title=f"Source document changed: {subject}",
                    summary=(
                        f"Source document {doc_key} ({subject}) changed fields: "
                        + ", ".join(changed_fields)
                        + "."
                    ),
                    evidence=evidence_items,
                    provenance={
                        "change_type": change_type,
                        "changed_fields": changed_fields,
                        "baseline_content_hash": before.get("content_hash"),
                        "new_content_hash": after.get("content_hash"),
                        "baseline_document_content_sha256": before.get("document_content_sha256"),
                        "new_document_content_sha256": after.get("document_content_sha256"),
                    },
                    subject=subject,
                    document_id=document_id,
                    paper_id=paper_id,
                )
            )

    alerts.sort(
        key=lambda item: (
            item.alert_kind,
            item.claim_key or "",
            item.pattern_id or "",
            item.document_id if item.document_id is not None else -1,
            item.subject or "",
            item.predicate or "",
            item.object or "",
            item.polarity or "",
            _evidence_sort_key(item.evidence[0]) if item.evidence else (),
            item.alert_key,
        )
    )
    by_kind = {kind: 0 for kind in ALERT_KINDS}
    for alert in alerts:
        by_kind[alert.alert_kind] += 1
    warnings = ["no_material_changes"] if not alerts else []
    counts = {
        "total": len(alerts),
        "by_kind": by_kind,
        "checked": {
            "documents": len(new_docs),
            "claims": len(new_claims),
            "evidence": len(new_evidence),
            "patterns": len(new_patterns),
            "ledger_claims": len(new_ledger),
            "baseline_documents": len(baseline_docs),
            "baseline_claims": len(baseline_claims),
            "baseline_evidence": len(baseline_evidence),
            "baseline_patterns": len(baseline_patterns),
            "baseline_ledger_claims": len(baseline_ledger),
        },
    }
    return AlertDeltaResult(
        baseline_snapshot_hash=baseline_hash,
        new_snapshot_hash=new_hash,
        alerts=alerts,
        counts=counts,
        warnings=warnings,
        config_provenance=_normalize_config_provenance(config_map),
    )


def alert_sort_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    """Stable ordering for persisted alert feeds."""
    evidence = record.get("evidence")
    first_evidence = (
        evidence[0]
        if isinstance(evidence, Sequence)
        and not isinstance(evidence, (str, bytes))
        and evidence
        and isinstance(evidence[0], Mapping)
        else {}
    )
    return (
        str(record.get("alert_kind") or ""),
        str(record.get("claim_key") or ""),
        str(record.get("pattern_id") or ""),
        int(record["document_id"]) if isinstance(record.get("document_id"), int) else -1,
        str(record.get("subject") or ""),
        str(record.get("predicate") or ""),
        str(record.get("object") or ""),
        str(record.get("polarity") or ""),
        _evidence_sort_key(first_evidence),
        str(record.get("alert_key") or record.get("id") or ""),
    )


__all__ = [
    "ALERT_BASELINE_SCHEMA_VERSION",
    "ALERT_COMPARISON_SCHEMA_VERSION",
    "ALERT_KINDS",
    "ALERT_KIND_SET",
    "ALERT_RECORD_SCHEMA_VERSION",
    "AlertCandidate",
    "AlertDeltaResult",
    "AlertError",
    "AlertKindValue",
    "alert_sort_key",
    "classify_alert_deltas",
    "compute_snapshot_hash",
    "config_incompatibilities",
    "validate_snapshot",
]
