"""Deterministic evidence-backed discovery pattern detectors.

Detectors operate on grounded stored concepts and claims plus the active domain
profile's relation polarity semantics. They produce bounded, deterministic
records for contradictions, knowledge gaps, and cross-domain transfers.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from synapse.domains.base import (
    ClaimPolarity,
    DomainProfile,
    RelationPolarity,
    StoredClaim,
    StoredConcept,
)

PATTERN_VERSION = "pattern-v1"
PatternKind = Literal["contradiction", "gap", "cross_domain_transfer"]
_PATTERN_KINDS: tuple[PatternKind, ...] = (
    "contradiction",
    "gap",
    "cross_domain_transfer",
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PatternEvidence(_StrictModel):
    """One grounded quote supporting a detected discovery pattern."""

    document_id: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    quote: str = Field(min_length=1)
    role: str = "support"
    claim_key: str | None = None
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None
    claim_polarity: ClaimPolarity = "positive"
    relation_polarity: RelationPolarity = "neutral"
    effective_polarity: RelationPolarity = "neutral"
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class DiscoveryPattern(_StrictModel):
    """Evidence-backed contradiction, gap, or cross-domain transfer record."""

    pattern_id: str
    kind: PatternKind
    title: str
    summary: str
    score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    subject: str
    object: str
    relation: str | None = None
    concepts: list[str] = Field(default_factory=list)
    document_ids: list[int] = Field(default_factory=list)
    claim_keys: list[str] = Field(default_factory=list)
    evidence: list[PatternEvidence] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


def _normalize_name(value: str) -> str:
    return " ".join(value.split()).strip().casefold()


def _ordered_pair(left: str, right: str) -> tuple[str, str]:
    return (left, right) if left <= right else (right, left)


def _claim_key(claim: StoredClaim) -> str:
    return (
        claim.claim_key or f"{claim.subject_normalized}|{claim.predicate}|{claim.object_normalized}"
    )


def _pattern_id(kind: PatternKind, payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        {"kind": kind, **payload},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{kind}:{digest[:16]}"


def relation_polarity_for(profile: DomainProfile, predicate: str) -> RelationPolarity:
    """Resolve a predicate's semantic polarity from the active domain profile."""
    return profile.claims.relation_polarity(predicate)


def combine_polarities(
    relation_polarity: RelationPolarity,
    claim_polarity: ClaimPolarity,
) -> RelationPolarity:
    """Combine relation semantics with explicit claim polarity.

    Positive relations (causes, improves, increases) and negative relations
    (prevents, degrades, inhibits) are inverted by an explicit negative claim
    polarity. Neutral/mixed claim polarity is treated as unresolved.
    """
    if claim_polarity in {"neutral", "mixed"}:
        return "neutral"
    claim_sign = 1 if claim_polarity == "positive" else -1
    relation_sign = -1 if relation_polarity == "negative" else 1
    return "positive" if relation_sign * claim_sign > 0 else "negative"


def effective_claim_polarity(
    claim: StoredClaim,
    profile: DomainProfile,
) -> RelationPolarity:
    """Return the normalized semantic polarity of one claim."""
    return combine_polarities(
        relation_polarity_for(profile, claim.predicate),
        claim.polarity,
    )


def _claim_evidence(
    claim: StoredClaim,
    *,
    profile: DomainProfile,
    role: str,
) -> list[PatternEvidence]:
    relation_polarity = relation_polarity_for(profile, claim.predicate)
    effective_polarity = combine_polarities(relation_polarity, claim.polarity)
    raw_spans: list[tuple[int, int, str]] = []
    for span in claim.evidence:
        document_id = span.document_id if span.document_id is not None else claim.document_id
        raw_spans.append((int(document_id), span.chunk_index, span.quote))
    raw_spans.append((claim.document_id, claim.chunk_index, claim.evidence_quote))
    seen: set[tuple[int, int, str]] = set()
    evidence: list[PatternEvidence] = []
    for document_id, chunk_index, quote in sorted(raw_spans):
        key = (document_id, chunk_index, quote)
        if key in seen or document_id < 1 or not quote:
            continue
        seen.add(key)
        evidence.append(
            PatternEvidence(
                document_id=document_id,
                chunk_index=chunk_index,
                quote=quote,
                role=role,
                claim_key=_claim_key(claim),
                subject=claim.subject,
                predicate=claim.predicate,
                object=claim.object,
                claim_polarity=claim.polarity,
                relation_polarity=relation_polarity,
                effective_polarity=effective_polarity,
                confidence=claim.confidence,
            )
        )
    return evidence


def _concept_evidence(
    concept: StoredConcept,
    *,
    role: str = "co_occurrence",
) -> list[PatternEvidence]:
    raw_quotes: list[tuple[int, str]] = []
    for entry in concept.evidence_quotes:
        if not isinstance(entry, Mapping):
            continue
        raw_quote = entry.get("quote")
        raw_chunk = entry.get("chunk_index", 0)
        if not isinstance(raw_quote, str) or not raw_quote:
            continue
        try:
            chunk_index = max(0, int(raw_chunk))
        except (TypeError, ValueError):
            chunk_index = 0
        raw_quotes.append((chunk_index, raw_quote))
    if not raw_quotes:
        raw_quotes.append((0, concept.name))
    seen: set[tuple[int, str]] = set()
    evidence: list[PatternEvidence] = []
    for chunk_index, quote in sorted(raw_quotes):
        key = (chunk_index, quote)
        if key in seen:
            continue
        seen.add(key)
        evidence.append(
            PatternEvidence(
                document_id=concept.document_id,
                chunk_index=chunk_index,
                quote=quote,
                role=role,
                subject=concept.name,
                confidence=concept.confidence,
            )
        )
    return evidence


def _dedupe_evidence(evidence: Sequence[PatternEvidence]) -> list[PatternEvidence]:
    seen: set[tuple[int, int, str, str, str | None]] = set()
    deduped: list[PatternEvidence] = []
    for item in sorted(
        evidence,
        key=lambda entry: (
            entry.document_id,
            entry.chunk_index,
            entry.quote,
            entry.role,
            entry.claim_key or "",
        ),
    ):
        key = (
            item.document_id,
            item.chunk_index,
            item.quote,
            item.role,
            item.claim_key,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def detect_contradictions(
    claims: Sequence[StoredClaim],
    *,
    profile: DomainProfile,
    max_patterns: int = 20,
) -> list[DiscoveryPattern]:
    """Detect opposing semantic polarities for the same concept pair."""
    groups: dict[
        tuple[str, str],
        list[tuple[StoredClaim, RelationPolarity, RelationPolarity]],
    ] = defaultdict(list)
    for claim in claims:
        subject = claim.subject_normalized or _normalize_name(claim.subject)
        obj = claim.object_normalized or _normalize_name(claim.object)
        if not subject or not obj or subject == obj:
            continue
        relation_spec = profile.claims.relation_spec(claim.predicate)
        directed = relation_spec.directed if relation_spec is not None else True
        key = (subject, obj) if directed else _ordered_pair(subject, obj)
        relation_polarity = relation_polarity_for(profile, claim.predicate)
        effective = combine_polarities(relation_polarity, claim.polarity)
        if effective == "neutral":
            continue
        groups[key].append((claim, relation_polarity, effective))

    patterns: list[DiscoveryPattern] = []
    for key, entries in sorted(groups.items()):
        positive = [entry for entry in entries if entry[2] == "positive"]
        negative = [entry for entry in entries if entry[2] == "negative"]
        if not positive or not negative:
            continue
        ordered = sorted(
            entries,
            key=lambda item: (
                -item[0].confidence,
                item[0].document_id,
                item[0].chunk_index,
                _claim_key(item[0]),
                item[0].predicate,
            ),
        )
        first_claim = ordered[0][0]
        subject_display = first_claim.subject
        object_display = first_claim.object
        evidence: list[PatternEvidence] = []
        for claim, _, effective in ordered[:12]:
            evidence.extend(_claim_evidence(claim, profile=profile, role=effective))
        evidence = _dedupe_evidence(evidence)
        if not evidence:
            continue
        document_ids = sorted({claim.document_id for claim, _, _ in ordered})
        claim_keys = sorted({_claim_key(claim) for claim, _, _ in ordered})
        positive_predicates = sorted(
            {claim.predicate for claim, _, effective in ordered if effective == "positive"}
        )
        negative_predicates = sorted(
            {claim.predicate for claim, _, effective in ordered if effective == "negative"}
        )
        average_confidence = sum(claim.confidence for claim, _, _ in ordered) / len(ordered)
        document_factor = min(1.0, len(document_ids) / 2.0)
        claim_factor = min(1.0, len(ordered) / 3.0)
        score = round(
            min(
                1.0,
                0.55 * average_confidence + 0.25 * document_factor + 0.20 * claim_factor,
            ),
            6,
        )
        confidence = round(average_confidence, 6)
        title = f"Contradiction: {subject_display} / {object_display}"
        summary = (
            f"{subject_display} and {object_display} have opposing evidence: "
            f"{', '.join(positive_predicates)} (positive) vs "
            f"{', '.join(negative_predicates)} (negative) across "
            f"{len(document_ids)} document(s)."
        )
        patterns.append(
            DiscoveryPattern(
                pattern_id=_pattern_id(
                    "contradiction",
                    {"pair": list(key), "claim_keys": claim_keys},
                ),
                kind="contradiction",
                title=title,
                summary=summary,
                score=score,
                confidence=confidence,
                subject=subject_display,
                object=object_display,
                relation=" vs ".join(
                    [", ".join(positive_predicates), ", ".join(negative_predicates)]
                ),
                concepts=[subject_display, object_display],
                document_ids=document_ids,
                claim_keys=claim_keys,
                evidence=evidence,
                metadata={
                    "positive_predicates": positive_predicates,
                    "negative_predicates": negative_predicates,
                    "positive_claim_keys": sorted(
                        {
                            _claim_key(claim)
                            for claim, _, effective in ordered
                            if effective == "positive"
                        }
                    ),
                    "negative_claim_keys": sorted(
                        {
                            _claim_key(claim)
                            for claim, _, effective in ordered
                            if effective == "negative"
                        }
                    ),
                    "relation_polarities": {
                        claim.predicate: relation_polarity
                        for claim, relation_polarity, _ in ordered
                    },
                },
            )
        )
    patterns.sort(key=lambda pattern: (-pattern.score, pattern.pattern_id))
    return patterns[: max(1, max_patterns)]


def detect_gaps(
    concepts: Sequence[StoredConcept],
    claims: Sequence[StoredClaim],
    *,
    profile: DomainProfile,
    relevant_concepts: Sequence[str] = (),
    community_by_node: Mapping[str, str] | None = None,
    max_patterns: int = 20,
) -> list[DiscoveryPattern]:
    """Detect co-occurring concept pairs that have no extracted direct claim."""
    del profile  # Gaps are relation-agnostic; the profile is accepted for symmetry.
    concept_rows_by_document: dict[int, dict[str, list[StoredConcept]]] = defaultdict(
        lambda: defaultdict(list)
    )
    display_names: dict[str, str] = {}
    concept_types: dict[str, str] = {}
    for concept in concepts:
        normalized = concept.normalized_name or _normalize_name(concept.name)
        if not normalized:
            continue
        display_names.setdefault(normalized, concept.name)
        concept_types.setdefault(normalized, concept.concept_type)
        concept_rows_by_document[concept.document_id][normalized].append(concept)

    claimed_pairs: set[tuple[str, str]] = set()
    for claim in claims:
        subject = claim.subject_normalized or _normalize_name(claim.subject)
        obj = claim.object_normalized or _normalize_name(claim.object)
        if subject and obj and subject != obj:
            claimed_pairs.add(_ordered_pair(subject, obj))

    relevant = {_normalize_name(name) for name in relevant_concepts if name.strip()}
    pair_documents: dict[
        tuple[str, str],
        list[tuple[int, list[StoredConcept], list[StoredConcept]]],
    ] = defaultdict(list)
    for document_id in sorted(concept_rows_by_document):
        rows = concept_rows_by_document[document_id]
        names = sorted(rows)
        if len(names) > 50:
            names = sorted(
                names,
                key=lambda name: (
                    -sum(concept.mention_count for concept in rows[name]),
                    name,
                ),
            )[:50]
            names = sorted(names)
        for left, right in combinations(names, 2):
            pair = _ordered_pair(left, right)
            if pair in claimed_pairs:
                continue
            pair_documents[pair].append((document_id, rows[left], rows[right]))

    patterns: list[DiscoveryPattern] = []
    for pair, document_entries in sorted(pair_documents.items()):
        left_norm, right_norm = pair
        document_ids = sorted({document_id for document_id, _, _ in document_entries})
        evidence: list[PatternEvidence] = []
        total_mentions = 0
        confidence_values: list[float] = []
        for _, left_rows, right_rows in sorted(
            document_entries,
            key=lambda item: item[0],
        ):
            left_row = sorted(
                left_rows,
                key=lambda concept: (
                    -concept.confidence,
                    -concept.mention_count,
                    concept.name,
                ),
            )[0]
            right_row = sorted(
                right_rows,
                key=lambda concept: (
                    -concept.confidence,
                    -concept.mention_count,
                    concept.name,
                ),
            )[0]
            evidence.extend(_concept_evidence(left_row))
            evidence.extend(_concept_evidence(right_row))
            total_mentions += sum(concept.mention_count for concept in left_rows)
            total_mentions += sum(concept.mention_count for concept in right_rows)
            confidence_values.extend(concept.confidence for concept in left_rows)
            confidence_values.extend(concept.confidence for concept in right_rows)
        evidence = _dedupe_evidence(evidence)
        if not evidence:
            continue
        average_confidence = (
            sum(confidence_values) / len(confidence_values) if confidence_values else 0.0
        )
        priority = (
            1.0
            if left_norm in relevant and right_norm in relevant
            else 0.5
            if left_norm in relevant or right_norm in relevant
            else 0.0
        )
        left_community = (community_by_node or {}).get(f"concept:{left_norm}")
        right_community = (community_by_node or {}).get(f"concept:{right_norm}")
        crosses_communities = bool(
            left_community and right_community and left_community != right_community
        )
        document_factor = min(1.0, len(document_ids) / 2.0)
        mention_factor = min(1.0, total_mentions / 4.0)
        score = round(
            min(
                1.0,
                0.35 * average_confidence
                + 0.20 * document_factor
                + 0.15 * mention_factor
                + 0.20 * priority
                + (0.10 if crosses_communities else 0.0),
            ),
            6,
        )
        confidence = round(average_confidence, 6)
        left_display = display_names.get(left_norm, left_norm)
        right_display = display_names.get(right_norm, right_norm)
        title = f"Gap: {left_display} ↔ {right_display}"
        summary = (
            f"{left_display} and {right_display} co-occur in {len(document_ids)} "
            "document(s) without an extracted claim connecting them."
        )
        patterns.append(
            DiscoveryPattern(
                pattern_id=_pattern_id("gap", {"pair": list(pair)}),
                kind="gap",
                title=title,
                summary=summary,
                score=score,
                confidence=confidence,
                subject=left_display,
                object=right_display,
                relation=None,
                concepts=[left_display, right_display],
                document_ids=document_ids,
                claim_keys=[],
                evidence=evidence,
                metadata={
                    "concept_types": {
                        left_norm: concept_types.get(left_norm, "OTHER"),
                        right_norm: concept_types.get(right_norm, "OTHER"),
                    },
                    "shared_document_ids": document_ids,
                    "mention_count": total_mentions,
                    "priority": priority,
                    "communities": {
                        left_norm: left_community,
                        right_norm: right_community,
                    },
                    "crosses_communities": crosses_communities,
                },
            )
        )
    patterns.sort(key=lambda pattern: (-pattern.score, pattern.pattern_id))
    return patterns[: max(1, max_patterns)]


def detect_cross_domain_transfers(
    claims: Sequence[StoredClaim],
    *,
    profile: DomainProfile,
    community_by_node: Mapping[str, str] | None = None,
    max_patterns: int = 20,
) -> list[DiscoveryPattern]:
    """Detect two-claim chains that transfer a mechanism across domains."""
    incoming: dict[str, list[StoredClaim]] = defaultdict(list)
    outgoing: dict[str, list[StoredClaim]] = defaultdict(list)
    for claim in claims:
        subject = claim.subject_normalized or _normalize_name(claim.subject)
        obj = claim.object_normalized or _normalize_name(claim.object)
        if not subject or not obj or subject == obj:
            continue
        incoming[obj].append(claim)
        outgoing[subject].append(claim)

    community_values = set((community_by_node or {}).values())
    communities_available = len(community_values) > 1
    patterns: list[DiscoveryPattern] = []
    seen_ids: set[str] = set()
    for bridge in sorted(set(incoming) & set(outgoing)):
        incoming_claims = sorted(
            incoming[bridge],
            key=lambda claim: (
                -claim.confidence,
                claim.document_id,
                claim.chunk_index,
                _claim_key(claim),
            ),
        )
        outgoing_claims = sorted(
            outgoing[bridge],
            key=lambda claim: (
                -claim.confidence,
                claim.document_id,
                claim.chunk_index,
                _claim_key(claim),
            ),
        )
        for source_claim in incoming_claims:
            source_norm = source_claim.subject_normalized or _normalize_name(source_claim.subject)
            for target_claim in outgoing_claims:
                target_norm = target_claim.object_normalized or _normalize_name(target_claim.object)
                if not source_norm or not target_norm or source_norm == target_norm:
                    continue
                if source_claim.document_id == target_claim.document_id and _claim_key(
                    source_claim
                ) == _claim_key(target_claim):
                    continue
                source_community = (community_by_node or {}).get(f"concept:{source_norm}")
                target_community = (community_by_node or {}).get(f"concept:{target_norm}")
                if communities_available:
                    if (
                        source_community
                        and target_community
                        and source_community == target_community
                    ):
                        continue
                elif source_claim.document_id == target_claim.document_id:
                    continue
                if source_claim.document_id == target_claim.document_id and not (
                    source_community and target_community and source_community != target_community
                ):
                    continue
                evidence = _dedupe_evidence(
                    [
                        *_claim_evidence(source_claim, profile=profile, role="source"),
                        *_claim_evidence(target_claim, profile=profile, role="target"),
                    ]
                )
                if not evidence:
                    continue
                claim_keys = sorted({_claim_key(source_claim), _claim_key(target_claim)})
                pattern_id = _pattern_id(
                    "cross_domain_transfer",
                    {
                        "source": source_norm,
                        "bridge": bridge,
                        "target": target_norm,
                        "claim_keys": claim_keys,
                    },
                )
                if pattern_id in seen_ids:
                    continue
                seen_ids.add(pattern_id)
                average_confidence = (source_claim.confidence + target_claim.confidence) / 2.0
                community_factor = (
                    1.0
                    if source_community
                    and target_community
                    and source_community != target_community
                    else 0.5
                )
                document_factor = (
                    1.0 if source_claim.document_id != target_claim.document_id else 0.5
                )
                score = round(
                    min(
                        1.0,
                        0.55 * average_confidence
                        + 0.25 * community_factor
                        + 0.20 * document_factor,
                    ),
                    6,
                )
                confidence = round(average_confidence, 6)
                bridge_display = source_claim.object
                source_display = source_claim.subject
                target_display = target_claim.object
                title = (
                    f"Cross-domain transfer: {source_display} → {bridge_display} → {target_display}"
                )
                summary = (
                    f"Mechanism from document {source_claim.document_id} "
                    f"({source_display} {source_claim.predicate} {bridge_display}) "
                    f"can transfer to document {target_claim.document_id} "
                    f"({bridge_display} {target_claim.predicate} {target_display}) "
                    f"through bridge concept {bridge_display}."
                )
                patterns.append(
                    DiscoveryPattern(
                        pattern_id=pattern_id,
                        kind="cross_domain_transfer",
                        title=title,
                        summary=summary,
                        score=score,
                        confidence=confidence,
                        subject=source_display,
                        object=target_display,
                        relation=(f"{source_claim.predicate}->{target_claim.predicate}"),
                        concepts=[source_display, bridge_display, target_display],
                        document_ids=sorted(
                            {
                                source_claim.document_id,
                                target_claim.document_id,
                            }
                        ),
                        claim_keys=claim_keys,
                        evidence=evidence,
                        metadata={
                            "bridge_concept": bridge_display,
                            "source_predicate": source_claim.predicate,
                            "target_predicate": target_claim.predicate,
                            "source_document_id": source_claim.document_id,
                            "target_document_id": target_claim.document_id,
                            "source_community": source_community,
                            "target_community": target_community,
                            "relation_polarities": {
                                source_claim.predicate: relation_polarity_for(
                                    profile, source_claim.predicate
                                ),
                                target_claim.predicate: relation_polarity_for(
                                    profile, target_claim.predicate
                                ),
                            },
                            "effective_polarities": {
                                "source": effective_claim_polarity(source_claim, profile),
                                "target": effective_claim_polarity(target_claim, profile),
                            },
                        },
                    )
                )
    patterns.sort(key=lambda pattern: (-pattern.score, pattern.pattern_id))
    return patterns[: max(1, max_patterns)]


def detect_patterns(
    concepts: Sequence[StoredConcept],
    claims: Sequence[StoredClaim],
    *,
    profile: DomainProfile,
    relevant_concepts: Sequence[str] = (),
    community_by_node: Mapping[str, str] | None = None,
    max_patterns: int = 30,
) -> list[DiscoveryPattern]:
    """Run all deterministic pattern detectors and return ranked records."""
    limit = max(1, max_patterns)
    patterns = [
        *detect_contradictions(claims, profile=profile, max_patterns=limit),
        *detect_gaps(
            concepts,
            claims,
            profile=profile,
            relevant_concepts=relevant_concepts,
            community_by_node=community_by_node,
            max_patterns=limit,
        ),
        *detect_cross_domain_transfers(
            claims,
            profile=profile,
            community_by_node=community_by_node,
            max_patterns=limit,
        ),
    ]
    patterns.sort(key=lambda pattern: (-pattern.score, pattern.kind, pattern.pattern_id))
    return patterns[:limit]


def pattern_counts(patterns: Sequence[DiscoveryPattern]) -> dict[str, int]:
    """Return deterministic counts for every supported pattern kind."""
    counts = Counter(pattern.kind for pattern in patterns)
    return {kind: counts.get(kind, 0) for kind in _PATTERN_KINDS}
