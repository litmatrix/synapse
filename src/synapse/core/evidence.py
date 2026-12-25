"""Deterministic evidence-span verification and claim identity helpers."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from synapse.domains.base import DocumentChunk, EvidenceSpan

EVIDENCE_SPAN_VERSION = "evidence-span-v1"
EVIDENCE_METHOD_EXACT = "exact"
EVIDENCE_METHOD_NORMALIZED = "normalized_whitespace"


@dataclass(frozen=True)
class NormalizedText:
    """Normalized text with a per-character map back to original offsets."""

    text: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]


def normalize_text_with_offsets(text: str) -> NormalizedText:
    """Normalize case/Unicode/whitespace while preserving original offsets."""
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    pending_space_start: int | None = None
    for index, raw_char in enumerate(text):
        if raw_char.isspace():
            if chars and pending_space_start is None:
                pending_space_start = index
            continue
        if pending_space_start is not None:
            chars.append(" ")
            starts.append(pending_space_start)
            ends.append(index)
            pending_space_start = None
        folded = unicodedata.normalize("NFKC", raw_char).casefold()
        for folded_char in folded:
            chars.append(folded_char)
            starts.append(index)
            ends.append(index + 1)
    return NormalizedText(
        text="".join(chars),
        starts=tuple(starts),
        ends=tuple(ends),
    )


def normalize_quote_text(text: str) -> str:
    """Return the canonical whitespace/case/Unicode-normalized text."""
    return normalize_text_with_offsets(text).text


def normalize_claim_part(text: str) -> str:
    """Normalize a claim subject, predicate, or object token sequence."""
    return normalize_quote_text(text).strip()


def quote_hash(quote: str) -> str:
    """Return a stable content hash for an evidence quote."""
    return hashlib.sha256(quote.encode("utf-8")).hexdigest()


def compute_claim_key(
    *,
    subject: str,
    predicate: str,
    object: str,
    polarity: str = "positive",
    qualifiers: Sequence[str] = (),
) -> str:
    """Return a deterministic claim key independent of evidence location."""
    payload = {
        "subject": normalize_claim_part(subject),
        "predicate": normalize_claim_part(predicate),
        "object": normalize_claim_part(object),
        "polarity": polarity,
        "qualifiers": sorted(
            {normalize_claim_part(qualifier) for qualifier in qualifiers if qualifier.strip()}
        ),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _span(
    *,
    quote_text: str,
    chunk_text: str,
    start: int,
    end: int,
    method: str,
    document_id: int | None,
    chunk_index: int,
    section_index: int | None,
    page: int | None,
    chunk_start_offset: int | None,
) -> EvidenceSpan:
    source_quote = chunk_text[start:end]
    document_start = chunk_start_offset + start if chunk_start_offset is not None else None
    document_end = chunk_start_offset + end if chunk_start_offset is not None else None
    return EvidenceSpan(
        document_id=document_id,
        chunk_index=chunk_index,
        section_index=section_index,
        page=page,
        quote=source_quote or quote_text,
        quote_hash=quote_hash(source_quote or quote_text),
        start_char=start,
        end_char=end,
        document_start_offset=document_start,
        document_end_offset=document_end,
        verification_method=method,
        verified=True,
    )


def locate_evidence_span(
    quote: str,
    chunk_text: str,
    *,
    document_id: int | None = None,
    chunk_index: int = 0,
    section_index: int | None = None,
    page: int | None = None,
    chunk_start_offset: int | None = None,
    allow_normalized: bool = True,
) -> EvidenceSpan | None:
    """Locate a quote in chunk text, preferring exact matches before normalization."""
    cleaned_quote = quote.strip()
    if not cleaned_quote or not chunk_text:
        return None

    exact_start = chunk_text.find(cleaned_quote)
    if exact_start >= 0:
        return _span(
            quote_text=cleaned_quote,
            chunk_text=chunk_text,
            start=exact_start,
            end=exact_start + len(cleaned_quote),
            method=EVIDENCE_METHOD_EXACT,
            document_id=document_id,
            chunk_index=chunk_index,
            section_index=section_index,
            page=page,
            chunk_start_offset=chunk_start_offset,
        )

    if not allow_normalized:
        return None
    normalized_chunk = normalize_text_with_offsets(chunk_text)
    normalized_quote = normalize_quote_text(cleaned_quote)
    if not normalized_quote:
        return None
    match_start = normalized_chunk.text.find(normalized_quote)
    if match_start < 0:
        return None
    match_end = match_start + len(normalized_quote) - 1
    try:
        start = normalized_chunk.starts[match_start]
        end = normalized_chunk.ends[match_end]
    except IndexError:
        return None
    if start >= end:
        return None
    return _span(
        quote_text=cleaned_quote,
        chunk_text=chunk_text,
        start=start,
        end=end,
        method=EVIDENCE_METHOD_NORMALIZED,
        document_id=document_id,
        chunk_index=chunk_index,
        section_index=section_index,
        page=page,
        chunk_start_offset=chunk_start_offset,
    )


def locate_chunk_evidence_span(
    quote: str,
    chunk: DocumentChunk,
    *,
    document_id: int | None = None,
    chunk_index: int | None = None,
    allow_normalized: bool = True,
) -> EvidenceSpan | None:
    """Locate a quote inside a document chunk using its stored provenance."""
    return locate_evidence_span(
        quote,
        chunk.text,
        document_id=document_id,
        chunk_index=chunk.chunk_index if chunk_index is None else chunk_index,
        section_index=chunk.section_index,
        page=chunk.page,
        chunk_start_offset=chunk.start_offset,
        allow_normalized=allow_normalized,
    )


def evidence_span_dedupe_key(span: EvidenceSpan) -> tuple[int, int | None, int | None, str]:
    """Return a stable key for deduplicating evidence spans within a claim."""
    return (span.chunk_index, span.start_char, span.end_char, span.quote_hash or span.quote)
