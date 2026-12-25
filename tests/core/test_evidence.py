"""Tests for deterministic evidence-span verification and claim identity."""

from __future__ import annotations

from synapse.core.evidence import (
    EVIDENCE_METHOD_EXACT,
    EVIDENCE_METHOD_NORMALIZED,
    compute_claim_key,
    evidence_span_dedupe_key,
    locate_chunk_evidence_span,
    locate_evidence_span,
    normalize_quote_text,
    quote_hash,
)
from synapse.domains.base import DocumentChunk


def test_locate_evidence_span_prefers_exact_match_and_derives_offsets() -> None:
    chunk_text = "Coolant flow lowers peak cell temperature."
    span = locate_evidence_span(
        "Coolant flow lowers",
        chunk_text,
        document_id=7,
        chunk_index=3,
        section_index=2,
        page=4,
        chunk_start_offset=100,
    )

    assert span is not None
    assert span.verified is True
    assert span.verification_method == EVIDENCE_METHOD_EXACT
    assert span.document_id == 7
    assert span.chunk_index == 3
    assert span.section_index == 2
    assert span.page == 4
    assert span.quote == "Coolant flow lowers"
    assert span.start_char == 0
    assert span.end_char == 19
    assert span.document_start_offset == 100
    assert span.document_end_offset == 119
    assert chunk_text[span.start_char : span.end_char] == span.quote
    assert span.quote_hash == quote_hash("Coolant flow lowers")


def test_locate_evidence_span_normalizes_case_and_whitespace_with_offsets() -> None:
    chunk_text = "Fast charging\n  heats cells. Thermal runaway degrades safety."
    span = locate_evidence_span(
        "fast   charging heats cells",
        chunk_text,
        chunk_start_offset=40,
    )

    assert span is not None
    assert span.verification_method == EVIDENCE_METHOD_NORMALIZED
    assert span.quote == "Fast charging\n  heats cells"
    assert span.start_char == 0
    assert span.end_char == len("Fast charging\n  heats cells")
    assert chunk_text[span.start_char : span.end_char] == span.quote
    assert span.document_start_offset == 40
    assert span.document_end_offset == 40 + span.end_char


def test_locate_evidence_span_handles_casefold_expansion_and_rejects_fabrication() -> None:
    span = locate_evidence_span("STRASSE", "Straße und Verkehr")
    assert span is not None
    assert span.verification_method == EVIDENCE_METHOD_NORMALIZED
    assert span.quote == "Straße"
    assert span.start_char == 0
    assert span.end_char == len("Straße")
    assert normalize_quote_text("  A\tB  ") == "a b"

    assert locate_evidence_span("invented quote", "Real source text.") is None
    assert locate_evidence_span("   ", "Real source text.") is None
    assert locate_evidence_span("coolant flow", "") is None
    assert (
        locate_evidence_span(
            "COOLANT FLOW",
            "Coolant flow lowers temperature.",
            allow_normalized=False,
        )
        is None
    )


def test_locate_evidence_span_picks_first_repeated_occurrence() -> None:
    chunk_text = "alpha beta then alpha beta again"
    span = locate_evidence_span("alpha beta", chunk_text)
    assert span is not None
    assert span.start_char == 0
    assert span.end_char == len("alpha beta")
    assert span.verification_method == EVIDENCE_METHOD_EXACT


def test_locate_chunk_evidence_span_uses_chunk_provenance() -> None:
    chunk = DocumentChunk(
        chunk_index=5,
        section_index=1,
        text="Pump forces coolant flow through the cold plate.",
        start_offset=200,
        end_offset=245,
        page=9,
    )
    span = locate_chunk_evidence_span("pump forces coolant flow", chunk, document_id=11)
    assert span is not None
    assert span.document_id == 11
    assert span.chunk_index == 5
    assert span.section_index == 1
    assert span.page == 9
    assert span.quote == "Pump forces coolant flow"
    assert span.start_char == 0
    assert span.end_char == len("Pump forces coolant flow")
    assert span.document_start_offset == 200
    assert span.document_end_offset == 200 + span.end_char
    assert evidence_span_dedupe_key(span) == (
        5,
        0,
        len("Pump forces coolant flow"),
        span.quote_hash,
    )


def test_compute_claim_key_is_stable_across_qualifier_order_and_locality() -> None:
    first = compute_claim_key(
        subject="Coolant Flow",
        predicate="improves",
        object="Battery Stability",
        polarity="positive",
        qualifiers=["low temperature", "steady state"],
    )
    second = compute_claim_key(
        subject=" coolant   flow ",
        predicate="Improves",
        object="battery stability",
        polarity="positive",
        qualifiers=["steady state", "low temperature", "steady state"],
    )
    opposing = compute_claim_key(
        subject="Coolant Flow",
        predicate="improves",
        object="Battery Stability",
        polarity="negative",
        qualifiers=["low temperature", "steady state"],
    )
    assert first == second
    assert first != opposing
    assert len(first) == 64
