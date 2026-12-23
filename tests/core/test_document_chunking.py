"""Tests for document sectioning and chunking helpers."""

from __future__ import annotations

import pytest

from synapse.core.documents import (
    build_sections_from_text,
    chunk_sections,
    document_structure_from_abstract,
)
from synapse.domains.base import DocumentSection


def test_build_sections_from_text_preserves_offsets() -> None:
    assert build_sections_from_text(None) == []
    assert build_sections_from_text("   ") == []

    sections = build_sections_from_text(
        "Abstract text",
        title="Abstract",
        section_index=2,
        level=2,
        start_offset=100,
    )
    assert len(sections) == 1
    section = sections[0]
    assert section.section_index == 2
    assert section.title == "Abstract"
    assert section.level == 2
    assert section.text == "Abstract text"
    assert section.start_offset == 100
    assert section.end_offset == 113


def test_chunk_sections_is_deterministic_with_overlap_and_offsets() -> None:
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    sections = build_sections_from_text(text, title="Body")

    first = chunk_sections(sections, max_chars=20, overlap=5)
    second = chunk_sections(sections, max_chars=20, overlap=5)

    assert first == second
    assert len(first) > 1
    assert [chunk.chunk_index for chunk in first] == list(range(len(first)))
    assert all(chunk.section_index == 0 for chunk in first)
    assert all(chunk.text for chunk in first)
    for chunk in first:
        assert chunk.start_offset is not None and chunk.end_offset is not None
        assert text[chunk.start_offset : chunk.end_offset] == chunk.text
    assert first[1].start_offset is not None and first[0].end_offset is not None
    assert first[1].start_offset < first[0].end_offset


def test_chunk_sections_fills_offset_across_sections() -> None:
    sections = [
        DocumentSection(
            section_index=0,
            title="One",
            text="first section",
            start_offset=10,
            end_offset=23,
        ),
        DocumentSection(
            section_index=1,
            title="Two",
            text="second section",
            start_offset=30,
            end_offset=44,
        ),
    ]
    chunks = chunk_sections(sections, max_chars=100, overlap=10)
    assert [(c.section_index, c.start_offset, c.end_offset) for c in chunks] == [
        (0, 10, 23),
        (1, 30, 44),
    ]


def test_chunk_sections_validates_arguments() -> None:
    sections = build_sections_from_text("text")
    with pytest.raises(ValueError):
        chunk_sections(sections, max_chars=0)
    with pytest.raises(ValueError):
        chunk_sections(sections, max_chars=10, overlap=-1)
    with pytest.raises(ValueError):
        chunk_sections(sections, max_chars=10, overlap=10)


def test_document_structure_from_abstract() -> None:
    empty_sections, empty_chunks = document_structure_from_abstract(None)
    assert empty_sections == []
    assert empty_chunks == []

    sections, chunks = document_structure_from_abstract("Abstract text here.")
    assert len(sections) == 1
    assert sections[0].title == "Abstract"
    assert len(chunks) == 1
    assert chunks[0].text == "Abstract text here."
    assert chunks[0].section_index == 0
