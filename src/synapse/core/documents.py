"""Domain-neutral document sectioning and deterministic chunk helpers."""

from __future__ import annotations

from collections.abc import Sequence

from synapse.domains.base import DocumentChunk, DocumentSection

DEFAULT_CHUNK_CHARS = 1200
DEFAULT_CHUNK_OVERLAP = 200


def build_sections_from_text(
    text: str | None,
    *,
    title: str | None = None,
    section_index: int = 0,
    level: int = 1,
    start_offset: int = 0,
) -> list[DocumentSection]:
    """Wrap text as a single source section when it contains non-whitespace."""
    if text is None or not text.strip():
        return []
    return [
        DocumentSection(
            section_index=section_index,
            title=title,
            level=level,
            text=text,
            start_offset=start_offset,
            end_offset=start_offset + len(text),
        )
    ]


def chunk_sections(
    sections: Sequence[DocumentSection],
    *,
    max_chars: int = DEFAULT_CHUNK_CHARS,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Split sections into deterministic, provenance-preserving chunks."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be >= 0 and < max_chars")

    chunks: list[DocumentChunk] = []
    for section in sections:
        text = section.text
        base_offset = section.start_offset or 0
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):
                boundary = max(
                    text.rfind(" ", start, end),
                    text.rfind("\n", start, end),
                )
                if boundary > start + max_chars // 2:
                    end = boundary + 1
            raw = text[start:end]
            stripped = raw.strip()
            if stripped:
                leading = len(raw) - len(raw.lstrip())
                trailing = len(raw) - len(raw.rstrip())
                chunks.append(
                    DocumentChunk(
                        chunk_index=len(chunks),
                        section_index=section.section_index,
                        text=stripped,
                        start_offset=base_offset + start + leading,
                        end_offset=base_offset + end - trailing,
                    )
                )
            if end >= len(text):
                break
            start = max(start + 1, end - overlap)
    return chunks


def document_structure_from_abstract(
    abstract: str | None,
) -> tuple[list[DocumentSection], list[DocumentChunk]]:
    """Build legacy abstract section/chunk storage for a source document."""
    sections = build_sections_from_text(abstract, title="Abstract")
    return sections, chunk_sections(sections)
