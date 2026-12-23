"""Local document parsing for PDF, DOCX, Markdown, and plain text uploads."""

from __future__ import annotations

import io
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import docx
import pymupdf
import pytesseract
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from synapse.config import IngestionSettings
from synapse.core.documents import chunk_sections
from synapse.domains.base import (
    DocumentChunk,
    DocumentSection,
    SourceReference,
)

OcrFn = Callable[[bytes, int], str]

_MEDIA_TYPES: dict[str, Literal["pdf", "docx", "markdown", "text"]] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
    ".text": "text",
}
_MIME_TYPES: dict[str, Literal["pdf", "docx", "markdown", "text"]] = {
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "text/markdown": "markdown",
    "text/x-markdown": "markdown",
    "text/plain": "text",
}
_DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")
_PMID_RE = re.compile(r"PMID:?\s*(\d{5,9})", re.IGNORECASE)
_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_REFERENCES_HEADING_RE = re.compile(
    r"(?im)^[ \t]*(?:references|bibliography|works[ \t]+cited)[ \t]*:?[ \t]*$"
)
_REF_NUMBER_RE = re.compile(r"^\s*(?:\[\d+\]|\d+[.)])\s+")
_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_QUOTED_TITLE_RE = re.compile(r'["“](.+?)["”]')


class IngestionError(Exception):
    """Parsing or upload validation failure."""


class OcrUnavailableError(Exception):
    """OCR backend is unavailable on this host."""


class ParsedUpload(BaseModel):
    """Normalized parse result ready for persistence."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    media_type: Literal["pdf", "docx", "markdown", "text"]
    title: str
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    publication_year: int | None = None
    doi: str | None = None
    sections: list[DocumentSection] = Field(default_factory=list)
    chunks: list[DocumentChunk] = Field(default_factory=list)
    references: list[SourceReference] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    ocr_used: bool = False
    pages_processed: int = 0
    total_pages: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class _ExtractedText:
    text: str
    warnings: list[str]
    ocr_used: bool
    pages_processed: int
    total_pages: int | None
    sections: list[DocumentSection]
    page_by_section: dict[int, int]
    metadata: dict[str, Any]


def detect_media_type(
    filename: str, media_type: str | None = None
) -> Literal["pdf", "docx", "markdown", "text"]:
    """Detect a supported local document media type from extension or MIME hint."""
    suffix = Path(filename).suffix.casefold()
    if suffix in _MEDIA_TYPES:
        return _MEDIA_TYPES[suffix]
    if media_type is not None:
        normalized = media_type.split(";", 1)[0].strip().casefold()
        if normalized in _MEDIA_TYPES:
            return _MEDIA_TYPES[normalized]
        if normalized == "pdf":
            return "pdf"
        if normalized == "docx":
            return "docx"
        if normalized in {"markdown", "md"}:
            return "markdown"
        if normalized in {"text", "txt"}:
            return "text"
        if normalized in _MIME_TYPES:
            return _MIME_TYPES[normalized]
    raise IngestionError(
        f"unsupported file type for {filename!r}; expected PDF, DOCX, Markdown, or text"
    )


def default_ocr(png_bytes: bytes, page_number: int) -> str:
    """Run Tesseract OCR on a rendered PDF page image when available."""
    try:
        image = Image.open(io.BytesIO(png_bytes))
        return str(pytesseract.image_to_string(image))
    except Exception as exc:
        raise OcrUnavailableError(str(exc)) from exc


def _decode_text(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def _split_authors(raw: str | None) -> list[str]:
    if raw is None or not raw.strip():
        return []
    parts = re.split(r"\s*(?:;|\band\b)\s*", raw.strip(), flags=re.IGNORECASE)
    return [part.strip() for part in parts if part.strip()][:50]


def _find_first_doi(text: str) -> str | None:
    match = _DOI_RE.search(text)
    if match is None:
        return None
    return match.group(0).rstrip(".,;:)]").casefold() or None


def _parse_reference_entry(raw_text: str) -> SourceReference:
    cleaned = " ".join(raw_text.split()).strip()
    doi_match = _DOI_RE.search(cleaned)
    doi = doi_match.group(0).rstrip(".,;:)]").casefold() if doi_match else None
    pmid_match = _PMID_RE.search(cleaned)
    pmid = pmid_match.group(1) if pmid_match else None
    year_match = _YEAR_RE.search(cleaned)
    year = int(year_match.group(1)) if year_match else None
    quote_match = _QUOTED_TITLE_RE.search(cleaned)
    title = quote_match.group(1).strip() if quote_match else None
    authors = cleaned.split(year_match.group(0), 1)[0].strip(" .") if year_match else None
    if authors and len(authors) > 300:
        authors = authors[:300]
    return SourceReference(
        raw_text=cleaned,
        title=title,
        authors=authors or None,
        year=year,
        doi=doi,
        pmid=pmid,
    )


def extract_references(text: str, *, limit: int = 200) -> list[SourceReference]:
    """Extract reference entries from a References/Bibliography section."""
    headings = list(_REFERENCES_HEADING_RE.finditer(text))
    if not headings:
        return []
    block = text[headings[-1].end() :]
    entries: list[str] = []
    current: list[str] = []
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        starts_new = bool(_REF_NUMBER_RE.match(line))
        if starts_new or (
            current
            and len(" ".join(current)) > 40
            and line[:1].isupper()
            and year_like_reference_start(line)
        ):
            if current:
                entries.append(" ".join(current))
            current = [_REF_NUMBER_RE.sub("", line, count=1).strip()]
        else:
            current.append(line)
        if len(entries) >= limit:
            break
    if current and len(entries) < limit:
        entries.append(" ".join(current))
    references: list[SourceReference] = []
    for entry in entries[:limit]:
        cleaned = " ".join(entry.split())
        if len(cleaned) < 8:
            continue
        references.append(_parse_reference_entry(cleaned))
    return references


def year_like_reference_start(line: str) -> bool:
    """Heuristic for unnumbered multi-line references: author/year start."""
    return bool(re.match(r"^[A-Z][A-Za-z'\-]+,\s+.*(?:19|20)\d{2}", line))


def sections_from_pages(
    pages: list[tuple[int, str]],
) -> tuple[list[DocumentSection], dict[int, int]]:
    """Build offset-preserving page sections and page-number map."""
    sections: list[DocumentSection] = []
    page_by_section: dict[int, int] = {}
    offset = 0
    for page_number, raw_text in pages:
        text = raw_text.strip()
        if not text:
            continue
        section_index = len(sections)
        sections.append(
            DocumentSection(
                section_index=section_index,
                title=f"Page {page_number}",
                level=1,
                text=text,
                start_offset=offset,
                end_offset=offset + len(text),
            )
        )
        page_by_section[section_index] = page_number
        offset += len(text) + 2
    return sections, page_by_section


def _finalize_chunks(
    raw_chunks: list[DocumentChunk],
    page_by_section: dict[int, int],
) -> list[DocumentChunk]:
    result: list[DocumentChunk] = []
    for chunk in raw_chunks:
        page = page_by_section.get(chunk.section_index) if chunk.section_index is not None else None
        result.append(chunk.model_copy(update={"page": page}))
    return result


def _parse_pdf(
    content: bytes,
    *,
    settings: IngestionSettings,
    ocr_fn: OcrFn,
    filename: str,
) -> _ExtractedText:
    try:
        document = pymupdf.open(stream=content, filetype="pdf")  # type: ignore[no-untyped-call]
    except Exception as exc:
        raise IngestionError(f"invalid PDF document: {exc}") from exc

    try:
        warnings: list[str] = []
        pages: list[tuple[int, str]] = []
        ocr_used = False
        total_pages = len(document)
        for page_index in range(total_pages):
            page = document[page_index]
            text = str(page.get_text("text") or "").strip()  # type: ignore[no-untyped-call]
            if len(text) < settings.ocr_min_chars:
                try:
                    pixmap = page.get_pixmap(
                        matrix=pymupdf.Matrix(2, 2),  # type: ignore[no-untyped-call]
                        alpha=False,
                    )
                    ocr_text = ocr_fn(pixmap.tobytes("png"), page_index + 1).strip()  # type: ignore[no-untyped-call]
                except OcrUnavailableError:
                    warnings.append(f"ocr_unavailable:page:{page_index + 1}")
                    ocr_text = ""
                except Exception as exc:
                    warnings.append(f"ocr_failed:page:{page_index + 1}:{exc}")
                    ocr_text = ""
                if ocr_text:
                    ocr_used = True
                    warnings.append(f"ocr_used:page:{page_index + 1}")
                    if len(ocr_text) > len(text):
                        text = ocr_text
            if text:
                pages.append((page_index + 1, text))
        pdf_metadata: dict[str, Any] = dict(document.metadata or {})
    finally:
        document.close()  # type: ignore[no-untyped-call]

    if not pages:
        raise IngestionError("PDF contains no extractable text and OCR produced no text")

    sections, page_by_section = sections_from_pages(pages)
    full_text = "\n\n".join(section.text for section in sections)
    metadata: dict[str, Any] = {
        "format": "pdf",
        "page_count": total_pages,
        "pdf_metadata": {
            key: value for key, value in pdf_metadata.items() if value not in (None, "")
        },
    }
    title = str(pdf_metadata.get("title") or "").strip()
    if not title:
        title_line = next(
            (line.strip() for line in full_text.splitlines() if line.strip().startswith("#")),
            "",
        )
        title = title_line.lstrip("#").strip()
    if not title:
        title = Path(filename).stem
    authors = _split_authors(str(pdf_metadata.get("author") or ""))
    publication_year = _extract_year(str(pdf_metadata.get("creationDate") or ""))
    return _ExtractedText(
        text=full_text,
        warnings=warnings,
        ocr_used=ocr_used,
        pages_processed=len(pages),
        total_pages=total_pages,
        sections=sections,
        page_by_section=page_by_section,
        metadata={
            **metadata,
            "title": title,
            "authors": authors,
            "publication_year": publication_year,
            "doi": _find_first_doi(full_text),
        },
    )


def _extract_year(text: str) -> int | None:
    match = _YEAR_RE.search(text)
    return int(match.group(1)) if match else None


def _parse_docx(content: bytes, filename: str) -> _ExtractedText:
    try:
        document = docx.Document(io.BytesIO(content))
    except Exception as exc:
        raise IngestionError(f"invalid DOCX document: {exc}") from exc

    warnings: list[str] = []
    raw_sections: list[tuple[str | None, int, list[str]]] = []
    current_title: str | None = None
    current_level = 1
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines
        if current_lines:
            raw_sections.append((current_title, current_level, current_lines))
            current_lines = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style_name = str(paragraph.style.name if paragraph.style is not None else "")
        if style_name.casefold().startswith("heading"):
            flush()
            digits = re.findall(r"\d+", style_name)
            current_level = int(digits[0]) if digits else 1
            current_title = text
        else:
            current_lines.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                current_lines.append(" | ".join(cells))
    flush()

    sections: list[DocumentSection] = []
    offset = 0
    for title, level, lines in raw_sections:
        text = "\n".join(lines).strip()
        if not text:
            continue
        sections.append(
            DocumentSection(
                section_index=len(sections),
                title=title,
                level=level,
                text=text,
                start_offset=offset,
                end_offset=offset + len(text),
            )
        )
        offset += len(text) + 2
    if not sections:
        raise IngestionError("DOCX contains no extractable text")
    core = document.core_properties
    title = (core.title or "").strip() or (sections[0].title or Path(filename).stem)
    authors = _split_authors(core.author)
    full_text = "\n\n".join(
        f"{section.title}\n{section.text}" if section.title else section.text
        for section in sections
    )
    return _ExtractedText(
        text=full_text,
        warnings=warnings,
        ocr_used=False,
        pages_processed=len(sections),
        total_pages=None,
        sections=sections,
        page_by_section={},
        metadata={
            "format": "docx",
            "title": title,
            "authors": authors,
            "publication_year": _extract_year(str(core.created or "")),
            "doi": _find_first_doi(full_text),
        },
    )


def _parse_markdown(content: bytes, filename: str) -> _ExtractedText:
    text = _decode_text(content)
    lines = text.splitlines()
    sections: list[DocumentSection] = []
    first_h1_title: str | None = None
    current_title: str | None = None
    current_level = 1
    current_lines: list[str] = []
    offset = 0

    def flush() -> None:
        nonlocal current_lines, offset
        body = "\n".join(current_lines).strip()
        if body:
            sections.append(
                DocumentSection(
                    section_index=len(sections),
                    title=current_title,
                    level=current_level,
                    text=body,
                    start_offset=offset,
                    end_offset=offset + len(body),
                )
            )
            offset += len(body) + 2
        current_lines = []

    for line in lines:
        match = _MARKDOWN_HEADING_RE.match(line)
        if match:
            flush()
            current_level = len(match.group(1))
            current_title = match.group(2).strip()
            if current_level == 1 and first_h1_title is None:
                first_h1_title = current_title
        else:
            current_lines.append(line)
    flush()
    if not sections:
        raise IngestionError("Markdown document contains no text")
    title = first_h1_title or next(
        (section.title for section in sections if section.title),
        Path(filename).stem,
    )
    full_text = "\n\n".join(
        f"{section.title}\n{section.text}" if section.title else section.text
        for section in sections
    )
    return _ExtractedText(
        text=full_text,
        warnings=[],
        ocr_used=False,
        pages_processed=len(sections),
        total_pages=None,
        sections=sections,
        page_by_section={},
        metadata={
            "format": "markdown",
            "title": title,
            "authors": [],
            "publication_year": None,
            "doi": _find_first_doi(full_text),
        },
    )


def _parse_text(content: bytes, filename: str) -> _ExtractedText:
    text = _decode_text(content).strip()
    if not text:
        raise IngestionError("text document is empty")
    sections = [
        DocumentSection(
            section_index=0,
            title=None,
            level=1,
            text=text,
            start_offset=0,
            end_offset=len(text),
        )
    ]
    return _ExtractedText(
        text=text,
        warnings=[],
        ocr_used=False,
        pages_processed=1,
        total_pages=1,
        sections=sections,
        page_by_section={},
        metadata={
            "format": "text",
            "title": Path(filename).stem,
            "authors": [],
            "publication_year": None,
            "doi": _find_first_doi(text),
        },
    )


def parse_upload(
    filename: str,
    content: bytes,
    *,
    media_type: str | None = None,
    settings: IngestionSettings | None = None,
    ocr_fn: OcrFn | None = None,
) -> ParsedUpload:
    """Parse an uploaded PDF, DOCX, Markdown, or text file with provenance."""
    resolved_settings = settings or IngestionSettings()
    if not content:
        raise IngestionError("uploaded file is empty")
    if len(content) > resolved_settings.max_upload_bytes:
        raise IngestionError(
            f"uploaded file exceeds maximum size of {resolved_settings.max_upload_bytes} bytes"
        )
    resolved_media = detect_media_type(filename, media_type)
    parser_ocr = ocr_fn or default_ocr

    if resolved_media == "pdf":
        parsed = _parse_pdf(
            content,
            settings=resolved_settings,
            ocr_fn=parser_ocr,
            filename=filename,
        )
    elif resolved_media == "docx":
        parsed = _parse_docx(content, filename)
    elif resolved_media == "markdown":
        parsed = _parse_markdown(content, filename)
    else:
        parsed = _parse_text(content, filename)

    raw_chunks = chunk_sections(
        parsed.sections,
        max_chars=resolved_settings.chunk_chars,
        overlap=resolved_settings.chunk_overlap,
    )
    chunks = _finalize_chunks(raw_chunks, parsed.page_by_section)
    warnings = list(parsed.warnings)
    if len(chunks) > resolved_settings.max_chunks_per_document:
        chunks = chunks[: resolved_settings.max_chunks_per_document]
        warnings.append(
            f"chunks_truncated:{len(raw_chunks)}->{resolved_settings.max_chunks_per_document}"
        )

    references = extract_references(parsed.text)
    metadata = dict(parsed.metadata)
    metadata.update(
        {
            "section_count": len(parsed.sections),
            "chunk_count": len(chunks),
            "reference_count": len(references),
        }
    )
    return ParsedUpload(
        filename=filename,
        media_type=resolved_media,
        title=str(metadata.get("title") or Path(filename).stem),
        abstract=None,
        authors=list(metadata.get("authors") or []),
        publication_year=metadata.get("publication_year")
        if isinstance(metadata.get("publication_year"), int)
        else None,
        doi=str(metadata["doi"]) if metadata.get("doi") else None,
        sections=parsed.sections,
        chunks=chunks,
        references=references,
        warnings=warnings,
        ocr_used=parsed.ocr_used,
        pages_processed=parsed.pages_processed,
        total_pages=parsed.total_pages,
        metadata=metadata,
    )
