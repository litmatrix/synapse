"""Tests for local PDF/DOCX/Markdown/text parsing and reference extraction."""

from __future__ import annotations

import io

import docx
import pymupdf
import pytest

from synapse.config import IngestionSettings
from synapse.core.ingestion import (
    IngestionError,
    OcrUnavailableError,
    detect_media_type,
    extract_references,
    parse_upload,
)


def _pdf_bytes(pages: list[str], *, title: str = "Engineering Report") -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    document.set_metadata({"title": title, "author": "Ada Lovelace"})
    data = document.tobytes()
    document.close()
    return bytes(data)


def _docx_bytes() -> bytes:
    document = docx.Document()
    document.core_properties.title = "Battery Cooling Study"
    document.core_properties.author = "Ada Lovelace; Grace Hopper"
    document.add_heading("Introduction", level=1)
    document.add_paragraph("Thermal runaway degrades battery pack safety under fast charging.")
    document.add_heading("Method", level=2)
    document.add_paragraph("Computational fluid dynamics models the coolant flow.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Metric"
    table.rows[0].cells[1].text = "Value"
    document.add_heading("References", level=1)
    document.add_paragraph("[1] Smith, J. (2024). Battery thermal management. doi:10.1000/thermal")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_detect_media_type() -> None:
    assert detect_media_type("paper.pdf") == "pdf"
    assert detect_media_type("report.DOCX") == "docx"
    assert detect_media_type("notes.md") == "markdown"
    assert detect_media_type("notes.markdown") == "markdown"
    assert detect_media_type("notes.txt") == "text"
    assert detect_media_type("file.bin", "application/pdf") == "pdf"
    assert detect_media_type("file.bin", "pdf") == "pdf"
    assert detect_media_type("file.bin", "markdown") == "markdown"
    assert detect_media_type("file.bin", "text/plain") == "text"

    with pytest.raises(IngestionError):
        detect_media_type("archive.zip")
    with pytest.raises(IngestionError):
        detect_media_type("archive.zip", "application/zip")


def test_parse_markdown_sections_chunks_and_references() -> None:
    markdown = b"""# Battery Thermal Study

## Introduction
Fast charging increases heat generation in lithium-ion cells.

## Methods
A coolant channel model evaluates heat transfer performance.

## References
[1] Smith, J. (2024). "Battery thermal management". doi:10.1000/thermal. PMID: 12345678.
"""
    parsed = parse_upload(
        "battery.md",
        markdown,
        settings=IngestionSettings(chunk_chars=100, chunk_overlap=20),
    )

    assert parsed.media_type == "markdown"
    assert parsed.title == "Battery Thermal Study"
    assert [section.title for section in parsed.sections] == [
        "Introduction",
        "Methods",
        "References",
    ]
    assert len(parsed.chunks) >= 3
    assert all(chunk.text for chunk in parsed.chunks)
    assert parsed.metadata["section_count"] == 3
    assert parsed.metadata["chunk_count"] == len(parsed.chunks)
    assert parsed.metadata["reference_count"] == 1
    assert parsed.doi == "10.1000/thermal"
    assert len(parsed.references) == 1
    reference = parsed.references[0]
    assert reference.year == 2024
    assert reference.doi == "10.1000/thermal"
    assert reference.pmid == "12345678"
    assert reference.title == "Battery thermal management"
    assert "Smith" in (reference.authors or "")


def test_parse_text_and_validation_errors() -> None:
    parsed = parse_upload("notes.txt", b"Plain engineering note about pumps.")
    assert parsed.media_type == "text"
    assert parsed.title == "notes"
    assert parsed.sections[0].title is None
    assert parsed.chunks[0].text == "Plain engineering note about pumps."

    with pytest.raises(IngestionError, match="empty"):
        parse_upload("empty.txt", b"   ")
    with pytest.raises(IngestionError, match="maximum size"):
        parse_upload(
            "big.txt",
            b"x" * 20,
            settings=IngestionSettings(max_upload_bytes=10),
        )
    with pytest.raises(IngestionError, match="unsupported"):
        parse_upload("file.csv", b"a,b\n1,2")


def test_parse_docx_sections_tables_authors_and_references() -> None:
    parsed = parse_upload("battery.docx", _docx_bytes())

    assert parsed.media_type == "docx"
    assert parsed.title == "Battery Cooling Study"
    assert parsed.authors == ["Ada Lovelace", "Grace Hopper"]
    assert [section.title for section in parsed.sections] == [
        "Introduction",
        "Method",
        "References",
    ]
    assert parsed.sections[1].level == 2
    assert any("Metric | Value" in section.text for section in parsed.sections)
    assert len(parsed.references) == 1
    assert parsed.references[0].doi == "10.1000/thermal"
    assert parsed.references[0].year == 2024


def test_parse_pdf_pages_metadata_and_chunk_pages() -> None:
    pdf = _pdf_bytes(
        [
            "Battery cooling report\nThermal management improves fast charging safety.",
            "Methods\nCooling channels reduce peak cell temperature.",
        ]
    )
    parsed = parse_upload(
        "battery.pdf",
        pdf,
        settings=IngestionSettings(chunk_chars=100, chunk_overlap=10),
    )

    assert parsed.media_type == "pdf"
    assert parsed.title == "Engineering Report"
    assert parsed.authors == ["Ada Lovelace"]
    assert parsed.pages_processed == 2
    assert parsed.total_pages == 2
    assert [section.title for section in parsed.sections] == ["Page 1", "Page 2"]
    assert any(chunk.page == 1 for chunk in parsed.chunks)
    assert any(chunk.page == 2 for chunk in parsed.chunks)
    assert "Thermal management" in parsed.sections[0].text
    assert parsed.ocr_used is False
    assert not any(warning.startswith("ocr_unavailable") for warning in parsed.warnings)


def test_pdf_ocr_fallback_and_failure_paths() -> None:
    blank_pdf = _pdf_bytes([""])
    calls: list[int] = []

    def fake_ocr(png: bytes, page: int) -> str:
        calls.append(page)
        assert png.startswith(b"\x89PNG")
        return "OCR recovered cooling channel measurements."

    parsed = parse_upload("scan.pdf", blank_pdf, ocr_fn=fake_ocr)

    assert calls == [1]
    assert parsed.ocr_used is True
    assert "ocr_used:page:1" in parsed.warnings
    assert parsed.sections[0].text == "OCR recovered cooling channel measurements."

    def unavailable_ocr(png: bytes, page: int) -> str:
        raise OcrUnavailableError("tesseract missing")

    with pytest.raises(IngestionError, match="no extractable text"):
        parse_upload("scan.pdf", blank_pdf, ocr_fn=unavailable_ocr)

    short_text_pdf = _pdf_bytes(["Short"])
    parsed_with_warning = parse_upload(
        "short.pdf",
        short_text_pdf,
        ocr_fn=unavailable_ocr,
    )
    assert parsed_with_warning.sections[0].text == "Short"
    assert "ocr_unavailable:page:1" in parsed_with_warning.warnings
    assert parsed_with_warning.ocr_used is False


def test_parse_truncates_chunks_with_warning() -> None:
    text = "\n\n".join(f"Paragraph {index} discusses pumps and valves." for index in range(10))
    parsed = parse_upload(
        "notes.txt",
        text.encode(),
        settings=IngestionSettings(chunk_chars=100, chunk_overlap=10, max_chunks_per_document=2),
    )
    assert len(parsed.chunks) == 2
    assert any(warning.startswith("chunks_truncated:") for warning in parsed.warnings)


def test_extract_references_handles_numbered_and_unnumbered_entries() -> None:
    text = """Body text.

References
[1] Doe, J. (2021). "Pump design". doi:10.1000/a
[2] Roe, R. (2022). "Valve testing". PMID: 9876543
"""
    refs = extract_references(text)
    assert len(refs) == 2
    assert refs[0].doi == "10.1000/a"
    assert refs[0].year == 2021
    assert refs[1].pmid == "9876543"
    assert refs[1].year == 2022

    assert extract_references("No references section here.") == []
