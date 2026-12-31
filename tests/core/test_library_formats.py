"""Fixture tests for deterministic BibTeX, RIS, and Zotero parsers/writers."""

from __future__ import annotations

from pathlib import Path

import pytest

from synapse.core.library_formats import (
    LibraryFormatError,
    parse_bibtex_bytes,
    parse_library_bytes,
    parse_library_file,
    parse_ris_bytes,
    parse_sidecar_bytes,
    parse_zotero_bytes,
    render_bibtex,
    render_ris,
    render_sidecar,
    render_zotero,
)

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "library"


def test_bibtex_fixture_parses_nested_braces_unicode_and_malformed_entry() -> None:
    result = parse_library_file(FIXTURE_DIR / "sample.bib", format="bibtex")
    assert result.source_format == "bibtex"
    assert len(result.records) == 3
    first, second, malformed = result.records
    assert first.source_key == "smith2024coolant"
    assert first.title == "Coolant Flow and Thermal Stability"
    assert first.authors == ["Alice Smith", "Bob Doe"]
    assert first.journal == "Journal of Cooling"
    assert first.pub_year == 2024
    assert first.doi == "10.1000/cool.2024"
    assert first.pmid == "12345678"
    assert first.keywords == ["thermal", "safety"]
    assert first.fields["volume"] == "12"
    assert first.fields["issue"] == "3"
    assert first.fields["pages"] == "101-118"
    assert first.raw_sha256

    assert second.source_key == "muller2021heat"
    assert second.authors == ["Jürgen Müller"]
    assert second.entry_type == "book"
    assert second.fields["publisher"] == "Springer"
    assert second.fields["isbn"] == "978-3-000000-00-0"

    assert malformed.source_key == "malformed2020"
    assert malformed.title is None
    assert "missing_title" in malformed.warnings


def test_duplicate_doi_fixture_and_bibtex_roundtrip() -> None:
    duplicate = parse_library_file(FIXTURE_DIR / "duplicate.bib", format="auto")
    assert len(duplicate.records) == 2
    assert duplicate.records[0].doi == duplicate.records[1].doi == "10.1000/dup"

    records = parse_library_file(FIXTURE_DIR / "sample.bib", format="bibtex").records[:2]
    rendered = render_bibtex(records)
    assert "@article{smith2024coolant," in rendered
    reparsed = parse_bibtex_bytes(rendered.encode("utf-8"))
    assert len(reparsed.records) == 2
    assert reparsed.records[0].title == records[0].title
    assert reparsed.records[0].doi == records[0].doi
    assert reparsed.records[0].pmid == records[0].pmid
    assert reparsed.records[0].authors == records[0].authors
    assert reparsed.records[0].fields["issue"] == "3"
    assert reparsed.records[0].fields["pages"] == "101-118"
    assert reparsed.records[0].keywords == ["thermal", "safety"]


def test_ris_fixture_continuations_encoding_and_roundtrip() -> None:
    result = parse_library_file(FIXTURE_DIR / "sample.ris", format="ris")
    assert result.source_format == "ris"
    assert len(result.records) == 2
    first, second = result.records
    assert first.source_key == "ris2023"
    assert first.title == "Pump Pressure Regulation"
    assert first.authors == ["Alice Smith", "Bob Doe"]
    assert first.journal == "Thermal Engineering"
    assert first.pub_year == 2023
    assert first.doi == "10.1000/ris.2023"
    assert first.abstract == "Pump pressure regulation stabilizes coolant flow."
    assert first.keywords == ["pump", "coolant"]
    assert first.url == "https://example.test/paper"
    assert first.fields["volume"] == "8"
    assert first.fields["issue"] == "2"
    assert first.fields["pages"] == "55-70"
    assert second.entry_type == "BOOK"
    assert second.fields["publisher"] == "Technical Press"
    assert second.fields["note"] == "Reference book note"

    latin = parse_library_file(FIXTURE_DIR / "latin1.ris", format="ris")
    assert latin.encoding == "latin-1"
    assert latin.records[0].title == "Café Cooling"
    assert latin.records[0].authors == ["Jürgen Müller"]

    rendered = render_ris([first, second])
    reparsed = parse_ris_bytes(rendered.encode("utf-8"))
    assert len(reparsed.records) == 2
    assert reparsed.records[0].title == first.title
    assert reparsed.records[0].doi == first.doi
    assert reparsed.records[0].fields["pages"] == "55-70"
    assert reparsed.records[0].keywords == ["pump", "coolant"]


def test_zotero_fixture_creators_tags_collections_notes_and_roundtrip() -> None:
    result = parse_library_file(FIXTURE_DIR / "sample.zotero.json", format="zotero")
    assert result.source_format == "zotero"
    assert len(result.records) == 1
    record = result.records[0]
    assert record.source_key == "ZOT1"
    assert record.title == "Zotero Coolant Study"
    assert record.authors == ["Ada Lovelace"]
    assert record.journal == "Cooling Letters"
    assert record.pub_year == 2022
    assert record.doi == "10.1000/zotero.1"
    assert record.pmid == "87654321"
    assert record.keywords == ["analysis"]
    assert record.abstract == "Zotero abstract text."
    assert record.fields["volume"] == "4"
    assert record.fields["issue"] == "1"
    assert record.fields["pages"] == "7-9"
    assert result.collections[0]["name"] == "Zotero Cooling"
    assert result.collections[0]["kind"] == "project"
    assert result.notes[0]["body"] == "Check cited evidence."

    rendered = render_zotero(
        [record],
        collections=result.collections,
        notes=result.notes,
    )
    reparsed = parse_zotero_bytes(rendered.encode("utf-8"))
    assert len(reparsed.records) == 1
    assert reparsed.records[0].title == record.title
    assert reparsed.records[0].doi == record.doi
    assert reparsed.records[0].pmid == record.pmid
    assert reparsed.collections[0]["paper_keys"] == ["ZOT1"]
    assert reparsed.notes[0]["body"] == "Check cited evidence."


def test_sidecar_and_malformed_format_errors() -> None:
    sidecar = render_sidecar(
        format="bibtex",
        collections=[{"name": "C", "tags": ["t"], "paper_keys": ["k"]}],
        notes=[{"target_kind": "collection", "body": "note"}],
    )
    parsed = parse_sidecar_bytes(sidecar.encode("utf-8"))
    assert parsed["schema_version"] == "library-connector-v1"
    assert parsed["collections"][0]["name"] == "C"

    with pytest.raises(LibraryFormatError) as invalid_json:
        parse_library_bytes(b"{not-json", format="zotero")
    assert invalid_json.value.code == "invalid_library_file"
    with pytest.raises(LibraryFormatError) as empty:
        parse_library_bytes(b"", format="auto")
    assert empty.value.code == "invalid_library_file"
    with pytest.raises(LibraryFormatError) as unknown:
        parse_library_bytes(b"data", format="unknown")
    assert unknown.value.code == "unsupported_library_format"
    with pytest.raises(LibraryFormatError) as missing:
        parse_library_file(FIXTURE_DIR / "missing.bib")
    assert missing.value.code == "invalid_library_file"
