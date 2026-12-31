"""Deterministic BibTeX, RIS, and Zotero JSON library format parsers/writers."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from synapse.core.audit import sha256_json, sha256_text

LIBRARY_CONNector_SCHEMA_VERSION: Literal["library-connector-v1"] = "library-connector-v1"
LIBRARY_SIDECAR_SCHEMA_VERSION = LIBRARY_CONNector_SCHEMA_VERSION
LIBRARY_CONNECTOR_PARSER_VERSION = "library-connector-parser-v1"
MAX_LIBRARY_IMPORT_BYTES = 50 * 1024 * 1024
MAX_LIBRARY_IMPORT_ENTRIES = 10000

LibraryFormat = Literal["bibtex", "ris", "zotero", "pdf_folder"]

_DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")
_PMID_RE = re.compile(r"PMID:?\s*(\d+)", re.IGNORECASE)
_YEAR_RE = re.compile(r"(?<!\d)((?:18|19|20|21)\d{2})(?!\d)")
_AUTHOR_SPLIT_RE = re.compile(r"\s+and\s+", re.IGNORECASE)
_BIBTEX_TYPE_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_BIBTEX_FIELD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_:-]*")
_RIS_TAG_RE = re.compile(r"^([A-Z0-9]{2})  -(?: (.*))?$")
_BIBTEX_ESCAPE_RE = re.compile(r"([&%$#_{}])")
_BIBTEX_UNESCAPE_RE = re.compile(r"\\([&%$#_{}])")


class LibraryFormatError(Exception):
    """Structured library connector parser/writer error."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_library_file",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LibraryRecord(_StrictModel):
    """Normalized bibliographic record shared by import and export formats."""

    source_index: int = 0
    source_key: str = ""
    entry_type: str = "article"
    title: str | None = None
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    editors: list[str] = Field(default_factory=list)
    journal: str | None = None
    pub_year: int | None = None
    doi: str | None = None
    pmid: str | None = None
    keywords: list[str] = Field(default_factory=list)
    url: str | None = None
    fields: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    raw_entry: dict[str, Any] = Field(default_factory=dict)
    raw_sha256: str = ""


class LibraryParseResult(_StrictModel):
    source_format: str
    encoding: str
    records: list[LibraryRecord] = Field(default_factory=list)
    collections: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(str(value).split()).strip()
    return cleaned or None


def _clean_multiline(value: Any) -> str | None:
    if value is None:
        return None
    lines = [
        line.strip() for line in str(value).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    cleaned = "\n".join(line for line in lines if line).strip()
    return cleaned or None


def normalize_doi(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    lowered = text.casefold()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
    ):
        if lowered.startswith(prefix):
            text = text[len(prefix) :].strip()
            lowered = text.casefold()
    match = _DOI_RE.search(text)
    if match is not None:
        return match.group(0).rstrip(".,;:)]}>").casefold() or None
    if text.casefold().startswith("10."):
        return text.rstrip(".,;:)]}>").casefold() or None
    return None


def normalize_pmid(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    match = _PMID_RE.search(text)
    if match is not None:
        return match.group(1)
    digits = re.sub(r"\D+", "", text)
    return digits or None


def normalize_year(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, int) and 1800 <= value <= 2100:
        return value
    match = _YEAR_RE.search(str(value))
    return int(match.group(1)) if match is not None else None


def normalize_author_name(value: str) -> str:
    cleaned = _clean_text(value) or ""
    if not cleaned:
        return ""
    if "," in cleaned:
        parts = [part.strip() for part in cleaned.split(",") if part.strip()]
        if len(parts) >= 2:
            return " ".join([*parts[1:], parts[0]]).strip()
    return cleaned


def normalize_authors(values: Sequence[str]) -> list[str]:
    authors: list[str] = []
    seen: set[str] = set()
    for value in values:
        for part in _AUTHOR_SPLIT_RE.split(str(value)):
            normalized = normalize_author_name(part)
            if not normalized:
                continue
            key = normalized.casefold()
            if key in seen:
                continue
            seen.add(key)
            authors.append(normalized)
    return authors[:200]


def _bounded_raw(value: Mapping[str, Any], *, max_chars: int = 4000) -> dict[str, Any]:
    bounded: dict[str, Any] = {}
    for key, item in sorted(value.items(), key=lambda pair: str(pair[0])):
        if isinstance(item, str):
            bounded[str(key)] = item[:max_chars]
        elif isinstance(item, (list, tuple)):
            bounded[str(key)] = [str(sub)[:max_chars] for sub in item][:100]
        elif isinstance(item, Mapping):
            bounded[str(key)] = _bounded_raw(item, max_chars=max_chars)
        elif item is None or isinstance(item, (int, float, bool)):
            bounded[str(key)] = item
        else:
            bounded[str(key)] = str(item)[:max_chars]
    return bounded


def decode_library_bytes(content: bytes) -> tuple[str, str]:
    if not content:
        raise LibraryFormatError("library import file is empty", code="invalid_library_file")
    if len(content) > MAX_LIBRARY_IMPORT_BYTES:
        raise LibraryFormatError(
            f"library import file exceeds {MAX_LIBRARY_IMPORT_BYTES} bytes",
            code="invalid_library_file",
        )
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return content.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace"), "utf-8-replace"


def detect_library_format(filename: str | None, content: bytes | None = None) -> LibraryFormat:
    suffix = Path(filename).suffix.casefold() if filename else ""
    if suffix in {".bib", ".bibtex"}:
        return "bibtex"
    if suffix == ".ris":
        return "ris"
    if suffix in {".json", ".zotero"} or (filename and "zotero" in filename.casefold()):
        return "zotero"
    if suffix:
        raise LibraryFormatError(
            f"unsupported library import extension: {suffix}",
            code="unsupported_library_format",
        )
    if content is not None:
        text, _ = decode_library_bytes(content)
        stripped = text.lstrip("\ufeff \t\r\n")
        if stripped.startswith("@"):
            return "bibtex"
        if stripped.startswith("TY  -") or "\nTY  -" in stripped:
            return "ris"
        if stripped.startswith("[") or stripped.startswith("{"):
            return "zotero"
    raise LibraryFormatError(
        "could not determine library format; specify --format bibtex|ris|zotero",
        code="unsupported_library_format",
    )


def _bibtex_unescape(value: str) -> str:
    return _BIBTEX_UNESCAPE_RE.sub(lambda match: match.group(1), value)


def _clean_bibtex_value(value: str) -> str:
    cleaned = _bibtex_unescape(value)
    cleaned = cleaned.replace("{", "").replace("}", "")
    return " ".join(cleaned.split()).strip()


def _bibtex_escape(value: str) -> str:
    return _BIBTEX_ESCAPE_RE.sub(lambda match: "\\" + match.group(1), value)


def _read_balanced(text: str, start: int, open_char: str, close_char: str) -> tuple[str, int]:
    depth = 0
    quoted = False
    escaped = False
    index = start
    while index < len(text):
        char = text[index]
        if escaped:
            escaped = False
            index += 1
            continue
        if char == "\\":
            escaped = True
            index += 1
            continue
        if char == '"' and open_char == "(":
            quoted = not quoted
            index += 1
            continue
        if char == '"' and open_char == "{":
            quoted = not quoted
            index += 1
            continue
        if not quoted:
            if char == open_char:
                depth += 1
            elif char == close_char:
                depth -= 1
                if depth == 0:
                    return text[start + 1 : index], index + 1
        index += 1
    return text[start + 1 :], len(text)


def _parse_bibtex_body(
    body: str,
) -> tuple[str, dict[str, str], list[str]]:
    warnings: list[str] = []
    index = 0
    length = len(body)
    while index < length and body[index].isspace():
        index += 1
    key_start = index
    while index < length and body[index] not in {",", "}", "\n"}:
        index += 1
    key = body[key_start:index].strip()
    if index < length and body[index] != ",":
        warnings.append("malformed_entry_header")
    if index < length and body[index] == ",":
        index += 1
    fields: dict[str, str] = {}
    while index < length:
        while index < length and body[index] in " \t\r\n,":
            index += 1
        if index >= length or body[index] == "}":
            break
        name_match = _BIBTEX_FIELD_RE.match(body, index)
        if name_match is None:
            warnings.append("malformed_field")
            next_comma = body.find(",", index)
            if next_comma < 0:
                break
            index = next_comma + 1
            continue
        name = name_match.group(0).casefold()
        index = name_match.end()
        while index < length and body[index].isspace():
            index += 1
        if index >= length or body[index] != "=":
            warnings.append(f"malformed_field:{name}")
            next_comma = body.find(",", index)
            if next_comma < 0:
                break
            index = next_comma + 1
            continue
        index += 1
        value_parts: list[str] = []
        while index < length:
            while index < length and body[index].isspace():
                index += 1
            if index >= length:
                break
            char = body[index]
            if char == "{":
                value, index = _read_balanced(body, index, "{", "}")
                value_parts.append(value)
            elif char == '"':
                quote_start = index
                index += 1
                escaped = False
                chars: list[str] = []
                while index < length:
                    current = body[index]
                    if escaped:
                        chars.append(current)
                        escaped = False
                    elif current == "\\":
                        chars.append(current)
                        escaped = True
                    elif current == '"':
                        index += 1
                        break
                    else:
                        chars.append(current)
                    index += 1
                else:
                    warnings.append(f"unterminated_quote:{name}")
                    del quote_start
                value_parts.append("".join(chars))
            else:
                bare_start = index
                while index < length and body[index] not in ",#\n\r}":
                    index += 1
                value_parts.append(body[bare_start:index].strip())
            while index < length and body[index].isspace():
                index += 1
            if index < length and body[index] == "#":
                index += 1
                continue
            break
        fields[name] = "".join(value_parts).strip()
        while index < length and body[index].isspace():
            index += 1
        if index < length and body[index] == ",":
            index += 1
        elif index < length and body[index] not in {"}", ","}:
            warnings.append(f"malformed_field_separator:{name}")
            next_comma = body.find(",", index)
            if next_comma < 0:
                break
            index = next_comma + 1
    return key, fields, warnings


def parse_bibtex_bytes(content: bytes) -> LibraryParseResult:
    text, encoding = decode_library_bytes(content)
    records: list[LibraryRecord] = []
    warnings: list[str] = []
    macros: dict[str, str] = {}
    index = 0
    length = len(text)
    while index < length and len(records) < MAX_LIBRARY_IMPORT_ENTRIES:
        at = text.find("@", index)
        if at < 0:
            break
        cursor = at + 1
        while cursor < length and text[cursor].isspace():
            cursor += 1
        type_match = _BIBTEX_TYPE_RE.match(text, cursor)
        if type_match is None:
            warnings.append(f"malformed_entry_at:{at}")
            index = at + 1
            continue
        entry_type = type_match.group(0).casefold()
        cursor = type_match.end()
        while cursor < length and text[cursor].isspace():
            cursor += 1
        if cursor >= length or text[cursor] not in "{(":
            warnings.append(f"malformed_entry_type:{entry_type}")
            index = type_match.end()
            continue
        open_char = text[cursor]
        close_char = "}" if open_char == "{" else ")"
        body, next_index = _read_balanced(text, cursor, open_char, close_char)
        if next_index >= length and not body.endswith("}"):
            warnings.append(f"unterminated_entry:{entry_type}")
        raw_block = text[at:next_index]
        index = next_index
        if entry_type in {"comment", "preamble"}:
            continue
        if entry_type == "string":
            key, string_fields, _ = _parse_bibtex_body(body)
            if key and "value" in string_fields:
                macros[key.casefold()] = _clean_bibtex_value(string_fields["value"])
            elif "=" in body:
                left, _, right = body.partition("=")
                macro_name = left.strip().casefold()
                macro_value = _clean_bibtex_value(right.strip().strip('{}"'))
                if macro_name:
                    macros[macro_name] = macro_value
            continue
        key, raw_fields, entry_warnings = _parse_bibtex_body(body)
        fields: dict[str, str] = {}
        for field_name, field_value in raw_fields.items():
            expanded = field_value
            if field_name != "title" and field_value.casefold() in macros:
                expanded = macros[field_value.casefold()]
            fields[field_name] = expanded

        def _field(field_map: Mapping[str, str], *names: str) -> str | None:
            for name in names:
                if name in field_map and field_map[name].strip():
                    return _clean_bibtex_value(field_map[name])
            return None

        title = _field(fields, "title")
        abstract = _clean_bibtex_value(fields.get("abstract", "")) or None
        authors = normalize_authors(
            _AUTHOR_SPLIT_RE.split(_clean_bibtex_value(fields.get("author", "")))
            if fields.get("author")
            else []
        )
        editors = normalize_authors(
            _AUTHOR_SPLIT_RE.split(_clean_bibtex_value(fields.get("editor", "")))
            if fields.get("editor")
            else []
        )
        journal = _field(fields, "journal", "journaltitle", "booktitle", "series")
        pub_year = normalize_year(_field(fields, "year", "date"))
        doi = normalize_doi(_field(fields, "doi"))
        pmid = normalize_pmid(_field(fields, "pmid", "pmcid"))
        if pmid is None:
            for candidate in ("note", "eprint", "url"):
                if fields.get(candidate):
                    pmid = normalize_pmid(fields[candidate])
                    if pmid:
                        break
        keywords_raw = _field(fields, "keywords", "keyword")
        keywords: list[str] = []
        if keywords_raw:
            for item in re.split(r"[;,]", keywords_raw):
                cleaned = _clean_text(item)
                if cleaned and cleaned not in keywords:
                    keywords.append(cleaned)
        url = _field(fields, "url", "howpublished")
        if url and not url.casefold().startswith(("http://", "https://", "www.")):
            url = None
        if not key:
            entry_warnings.append("missing_citation_key")
        if not title:
            entry_warnings.append("missing_title")
        if not key:
            key = f"entry-{len(records)}"
        known = {
            "title",
            "abstract",
            "author",
            "editor",
            "journal",
            "journaltitle",
            "booktitle",
            "series",
            "year",
            "date",
            "doi",
            "pmid",
            "keywords",
            "keyword",
            "url",
            "howpublished",
        }
        extra_fields = {
            field_name: _clean_bibtex_value(value)
            for field_name, value in sorted(fields.items())
            if field_name not in known and _clean_bibtex_value(value)
        }
        if "number" in extra_fields and "issue" not in extra_fields:
            extra_fields["issue"] = extra_fields.pop("number")
        if "pages" in extra_fields:
            extra_fields["pages"] = extra_fields["pages"].replace("--", "-")
        record = LibraryRecord(
            source_index=len(records),
            source_key=key,
            entry_type=entry_type or "misc",
            title=title,
            abstract=abstract,
            authors=authors,
            editors=editors,
            journal=journal,
            pub_year=pub_year,
            doi=doi,
            pmid=pmid,
            keywords=keywords,
            url=url,
            fields=extra_fields,
            warnings=sorted(set(entry_warnings)),
            raw_entry=_bounded_raw({"key": key, "type": entry_type, "fields": fields}),
            raw_sha256=sha256_text(raw_block),
        )
        records.append(record)
    if not records and not warnings:
        warnings.append("no_entries_found")
    return LibraryParseResult(
        source_format="bibtex",
        encoding=encoding,
        records=records,
        warnings=warnings,
    )


def parse_ris_bytes(content: bytes) -> LibraryParseResult:
    text, encoding = decode_library_bytes(content)
    records: list[LibraryRecord] = []
    warnings: list[str] = []
    current: dict[str, list[str]] = {}
    current_lines: list[str] = []
    last_tag: str | None = None
    for line_number, raw_line in enumerate(
        text.replace("\r\n", "\n").replace("\r", "\n").split("\n"), start=1
    ):
        line = raw_line.rstrip()
        if not line.strip():
            continue
        match = _RIS_TAG_RE.match(line)
        if match is not None:
            tag = match.group(1).upper()
            value = (match.group(2) or "").strip()
            if tag == "ER":
                if current:
                    records.append(
                        _ris_record_to_library_record(
                            current, current_lines, len(records), warnings
                        )
                    )
                current = {}
                current_lines = []
                last_tag = None
                continue
            current.setdefault(tag, []).append(value)
            current_lines.append(line)
            last_tag = tag
            continue
        if line[:1].isspace() and last_tag is not None:
            continuation = line.strip()
            if continuation:
                values = current.setdefault(last_tag, [""])
                values[-1] = f"{values[-1]} {continuation}".strip()
                current_lines.append(line)
            continue
        warnings.append(f"malformed_ris_line:{line_number}")
        if current:
            current_lines.append(line)
    if current:
        warnings.append("missing_ris_end_record")
        records.append(
            _ris_record_to_library_record(current, current_lines, len(records), warnings)
        )
    if not records and not warnings:
        warnings.append("no_entries_found")
    return LibraryParseResult(
        source_format="ris",
        encoding=encoding,
        records=records,
        warnings=warnings,
    )


def _ris_record_to_library_record(
    tags: Mapping[str, list[str]],
    raw_lines: Sequence[str],
    index: int,
    parser_warnings: list[str],
) -> LibraryRecord:
    def _values(*names: str) -> list[str]:
        values: list[str] = []
        for name in names:
            values.extend(item for item in tags.get(name, []) if str(item).strip())
        return values

    def _first(*names: str) -> str | None:
        for item in _values(*names):
            return item
        return None

    warnings: list[str] = []
    source_key = _clean_text(_first("ID", "AN", "M3")) or f"ris-{index}"
    entry_type = (_clean_text(_first("TY")) or "JOUR").upper()
    title = _clean_text(_first("TI", "T1"))
    abstract = _clean_multiline(_first("AB"))
    authors = normalize_authors(_values("AU", "A1"))
    editors = normalize_authors(_values("A2", "ED"))
    journal = _clean_text(_first("JO", "JF", "T2", "T3"))
    pub_year = normalize_year(_first("PY", "Y1", "DA"))
    doi = normalize_doi(_first("DO"))
    pmid = normalize_pmid(_first("PM", "PMID"))
    if pmid is None:
        for value in _values("N1", "ID", "AN"):
            if "pmid" in value.casefold():
                pmid = normalize_pmid(value)
                if pmid:
                    break
    keywords = [item for item in (_clean_text(raw) for raw in _values("KW")) if item]
    deduped_keywords: list[str] = []
    for keyword in keywords:
        if keyword not in deduped_keywords:
            deduped_keywords.append(keyword)
    url = _clean_text(_first("UR"))
    fields: dict[str, Any] = {
        "ris_type": entry_type,
        "volume": _clean_text(_first("VL")),
        "issue": _clean_text(_first("IS")),
        "start_page": _clean_text(_first("SP")),
        "end_page": _clean_text(_first("EP")),
        "publisher": _clean_text(_first("PB")),
        "issn": _clean_text(_first("SN")),
        "language": _clean_text(_first("LA")),
        "note": _clean_multiline(_first("N1")),
        "database": _clean_text(_first("DB")),
    }
    pages = None
    start_page = fields.get("start_page")
    end_page = fields.get("end_page")
    if start_page and end_page:
        pages = f"{start_page}-{end_page}"
    elif start_page:
        pages = str(start_page)
    if pages:
        fields["pages"] = pages
    fields = {key: value for key, value in fields.items() if value not in (None, "")}
    if not title:
        warnings.append("missing_title")
    raw_fields = {tag: list(values) for tag, values in sorted(tags.items())}
    parser_warnings.extend(warnings)
    return LibraryRecord(
        source_index=index,
        source_key=source_key,
        entry_type=entry_type,
        title=title,
        abstract=abstract,
        authors=authors,
        editors=editors,
        journal=journal,
        pub_year=pub_year,
        doi=doi,
        pmid=pmid,
        keywords=deduped_keywords,
        url=url,
        fields=fields,
        warnings=sorted(set(warnings)),
        raw_entry=_bounded_raw({"tags": raw_fields}),
        raw_sha256=sha256_text("\n".join(raw_lines)),
    )


def parse_zotero_bytes(content: bytes) -> LibraryParseResult:
    text, encoding = decode_library_bytes(content)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LibraryFormatError(
            f"invalid Zotero JSON: {exc}", code="invalid_library_file"
        ) from exc
    items: list[Any]
    collections: list[dict[str, Any]] = []
    top_notes: list[dict[str, Any]] = []
    if isinstance(parsed, list):
        items = parsed
    elif isinstance(parsed, Mapping):
        raw_items = parsed.get("items", [])
        if not isinstance(raw_items, list):
            raise LibraryFormatError(
                "Zotero JSON 'items' must be a list", code="invalid_library_file"
            )
        items = raw_items
        raw_collections = parsed.get("collections", [])
        if isinstance(raw_collections, list):
            collections = [
                _bounded_raw({str(k): v for k, v in item.items()})
                for item in raw_collections
                if isinstance(item, Mapping)
            ]
        raw_notes = parsed.get("notes", [])
        if isinstance(raw_notes, list):
            top_notes = [
                _bounded_raw({str(k): v for k, v in item.items()})
                for item in raw_notes
                if isinstance(item, Mapping)
            ]
    else:
        raise LibraryFormatError(
            "Zotero JSON must be an array or an object with items",
            code="invalid_library_file",
        )
    records: list[LibraryRecord] = []
    warnings: list[str] = []
    for index, raw_item in enumerate(items[:MAX_LIBRARY_IMPORT_ENTRIES]):
        if not isinstance(raw_item, Mapping):
            warnings.append(f"zotero_item_not_object:{index}")
            continue
        item_type = str(raw_item.get("itemType") or raw_item.get("item_type") or "journalArticle")
        if item_type.casefold() in {"note", "attachment"}:
            if item_type.casefold() == "note":
                note_text = _clean_multiline(raw_item.get("note") or raw_item.get("title"))
                if note_text:
                    top_notes.append(
                        {
                            "target_kind": "saved_paper",
                            "target_key": str(raw_item.get("parentItem") or ""),
                            "title": None,
                            "body": note_text,
                        }
                    )
            continue
        raw_creators = raw_item.get("creators", [])
        authors: list[str] = []
        editors: list[str] = []
        creator_warnings: list[str] = []
        if isinstance(raw_creators, list):
            for creator in raw_creators:
                if not isinstance(creator, Mapping):
                    creator_warnings.append("malformed_creator")
                    continue
                if creator.get("name"):
                    name = _clean_text(creator.get("name")) or ""
                else:
                    first = _clean_text(creator.get("firstName")) or ""
                    last = _clean_text(creator.get("lastName")) or ""
                    name = " ".join(part for part in (first, last) if part)
                if not name:
                    continue
                creator_type = str(creator.get("creatorType") or "author").casefold()
                if creator_type == "editor":
                    editors.append(name)
                elif creator_type in {"author", "contributor", ""}:
                    authors.append(name)
        authors = normalize_authors(authors)
        editors = normalize_authors(editors)
        extra = _clean_multiline(raw_item.get("extra"))
        pmid = normalize_pmid(raw_item.get("PMID") or raw_item.get("pmid"))
        if pmid is None and extra:
            pmid = normalize_pmid(extra)
        doi = normalize_doi(raw_item.get("DOI") or raw_item.get("doi"))
        raw_tags = raw_item.get("tags", [])
        keywords: list[str] = []
        if isinstance(raw_tags, list):
            for tag in raw_tags:
                tag_value = tag.get("tag") if isinstance(tag, Mapping) else tag
                cleaned = _clean_text(tag_value)
                if cleaned and cleaned not in keywords:
                    keywords.append(cleaned)
        raw_collections = raw_item.get("collections", [])
        item_collections = (
            [str(item) for item in raw_collections if item is not None]
            if isinstance(raw_collections, list)
            else []
        )
        source_key = str(raw_item.get("key") or raw_item.get("id") or f"zotero-{index}")
        title = _clean_text(raw_item.get("title"))
        warnings_for_entry = list(creator_warnings)
        if not title:
            warnings_for_entry.append("missing_title")
        fields: dict[str, Any] = {
            "zotero_item_type": item_type,
            "volume": _clean_text(raw_item.get("volume")),
            "issue": _clean_text(raw_item.get("issue")),
            "pages": _clean_text(raw_item.get("pages")),
            "publisher": _clean_text(raw_item.get("publisher")),
            "ISSN": _clean_text(raw_item.get("ISSN")),
            "ISBN": _clean_text(raw_item.get("ISBN")),
            "language": _clean_text(raw_item.get("language")),
            "extra": extra,
            "journal_abbreviation": _clean_text(raw_item.get("journalAbbreviation")),
            "collections": item_collections,
        }
        fields = {key: value for key, value in fields.items() if value not in (None, "", [])}
        record = LibraryRecord(
            source_index=len(records),
            source_key=source_key,
            entry_type=item_type,
            title=title,
            abstract=_clean_multiline(raw_item.get("abstractNote") or raw_item.get("abstract")),
            authors=authors,
            editors=editors,
            journal=_clean_text(raw_item.get("publicationTitle") or raw_item.get("journal")),
            pub_year=normalize_year(raw_item.get("date") or raw_item.get("year")),
            doi=doi,
            pmid=pmid,
            keywords=keywords,
            url=_clean_text(raw_item.get("url")),
            fields=fields,
            warnings=sorted(set(warnings_for_entry)),
            raw_entry=_bounded_raw({str(k): v for k, v in raw_item.items()}),
            raw_sha256=sha256_json({str(k): v for k, v in raw_item.items() if isinstance(k, str)}),
        )
        records.append(record)
    if not records and not warnings:
        warnings.append("no_entries_found")
    return LibraryParseResult(
        source_format="zotero",
        encoding=encoding,
        records=records,
        collections=collections,
        notes=top_notes,
        warnings=warnings,
    )


def parse_library_bytes(
    content: bytes,
    *,
    format: str = "auto",
    filename: str | None = None,
) -> LibraryParseResult:
    normalized = format.strip().casefold()
    if normalized in {"auto", ""}:
        resolved = detect_library_format(filename, content)
    elif normalized in {"bibtex", "bib"}:
        resolved = "bibtex"
    elif normalized == "ris":
        resolved = "ris"
    elif normalized == "zotero":
        resolved = "zotero"
    else:
        raise LibraryFormatError(
            f"unsupported library format: {format}",
            code="unsupported_library_format",
        )
    if resolved == "bibtex":
        return parse_bibtex_bytes(content)
    if resolved == "ris":
        return parse_ris_bytes(content)
    if resolved == "zotero":
        return parse_zotero_bytes(content)
    raise LibraryFormatError(
        f"unsupported library format: {resolved}", code="unsupported_library_format"
    )


def parse_library_file(path: Path | str, *, format: str = "auto") -> LibraryParseResult:
    file_path = Path(path)
    if not file_path.is_file():
        raise LibraryFormatError(
            f"library import file not found: {file_path}",
            code="invalid_library_file",
        )
    try:
        content = file_path.read_bytes()
    except OSError as exc:
        raise LibraryFormatError(
            f"could not read library import file: {exc}", code="invalid_library_file"
        ) from exc
    return parse_library_bytes(content, format=format, filename=file_path.name)


def _mapping_fields(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    raw = mapping.get("fields")
    return raw if isinstance(raw, Mapping) else {}


def _record_to_mapping(record: LibraryRecord | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(record, LibraryRecord):
        return record.model_dump(mode="json")
    payload = dict(record)
    payload.setdefault("keywords", [])
    payload.setdefault("fields", {})
    payload.setdefault("authors", [])
    payload.setdefault("editors", [])
    return payload


def _field_value(record: Mapping[str, Any], *names: str) -> str | None:
    fields = record.get("fields")
    field_map = fields if isinstance(fields, Mapping) else {}
    for name in names:
        value = record.get(name)
        if value not in (None, "", []):
            if isinstance(value, list):
                return ", ".join(str(item) for item in value)
            return str(value)
        field_map_value = field_map.get(name)
        if field_map_value not in (None, "", []):
            if isinstance(field_map_value, list):
                return ", ".join(str(item) for item in field_map_value)
            return str(field_map_value)
    return None


def render_bibtex(records: Sequence[LibraryRecord | Mapping[str, Any]]) -> str:
    entries: list[str] = []
    for index, record in enumerate(records):
        mapping = _record_to_mapping(record)
        source_key = _clean_text(mapping.get("source_key")) or f"synapse-{index + 1}"
        entry_type = _clean_text(mapping.get("entry_type")) or "article"
        if entry_type.casefold() in {"joure", "journalarticle", "article"}:
            entry_type = "article"
        elif entry_type.casefold() in {"book", "booksection"}:
            entry_type = "book"
        elif entry_type.casefold() in {"conferencepaper", "inproceedings"}:
            entry_type = "inproceedings"
        bib_fields: list[tuple[str, str]] = []
        if mapping.get("title"):
            bib_fields.append(("title", str(mapping["title"])))
        authors = [str(item) for item in mapping.get("authors") or [] if str(item).strip()]
        if authors:
            bib_fields.append(("author", " and ".join(authors)))
        editors = [str(item) for item in mapping.get("editors") or [] if str(item).strip()]
        if editors:
            bib_fields.append(("editor", " and ".join(editors)))
        if mapping.get("journal"):
            bib_fields.append(("journal", str(mapping["journal"])))
        if mapping.get("pub_year") is not None:
            bib_fields.append(("year", str(mapping["pub_year"])))
        for name in ("volume", "issue", "pages", "publisher"):
            value = _field_value(mapping, name)
            if value:
                bib_fields.append(("number" if name == "issue" else name, value))
        if mapping.get("doi"):
            bib_fields.append(("doi", str(mapping["doi"])))
        if mapping.get("pmid"):
            bib_fields.append(("pmid", str(mapping["pmid"])))
        if mapping.get("abstract"):
            bib_fields.append(("abstract", str(mapping["abstract"])))
        keywords = [str(item) for item in mapping.get("keywords") or [] if str(item).strip()]
        if keywords:
            bib_fields.append(("keywords", ", ".join(keywords)))
        if mapping.get("url"):
            bib_fields.append(("url", str(mapping["url"])))
        fields = _mapping_fields(mapping)
        for name in ("issn", "ISSN", "isbn", "ISBN", "language", "note"):
            value = fields.get(name) if isinstance(fields, Mapping) else None
            if value and name not in {"note"}:
                bib_fields.append(
                    (
                        "issn"
                        if name.lower() == "issn"
                        else "isbn"
                        if name.lower() == "isbn"
                        else "language",
                        str(value),
                    )
                )
            elif value and name == "note":
                bib_fields.append(("note", str(value)))
        if "note" not in {name for name, _ in bib_fields} and mapping.get("note"):
            bib_fields.append(("note", str(mapping["note"])))
        lines = [f"@{entry_type}{{{source_key},"]
        for line_index, (name, value) in enumerate(bib_fields):
            suffix = "," if line_index < len(bib_fields) - 1 else ""
            lines.append(f"  {name} = {{{_bibtex_escape(value)}}}{suffix}")
        lines.append("}")
        entries.append("\n".join(lines))
    return "\n\n".join(entries) + ("\n" if entries else "")


def render_ris(records: Sequence[LibraryRecord | Mapping[str, Any]]) -> str:
    lines: list[str] = []
    type_map = {
        "article": "JOUR",
        "journalarticle": "JOUR",
        "joure": "JOUR",
        "book": "BOOK",
        "booksection": "CHAP",
        "inproceedings": "CONF",
        "conferencepaper": "CONF",
        "thesis": "THES",
        "report": "RPRT",
        "webpage": "ELEC",
    }
    for record in records:
        mapping = _record_to_mapping(record)
        entry_type = str(mapping.get("entry_type") or "article").casefold()
        lines.append(f"TY  - {type_map.get(entry_type, 'GEN')}")
        source_key = _clean_text(mapping.get("source_key"))
        if source_key:
            lines.append(f"ID  - {source_key}")
        if mapping.get("title"):
            lines.append(f"TI  - {mapping['title']}")
        for author in mapping.get("authors") or []:
            lines.append(f"AU  - {author}")
        for editor in mapping.get("editors") or []:
            lines.append(f"A2  - {editor}")
        if mapping.get("journal"):
            lines.append(f"JO  - {mapping['journal']}")
        if mapping.get("pub_year") is not None:
            lines.append(f"PY  - {mapping['pub_year']}")
        for name, tag in (
            ("volume", "VL"),
            ("issue", "IS"),
            ("publisher", "PB"),
            ("issn", "SN"),
            ("language", "LA"),
        ):
            value = _field_value(mapping, name)
            if value:
                lines.append(f"{tag}  - {value}")
        pages = _field_value(mapping, "pages")
        if pages:
            parts = pages.split("-", 1)
            lines.append(f"SP  - {parts[0]}")
            if len(parts) > 1:
                lines.append(f"EP  - {parts[1]}")
        if mapping.get("doi"):
            lines.append(f"DO  - {mapping['doi']}")
        if mapping.get("pmid"):
            lines.append(f"PM  - {mapping['pmid']}")
        if mapping.get("abstract"):
            lines.append(f"AB  - {mapping['abstract']}")
        for keyword in mapping.get("keywords") or []:
            lines.append(f"KW  - {keyword}")
        if mapping.get("url"):
            lines.append(f"UR  - {mapping['url']}")
        note = _field_value(mapping, "note")
        if note:
            lines.append(f"N1  - {note}")
        lines.append("ER  - ")
    return "\n".join(lines) + ("\n" if lines else "")


def _split_author_for_zotero(name: str) -> dict[str, str]:
    cleaned = _clean_text(name) or ""
    if " " not in cleaned:
        return {"name": cleaned} if cleaned else {"name": ""}
    first, last = cleaned.rsplit(" ", 1)
    return {"firstName": first, "lastName": last}


def render_zotero(
    records: Sequence[LibraryRecord | Mapping[str, Any]],
    *,
    collections: Sequence[Mapping[str, Any]] = (),
    notes: Sequence[Mapping[str, Any]] = (),
) -> str:
    items: list[dict[str, Any]] = []
    type_map = {
        "article": "journalArticle",
        "journalarticle": "journalArticle",
        "joure": "journalArticle",
        "book": "book",
        "booksection": "bookSection",
        "inproceedings": "conferencePaper",
        "conferencepaper": "conferencePaper",
        "thesis": "thesis",
        "report": "report",
        "webpage": "webpage",
    }
    for record in records:
        mapping = _record_to_mapping(record)
        fields = _mapping_fields(mapping)
        item_type = str(
            fields.get("zotero_item_type")
            or type_map.get(
                str(mapping.get("entry_type") or "article").casefold(), "journalArticle"
            )
        )
        creators: list[dict[str, Any]] = [
            {**_split_author_for_zotero(str(author)), "creatorType": "author"}
            for author in mapping.get("authors") or []
        ]
        creators.extend(
            {**_split_author_for_zotero(str(editor)), "creatorType": "editor"}
            for editor in mapping.get("editors") or []
        )
        extra = _clean_multiline(fields.get("extra")) or ""
        if mapping.get("pmid") and "pmid" not in extra.casefold():
            extra = f"{extra}\nPMID: {mapping['pmid']}".strip()
        item: dict[str, Any] = {
            "key": str(mapping.get("source_key") or ""),
            "itemType": item_type,
            "title": mapping.get("title") or "",
            "creators": creators,
        }
        if mapping.get("pub_year") is not None:
            item["date"] = str(mapping["pub_year"])
        if mapping.get("journal"):
            item["publicationTitle"] = mapping["journal"]
        for source_name, target_name in (
            ("volume", "volume"),
            ("issue", "issue"),
            ("pages", "pages"),
            ("publisher", "publisher"),
            ("ISSN", "ISSN"),
            ("ISBN", "ISBN"),
            ("language", "language"),
            ("journal_abbreviation", "journalAbbreviation"),
        ):
            value = fields.get(source_name)
            if value:
                item[target_name] = value
        if mapping.get("doi"):
            item["DOI"] = mapping["doi"]
        if mapping.get("pmid"):
            item["PMID"] = mapping["pmid"]
        if mapping.get("url"):
            item["url"] = mapping["url"]
        if mapping.get("abstract"):
            item["abstractNote"] = mapping["abstract"]
        if extra:
            item["extra"] = extra
        keywords = [str(item_keyword) for item_keyword in mapping.get("keywords") or []]
        if keywords:
            item["tags"] = [{"tag": keyword} for keyword in keywords]
        item_collections = fields.get("collections")
        if isinstance(item_collections, list) and item_collections:
            item["collections"] = [str(name) for name in item_collections]
        items.append(item)
    envelope = {
        "schema_version": LIBRARY_CONNector_SCHEMA_VERSION,
        "collections": [dict(item) for item in collections],
        "items": items,
        "notes": [dict(item) for item in notes],
    }
    return json.dumps(envelope, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def render_sidecar(
    *,
    format: str,
    collections: Sequence[Mapping[str, Any]],
    notes: Sequence[Mapping[str, Any]],
) -> str:
    payload = {
        "schema_version": LIBRARY_SIDECAR_SCHEMA_VERSION,
        "source_format": format,
        "collections": [dict(item) for item in collections],
        "notes": [dict(item) for item in notes],
    }
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def sidecar_path_for(output_path: Path | str) -> Path:
    path = Path(output_path)
    return path.with_name(f"{path.stem}.synapse.json")


def parse_sidecar_bytes(content: bytes) -> dict[str, Any]:
    text, _ = decode_library_bytes(content)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LibraryFormatError(
            f"invalid library sidecar JSON: {exc}", code="invalid_library_file"
        ) from exc
    if not isinstance(parsed, Mapping):
        raise LibraryFormatError(
            "library sidecar must be a JSON object", code="invalid_library_file"
        )
    if parsed.get("schema_version") != LIBRARY_SIDECAR_SCHEMA_VERSION:
        raise LibraryFormatError(
            f"unsupported library sidecar schema: {parsed.get('schema_version')!r}",
            code="invalid_library_file",
        )
    return dict(parsed)


def canonical_record_hash(record: LibraryRecord | Mapping[str, Any]) -> str:
    mapping = _record_to_mapping(record)
    mapping.pop("source_index", None)
    mapping.pop("raw_entry", None)
    mapping.pop("warnings", None)
    return sha256_json(mapping)


__all__ = [
    "LIBRARY_CONNector_SCHEMA_VERSION",
    "LIBRARY_CONNECTOR_PARSER_VERSION",
    "LIBRARY_SIDECAR_SCHEMA_VERSION",
    "MAX_LIBRARY_IMPORT_BYTES",
    "MAX_LIBRARY_IMPORT_ENTRIES",
    "LibraryFormat",
    "LibraryFormatError",
    "LibraryParseResult",
    "LibraryRecord",
    "canonical_record_hash",
    "decode_library_bytes",
    "detect_library_format",
    "normalize_author_name",
    "normalize_authors",
    "normalize_doi",
    "normalize_pmid",
    "normalize_year",
    "parse_bibtex_bytes",
    "parse_library_bytes",
    "parse_library_file",
    "parse_ris_bytes",
    "parse_sidecar_bytes",
    "parse_zotero_bytes",
    "render_bibtex",
    "render_ris",
    "render_sidecar",
    "render_zotero",
    "sidecar_path_for",
]
