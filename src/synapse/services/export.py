"""Safe versioned workspace, library, and run export/import services."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import stat
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from synapse import __version__
from synapse.core.audit import REDACTED_VALUE, canonical_json, sanitize_config, sha256_bytes
from synapse.db import models as _models  # noqa: F401 - register ORM metadata
from synapse.db.base import Base
from synapse.db.engine import session_scope
from synapse.db.migrations import PROJECT_ROOT

EXPORT_SCHEMA_VERSION: Literal["synapse-export-v1"] = "synapse-export-v1"
EXPORT_RESULT_SCHEMA_VERSION: Literal["export-result-v1"] = "export-result-v1"
IMPORT_RESULT_SCHEMA_VERSION: Literal["import-result-v1"] = "import-result-v1"

MAX_ARCHIVE_ENTRIES = 1000
MAX_ARCHIVE_BYTES = 500 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024
MAX_COMPRESSION_RATIO = 200

ExportKind = Literal["workspace", "library", "run"]

_SECRET_KEY_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "token",
        "access_token",
        "refresh_token",
        "auth_token",
        "secret",
        "client_secret",
        "password",
        "passwd",
        "authorization",
        "credential",
        "credentials",
        "private_key",
    }
)
_SECRET_SUFFIXES = ("_api_key", "_secret", "_password", "_passwd", "_token", "_credential")
_VOLATILE_CONFIG_KEYS = frozenset(
    {
        "output_dir",
        "domain_profile_file",
        "upload_dir",
        "report_dir",
        "raw_cache_dir",
        "file_path",
    }
)
_PATH_COLUMNS = frozenset(
    {
        "audit_bundle_path",
        "report_json_path",
        "report_markdown_path",
        "file_path",
    }
)
_SECRET_TEXT_RE = re.compile(
    r"(?i)(authorization|api[_-]?key|access[_-]?token|refresh[_-]?token|secret|password)"
    r"(\s*[:=]\s*)([^\s&\"']+)"
)
_BEARER_RE = re.compile(r"(?i)(Bearer)\s+[A-Za-z0-9._~+/=-]+")

_TABLE_ORDER: tuple[str, ...] = (
    "entities",
    "entity_aliases",
    "papers",
    "paper_bibliographic_metadata",
    "study_metadata_records",
    "study_metadata_fields",
    "study_metadata_evidence",
    "evidence_quality_assessments",
    "conflict_severity_assessments",
    "falsification_summaries",
    "ontology_terms",
    "ontology_aliases",
    "ontology_mappings",
    "document_sections",
    "document_chunks",
    "document_references",
    "document_concepts",
    "document_claims",
    "claim_evidence",
    "claim_extraction_cache",
    "paper_embeddings",
    "text_embeddings",
    "local_runs",
    "runs",
    "run_papers",
    "run_bridges",
    "bridge_paths",
    "hypotheses",
    "citation_edges",
    "discovery_paths",
    "similar_work_candidates",
    "ingestion_jobs",
    "collections",
    "library_import_jobs",
    "saved_papers",
    "collection_papers",
    "tags",
    "saved_paper_tags",
    "collection_tags",
    "ledger_claims",
    "ledger_claim_evidence",
    "ledger_claim_links",
    "ledger_claim_status_events",
    "notes",
    "collection_runs",
    "collection_local_runs",
    "library_import_entries",
    "alert_baselines",
    "alert_comparisons",
    "alert_records",
    "http_cache",
    "llm_calls",
)
_ALLOWED_TABLES = frozenset(_TABLE_ORDER) - {"llm_calls"}
_LIBRARY_TABLES = (
    "collections",
    "saved_papers",
    "collection_papers",
    "tags",
    "saved_paper_tags",
    "collection_tags",
    "ledger_claims",
    "ledger_claim_evidence",
    "ledger_claim_links",
    "ledger_claim_status_events",
    "notes",
    "collection_runs",
    "collection_local_runs",
    "library_import_jobs",
    "library_import_entries",
    "alert_baselines",
    "alert_comparisons",
    "alert_records",
)
_RUN_CHILD_TABLES = (
    "run_papers",
    "run_bridges",
    "bridge_paths",
    "hypotheses",
    "citation_edges",
    "discovery_paths",
    "similar_work_candidates",
)
_DOCUMENT_CHILD_FILTER_COLUMNS: dict[str, str] = {
    "document_sections": "document_id",
    "document_chunks": "document_id",
    "document_references": "document_id",
    "document_concepts": "document_id",
    "document_claims": "document_id",
    "claim_evidence": "document_id",
    "claim_extraction_cache": "paper_id",
    "paper_embeddings": "paper_id",
}
_DOCUMENT_CHILD_TABLES = tuple(_DOCUMENT_CHILD_FILTER_COLUMNS)
_MODEL_BY_TABLE: dict[str, type[Any]] = {
    mapper.class_.__tablename__: mapper.class_ for mapper in Base.registry.mappers
}


class ExportError(Exception):
    """Structured export/import validation failure."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "export_invalid",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExportRedactionPolicy(_StrictModel):
    secret_values_redacted: bool = True
    raw_llm_calls_excluded: bool = True
    raw_http_cache_included: bool = False
    machine_paths_removed: bool = True
    redacted_value_count: int = Field(default=0, ge=0)
    excluded_tables: list[str] = Field(default_factory=lambda: ["llm_calls"])


class ExportFileEntry(_StrictModel):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(ge=0)


class ExportArtifactEntry(_StrictModel):
    role: str = Field(min_length=1)
    archive_path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(ge=0)


class ExportManifest(_StrictModel):
    schema_version: Literal["synapse-export-v1"] = EXPORT_SCHEMA_VERSION
    export_kind: ExportKind
    package_version: str
    db_schema_revision: str
    exported_at: str
    selection: dict[str, Any] = Field(default_factory=dict)
    counts: dict[str, int] = Field(default_factory=dict)
    redaction: ExportRedactionPolicy
    files: list[ExportFileEntry] = Field(default_factory=list)
    artifacts: list[ExportArtifactEntry] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ExportResult(_StrictModel):
    schema_version: Literal["export-result-v1"] = EXPORT_RESULT_SCHEMA_VERSION
    output_path: str
    export_kind: ExportKind
    manifest: ExportManifest


class ImportResult(_StrictModel):
    schema_version: Literal["import-result-v1"] = IMPORT_RESULT_SCHEMA_VERSION
    source_path: str
    export_kind: ExportKind
    dry_run: bool = False
    imported_counts: dict[str, int] = Field(default_factory=dict)
    total_rows: int = 0
    artifacts: list[str] = Field(default_factory=list)


def _is_secret_key(name: str) -> bool:
    normalized = name.strip().casefold()
    return normalized in _SECRET_KEY_NAMES or normalized.endswith(_SECRET_SUFFIXES)


def _is_volatile_key(name: str) -> bool:
    normalized = name.strip().casefold()
    return normalized in _VOLATILE_CONFIG_KEYS or normalized.endswith("_dir")


def _redact_value(value: Any, stats: dict[str, int]) -> Any:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            if _is_secret_key(key):
                stats["redacted"] += 1
                sanitized[key] = REDACTED_VALUE
            elif _is_volatile_key(key):
                continue
            else:
                sanitized[key] = _redact_value(item, stats)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, stats) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_redact_value(item, stats) for item in value), key=canonical_json)
    if isinstance(value, Path):
        return value.name
    return value


def _redact_url(value: str, stats: dict[str, int]) -> str:
    try:
        parsed = urlsplit(value)
    except ValueError:
        return value
    query = parse_qsl(parsed.query, keep_blank_values=True)
    changed = False
    redacted_query: list[tuple[str, str]] = []
    for key, item in query:
        if _is_secret_key(key):
            redacted_query.append((key, REDACTED_VALUE))
            stats["redacted"] += 1
            changed = True
        else:
            redacted_query.append((key, item))
    if not changed:
        return value
    return urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, urlencode(redacted_query), parsed.fragment)
    )


def _redact_text(value: str, stats: dict[str, int]) -> str:
    updated = _SECRET_TEXT_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED_VALUE}", value)
    if updated != value:
        stats["redacted"] += 1
        value = updated
    updated = _BEARER_RE.sub(lambda m: f"{m.group(1)} {REDACTED_VALUE}", value)
    if updated != value:
        stats["redacted"] += 1
    return updated


def _redact_http_body(body: bytes, content_type: str | None, stats: dict[str, int]) -> bytes:
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        return body
    parsed: Any | None = None
    if content_type and "json" in content_type.casefold() or text.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
    if parsed is not None:
        redacted = _redact_value(parsed, stats)
        return json.dumps(redacted, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _redact_text(text, stats).encode("utf-8")


def _schema_revision(session: Session) -> str:
    from sqlalchemy import text

    try:
        revision = session.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
    except Exception as exc:  # pragma: no cover - defensive for unmigrated DBs
        raise ExportError("database has not been migrated", code="export_invalid") from exc
    return str(revision)


def _sort_key_for_row(model: type[Any], row: Any) -> tuple[Any, ...]:
    values: list[Any] = []
    for column in model.__table__.primary_key.columns:
        value = getattr(row, column.name)
        values.append(canonical_json(value) if value is not None else "")
    return tuple(values)


def _fetch(
    session: Session,
    table: str,
    *,
    where: Any | None = None,
) -> list[Any]:
    model = _MODEL_BY_TABLE[table]
    stmt = select(model)
    if where is not None:
        stmt = stmt.where(where)
    rows = list(session.scalars(stmt))
    rows.sort(key=lambda row: _sort_key_for_row(model, row))
    return rows


def _serialize_row(
    table: str,
    row: Any,
    stats: dict[str, int],
    *,
    include_raw_cache: bool,
) -> dict[str, Any]:
    model = _MODEL_BY_TABLE[table]
    result: dict[str, Any] = {}
    for column in model.__table__.columns:
        value = getattr(row, column.name)
        if value is None:
            result[column.name] = None
            continue
        if isinstance(value, datetime):
            result[column.name] = value.astimezone(UTC).isoformat()
            continue
        if isinstance(value, bytes):
            body = value
            if table == "http_cache" and include_raw_cache:
                body = _redact_http_body(body, getattr(row, "content_type", None), stats)
            result[column.name] = base64.b64encode(body).decode("ascii")
            continue
        if hasattr(value, "value") and isinstance(value.value, str):
            result[column.name] = value.value
            continue
        if table == "http_cache" and column.name == "url" and isinstance(value, str):
            result[column.name] = _redact_url(value, stats)
            continue
        if isinstance(value, (dict, list, tuple, set, frozenset)):
            result[column.name] = _redact_value(value, stats)
            continue
        result[column.name] = value
    return result


def _serialize_rows(
    table: str,
    rows: Sequence[Any],
    stats: dict[str, int],
    *,
    include_raw_cache: bool,
) -> list[dict[str, Any]]:
    return [_serialize_row(table, row, stats, include_raw_cache=include_raw_cache) for row in rows]


def _included_papers(
    session: Session,
    records: dict[str, list[dict[str, Any]]],
    stats: dict[str, int],
) -> None:
    paper_ids: set[int] = set()
    for saved in records.get("saved_papers", []):
        if saved.get("paper_id") is not None:
            paper_ids.add(int(saved["paper_id"]))
    for local in records.get("local_runs", []):
        for raw_id in local.get("document_ids") or []:
            paper_ids.add(int(raw_id))
    if not paper_ids:
        return
    rows = _fetch(session, "papers", where=_models.Paper.id.in_(sorted(paper_ids)))
    if rows:
        records["papers"] = _serialize_rows("papers", rows, stats, include_raw_cache=False)


def _include_entities_for_runs(
    session: Session,
    records: dict[str, list[dict[str, Any]]],
    stats: dict[str, int],
) -> None:
    entity_ids: set[str] = set()
    for run in records.get("runs", []):
        for key in ("entity_a_id", "entity_c_id"):
            if run.get(key):
                entity_ids.add(str(run[key]))
    for bridge in records.get("run_bridges", []):
        if bridge.get("entity_id"):
            entity_ids.add(str(bridge["entity_id"]))
    if not entity_ids:
        return
    rows = _fetch(session, "entities", where=_models.Entity.entity_id.in_(sorted(entity_ids)))
    if rows:
        records["entities"] = _serialize_rows("entities", rows, stats, include_raw_cache=False)
    aliases = _fetch(
        session,
        "entity_aliases",
        where=_models.EntityAlias.entity_id.in_(sorted(entity_ids)),
    )
    if aliases:
        records["entity_aliases"] = _serialize_rows(
            "entity_aliases", aliases, stats, include_raw_cache=False
        )


def _merge_table_rows(
    records: dict[str, list[dict[str, Any]]],
    table: str,
    rows: Sequence[dict[str, Any]],
) -> None:
    if not rows:
        return
    model = _MODEL_BY_TABLE[table]
    pk_columns = [column.name for column in model.__table__.primary_key.columns]
    existing = records.get(table, [])
    seen = {tuple(_canonical_pk_part(row.get(name)) for name in pk_columns) for row in existing}
    merged = list(existing)
    for row in rows:
        key = tuple(_canonical_pk_part(row.get(name)) for name in pk_columns)
        if key not in seen:
            seen.add(key)
            merged.append(row)
    records[table] = merged


def _include_document_children(
    session: Session,
    records: dict[str, list[dict[str, Any]]],
    paper_ids: set[int],
    stats: dict[str, int],
) -> set[int]:
    if not paper_ids:
        return set()
    sorted_ids = sorted(paper_ids)
    resolved_ids: set[int] = set()
    for table in _DOCUMENT_CHILD_TABLES:
        model = _MODEL_BY_TABLE[table]
        filter_column = getattr(model, _DOCUMENT_CHILD_FILTER_COLUMNS[table])
        rows = _fetch(session, table, where=filter_column.in_(sorted_ids))
        if table == "document_references":
            for row in rows:
                if row.resolved_document_id is not None:
                    resolved_ids.add(int(row.resolved_document_id))
        if rows:
            _merge_table_rows(
                records,
                table,
                _serialize_rows(table, rows, stats, include_raw_cache=False),
            )
    jobs = _fetch(
        session,
        "ingestion_jobs",
        where=_models.IngestionJob.document_id.in_(sorted_ids),
    )
    if jobs:
        _merge_table_rows(
            records,
            "ingestion_jobs",
            _serialize_rows("ingestion_jobs", jobs, stats, include_raw_cache=False),
        )
    return resolved_ids


def _include_run_details(
    session: Session,
    records: dict[str, list[dict[str, Any]]],
    stats: dict[str, int],
) -> None:
    run_ids = [str(run["id"]) for run in records.get("runs", [])]
    if not run_ids:
        return
    for table in _RUN_CHILD_TABLES:
        model = _MODEL_BY_TABLE[table]
        rows = _fetch(session, table, where=model.run_id.in_(run_ids))
        if rows:
            records[table] = _serialize_rows(table, rows, stats, include_raw_cache=False)
    paper_ids: set[int] = set()
    for run_paper in records.get("run_papers", []):
        if run_paper.get("paper_id") is not None:
            paper_ids.add(int(run_paper["paper_id"]))
    if paper_ids:
        existing = {int(paper["id"]) for paper in records.get("papers", [])}
        new_ids = sorted(paper_ids - existing)
        rows = _fetch(session, "papers", where=_models.Paper.id.in_(new_ids)) if new_ids else []
        if rows:
            serialized = _serialize_rows("papers", rows, stats, include_raw_cache=False)
            records.setdefault("papers", []).extend(serialized)
            records["papers"].sort(key=lambda item: item["id"])


def _include_local_run_documents(
    session: Session,
    records: dict[str, list[dict[str, Any]]],
    stats: dict[str, int],
) -> None:
    paper_ids: set[int] = set()
    for local in records.get("local_runs", []):
        for raw_id in local.get("document_ids") or []:
            paper_ids.add(int(raw_id))
    if not paper_ids:
        return
    existing_papers = {int(paper["id"]) for paper in records.get("papers", [])}
    rows = _fetch(session, "papers", where=_models.Paper.id.in_(sorted(paper_ids)))
    if rows:
        serialized = [
            item
            for item in _serialize_rows("papers", rows, stats, include_raw_cache=False)
            if int(item["id"]) not in existing_papers
        ]
        records.setdefault("papers", []).extend(serialized)
        records["papers"].sort(key=lambda item: item["id"])
    resolved = _include_document_children(session, records, paper_ids, stats)
    if resolved:
        extra = resolved - paper_ids
        if extra:
            extra_rows = _fetch(session, "papers", where=_models.Paper.id.in_(sorted(extra)))
            if extra_rows:
                serialized = [
                    item
                    for item in _serialize_rows(
                        "papers", extra_rows, stats, include_raw_cache=False
                    )
                    if int(item["id"]) not in {int(p["id"]) for p in records.get("papers", [])}
                ]
                records.setdefault("papers", []).extend(serialized)
                records["papers"].sort(key=lambda item: item["id"])
            _include_document_children(session, records, extra, stats)


def _include_study_metadata(
    session: Session,
    records: dict[str, list[dict[str, Any]]],
    stats: dict[str, int],
) -> None:
    paper_ids = sorted(
        {int(paper["id"]) for paper in records.get("papers", []) if paper.get("id") is not None}
    )
    if not paper_ids:
        return
    record_rows = _fetch(
        session,
        "study_metadata_records",
        where=_models.StudyMetadataRecord.paper_id.in_(paper_ids),
    )
    if not record_rows:
        return
    records["study_metadata_records"] = _serialize_rows(
        "study_metadata_records", record_rows, stats, include_raw_cache=False
    )
    record_ids = sorted(str(row.id) for row in record_rows)
    field_rows = _fetch(
        session,
        "study_metadata_fields",
        where=_models.StudyMetadataField.record_id.in_(record_ids),
    )
    if field_rows:
        records["study_metadata_fields"] = _serialize_rows(
            "study_metadata_fields", field_rows, stats, include_raw_cache=False
        )
        field_ids = sorted(str(row.id) for row in field_rows)
        evidence_rows = _fetch(
            session,
            "study_metadata_evidence",
            where=_models.StudyMetadataEvidence.field_id.in_(field_ids),
        )
        if evidence_rows:
            records["study_metadata_evidence"] = _serialize_rows(
                "study_metadata_evidence", evidence_rows, stats, include_raw_cache=False
            )


def _include_calibration_tables(
    session: Session,
    records: dict[str, list[dict[str, Any]]],
    stats: dict[str, int],
) -> None:
    paper_ids = sorted(
        {int(paper["id"]) for paper in records.get("papers", []) if paper.get("id") is not None}
    )
    if paper_ids:
        quality_rows = _fetch(
            session,
            "evidence_quality_assessments",
            where=_models.EvidenceQualityAssessment.paper_id.in_(paper_ids),
        )
        if quality_rows:
            records["evidence_quality_assessments"] = _serialize_rows(
                "evidence_quality_assessments", quality_rows, stats, include_raw_cache=False
            )
    for table in ("conflict_severity_assessments", "falsification_summaries"):
        rows = _fetch(session, table)
        if rows:
            records[table] = _serialize_rows(table, rows, stats, include_raw_cache=False)


def _include_ontology_tables(
    session: Session,
    records: dict[str, list[dict[str, Any]]],
    stats: dict[str, int],
) -> None:
    term_rows = _fetch(session, "ontology_terms")
    if term_rows:
        records["ontology_terms"] = _serialize_rows(
            "ontology_terms", term_rows, stats, include_raw_cache=False
        )
        alias_rows = _fetch(session, "ontology_aliases")
        if alias_rows:
            records["ontology_aliases"] = _serialize_rows(
                "ontology_aliases", alias_rows, stats, include_raw_cache=False
            )
    paper_ids = sorted(
        {int(paper["id"]) for paper in records.get("papers", []) if paper.get("id") is not None}
    )
    mapping_rows = _fetch(
        session,
        "ontology_mappings",
        where=(
            _models.OntologyMapping.paper_id.in_(paper_ids)
            | _models.OntologyMapping.paper_id.is_(None)
            if paper_ids
            else _models.OntologyMapping.paper_id.is_(None)
        ),
    )
    if mapping_rows:
        records["ontology_mappings"] = _serialize_rows(
            "ontology_mappings", mapping_rows, stats, include_raw_cache=False
        )


def _include_http_cache(
    session: Session,
    records: dict[str, list[dict[str, Any]]],
    stats: dict[str, int],
) -> None:
    rows = _fetch(session, "http_cache")
    if rows:
        records["http_cache"] = _serialize_rows("http_cache", rows, stats, include_raw_cache=True)


def _collect_artifacts(
    records: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    base_dir: Path | None,
) -> tuple[dict[str, bytes], list[ExportArtifactEntry], list[str]]:
    artifact_data: dict[str, bytes] = {}
    entries: list[ExportArtifactEntry] = []
    warnings: list[str] = []
    candidates: list[tuple[str, str]] = []
    for run in records.get("runs", []):
        path = run.get("audit_bundle_path")
        if isinstance(path, str) and path:
            candidates.append(("audit_bundle", path))
    for local in records.get("local_runs", []):
        for role, key in (
            ("audit_bundle", "audit_bundle_path"),
            ("local_report_json", "report_json_path"),
            ("local_report_markdown", "report_markdown_path"),
        ):
            path = local.get(key)
            if isinstance(path, str) and path:
                candidates.append((role, path))
    seen: set[str] = set()
    for role, stored_name in candidates:
        resolved = Path(stored_name)
        if not resolved.is_absolute() and base_dir is not None:
            resolved = base_dir / resolved
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        try:
            if not resolved.is_file():
                warnings.append(f"artifact_missing:{role}:{Path(stored_name).name}")
                continue
            data = resolved.read_bytes()
        except OSError as exc:
            warnings.append(f"artifact_unreadable:{role}:{type(exc).__name__}")
            continue
        filename = resolved.name or "artifact"
        archive_path = f"artifacts/{role}/{filename}"
        suffix = 1
        while archive_path in artifact_data:
            archive_path = f"artifacts/{role}/{suffix}-{filename}"
            suffix += 1
        artifact_data[archive_path] = data
        entries.append(
            ExportArtifactEntry(
                role=role,
                archive_path=archive_path,
                sha256=sha256_bytes(data),
                bytes=len(data),
            )
        )
    entries.sort(key=lambda entry: entry.archive_path)
    return artifact_data, entries, warnings


def _write_archive(
    output_path: Path,
    manifest: ExportManifest,
    records_bytes: bytes,
    artifacts: Mapping[str, bytes],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with zipfile.ZipFile(temp_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            entries: list[tuple[str, bytes]] = [
                ("data/records.json", records_bytes),
                *sorted(artifacts.items()),
            ]
            manifest_bytes = (
                json.dumps(
                    manifest.model_dump(mode="json"),
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=False,
                )
                + "\n"
            ).encode("utf-8")
            all_entries = [("manifest.json", manifest_bytes), *entries]
            for name, data in all_entries:
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = (stat.S_IFREG | 0o600) << 16
                archive.writestr(info, data)
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, output_path)
        os.chmod(output_path, 0o600)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _payload_digest(
    *,
    export_kind: str,
    selection: Mapping[str, Any],
    counts: Mapping[str, int],
    redaction: ExportRedactionPolicy,
    files: Sequence[ExportFileEntry],
    artifacts: Sequence[ExportArtifactEntry],
    warnings: Sequence[str],
    db_schema_revision: str,
    package_version: str,
) -> str:
    payload = {
        "export_kind": export_kind,
        "selection": dict(selection),
        "counts": dict(counts),
        "redaction": redaction.model_dump(mode="json"),
        "files": [item.model_dump(mode="json") for item in files],
        "artifacts": [item.model_dump(mode="json") for item in artifacts],
        "warnings": list(warnings),
        "db_schema_revision": db_schema_revision,
        "package_version": package_version,
    }
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def _build_export(
    engine: Engine,
    *,
    export_kind: ExportKind,
    output_path: Path,
    records: dict[str, list[dict[str, Any]]],
    selection: Mapping[str, Any],
    stats: dict[str, int],
    include_artifacts: bool,
    include_raw_cache: bool,
    base_dir: Path | None,
) -> ExportResult:
    records = {table: rows for table, rows in records.items() if rows}
    for table in records:
        if table not in _ALLOWED_TABLES:
            raise ExportError(f"unsupported export table: {table}", code="export_invalid")
    warnings: list[str] = []
    if include_artifacts:
        artifact_data, artifact_entries, artifact_warnings = _collect_artifacts(
            records, base_dir=base_dir
        )
        warnings.extend(artifact_warnings)
    else:
        artifact_data, artifact_entries = {}, []
    safe_records: dict[str, list[dict[str, Any]]] = {}
    for table, rows in records.items():
        safe_rows: list[dict[str, Any]] = []
        for row in rows:
            copied = dict(row)
            for key in _PATH_COLUMNS:
                if key in copied and isinstance(copied[key], str):
                    copied[key] = Path(copied[key]).name if copied[key] else copied[key]
            safe_rows.append(copied)
        safe_records[table] = safe_rows
    records = safe_records
    records_bytes = (
        json.dumps(records, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    ).encode("utf-8")
    files: list[ExportFileEntry] = [
        ExportFileEntry(
            path="data/records.json",
            sha256=sha256_bytes(records_bytes),
            bytes=len(records_bytes),
        )
    ]
    for archive_path in sorted(artifact_data):
        data = artifact_data[archive_path]
        files.append(
            ExportFileEntry(
                path=archive_path,
                sha256=sha256_bytes(data),
                bytes=len(data),
            )
        )
    files.sort(key=lambda item: item.path)
    counts = {table: len(rows) for table, rows in sorted(records.items())}
    redaction = ExportRedactionPolicy(
        raw_http_cache_included=include_raw_cache,
        redacted_value_count=stats.get("redacted", 0),
        excluded_tables=["llm_calls"],
    )
    with session_scope(engine) as session:
        revision = _schema_revision(session)
    payload_sha = _payload_digest(
        export_kind=export_kind,
        selection=selection,
        counts=counts,
        redaction=redaction,
        files=files,
        artifacts=artifact_entries,
        warnings=warnings,
        db_schema_revision=revision,
        package_version=__version__,
    )
    manifest = ExportManifest(
        export_kind=export_kind,
        package_version=__version__,
        db_schema_revision=revision,
        exported_at=datetime.now(UTC).isoformat(),
        selection=dict(selection),
        counts=counts,
        redaction=redaction,
        files=files,
        artifacts=artifact_entries,
        warnings=warnings,
        payload_sha256=payload_sha,
    )
    _write_archive(output_path, manifest, records_bytes, artifact_data)
    return ExportResult(
        output_path=str(output_path),
        export_kind=export_kind,
        manifest=manifest,
    )


def _include_ledger_dependencies(
    session: Session,
    records: dict[str, list[dict[str, Any]]],
    stats: dict[str, int],
) -> None:
    if not any(
        records.get(table)
        for table in (
            "ledger_claims",
            "ledger_claim_evidence",
            "ledger_claim_links",
            "ledger_claim_status_events",
        )
    ):
        return
    doc_claim_ids = {
        int(row["document_claim_id"])
        for row in records.get("ledger_claim_evidence", [])
        if row.get("document_claim_id") is not None
    }
    span_ids = {
        int(row["claim_evidence_id"])
        for row in records.get("ledger_claim_evidence", [])
        if row.get("claim_evidence_id") is not None
    }
    paper_ids: set[int] = {
        int(row["paper_id"])
        for row in records.get("ledger_claim_links", [])
        if row.get("paper_id") is not None
    }
    if doc_claim_ids:
        doc_claims = _fetch(
            session,
            "document_claims",
            where=_models.DocumentClaim.id.in_(sorted(doc_claim_ids)),
        )
        if doc_claims:
            _merge_table_rows(
                records,
                "document_claims",
                _serialize_rows("document_claims", doc_claims, stats, include_raw_cache=False),
            )
            paper_ids.update(int(row.document_id) for row in doc_claims)
    if span_ids:
        spans = _fetch(
            session,
            "claim_evidence",
            where=_models.ClaimEvidence.id.in_(sorted(span_ids)),
        )
        if spans:
            _merge_table_rows(
                records,
                "claim_evidence",
                _serialize_rows("claim_evidence", spans, stats, include_raw_cache=False),
            )
            paper_ids.update(int(row.document_id) for row in spans)
    existing_paper_ids = {int(row["id"]) for row in records.get("papers", [])}
    new_paper_ids = sorted(paper_ids - existing_paper_ids)
    if new_paper_ids:
        papers = _fetch(session, "papers", where=_models.Paper.id.in_(new_paper_ids))
        if papers:
            _merge_table_rows(
                records,
                "papers",
                _serialize_rows("papers", papers, stats, include_raw_cache=False),
            )
    hypothesis_ids = {
        str(row["hypothesis_id"])
        for row in records.get("ledger_claim_links", [])
        if row.get("hypothesis_id") is not None
    }
    if hypothesis_ids:
        hypotheses = _fetch(
            session,
            "hypotheses",
            where=_models.Hypothesis.id.in_(sorted(hypothesis_ids)),
        )
        if hypotheses:
            _merge_table_rows(
                records,
                "hypotheses",
                _serialize_rows("hypotheses", hypotheses, stats, include_raw_cache=False),
            )


def _include_connector_dependencies(
    session: Session,
    records: dict[str, list[dict[str, Any]]],
    stats: dict[str, int],
) -> None:
    paper_ids: set[int] = {
        int(paper["id"]) for paper in records.get("papers", []) if paper.get("id") is not None
    }
    for entry in records.get("library_import_entries", []):
        if entry.get("paper_id") is not None:
            paper_ids.add(int(entry["paper_id"]))
    existing_papers = {int(paper["id"]) for paper in records.get("papers", [])}
    missing_papers = sorted(paper_ids - existing_papers)
    if missing_papers:
        rows = _fetch(session, "papers", where=_models.Paper.id.in_(missing_papers))
        if rows:
            serialized = _serialize_rows("papers", rows, stats, include_raw_cache=False)
            records.setdefault("papers", []).extend(serialized)
            records["papers"].sort(key=lambda item: int(item["id"]))
    if paper_ids:
        metadata = _fetch(
            session,
            "paper_bibliographic_metadata",
            where=_models.PaperBibliographicMetadata.paper_id.in_(sorted(paper_ids)),
        )
        if metadata:
            records["paper_bibliographic_metadata"] = _serialize_rows(
                "paper_bibliographic_metadata",
                metadata,
                stats,
                include_raw_cache=False,
            )


def _collect_library(
    session: Session,
    stats: dict[str, int],
    *,
    include_run_metadata: bool,
    include_raw_cache: bool,
) -> dict[str, list[dict[str, Any]]]:
    records: dict[str, list[dict[str, Any]]] = {}
    for table in _LIBRARY_TABLES:
        rows = _fetch(session, table)
        if rows:
            records[table] = _serialize_rows(table, rows, stats, include_raw_cache=False)
    _included_papers(session, records, stats)
    _include_connector_dependencies(session, records, stats)
    _include_ledger_dependencies(session, records, stats)

    run_ids = sorted(
        {
            str(run_id)
            for run_id in [
                *(link["run_id"] for link in records.get("collection_runs", [])),
                *(note["run_id"] for note in records.get("notes", []) if note.get("run_id")),
                *(
                    link["run_id"]
                    for link in records.get("ledger_claim_links", [])
                    if link.get("run_id")
                ),
                *(
                    hypothesis["run_id"]
                    for hypothesis in records.get("hypotheses", [])
                    if hypothesis.get("run_id")
                ),
            ]
        }
    )
    if run_ids:
        rows = _fetch(session, "runs", where=_models.Run.id.in_(run_ids))
        if rows:
            records["runs"] = _serialize_rows("runs", rows, stats, include_raw_cache=False)
    local_run_ids = sorted(
        {
            str(run_id)
            for run_id in [
                *(link["local_run_id"] for link in records.get("collection_local_runs", [])),
                *(
                    note["local_run_id"]
                    for note in records.get("notes", [])
                    if note.get("local_run_id")
                ),
                *(
                    link["local_run_id"]
                    for link in records.get("ledger_claim_links", [])
                    if link.get("local_run_id")
                ),
            ]
        }
    )
    if local_run_ids:
        rows = _fetch(session, "local_runs", where=_models.LocalRun.id.in_(local_run_ids))
        if rows:
            records["local_runs"] = _serialize_rows(
                "local_runs", rows, stats, include_raw_cache=False
            )
        _include_local_run_documents(session, records, stats)
    _include_study_metadata(session, records, stats)
    _include_calibration_tables(session, records, stats)
    _include_ontology_tables(session, records, stats)
    if include_run_metadata:
        _include_run_details(session, records, stats)
    _include_entities_for_runs(session, records, stats)
    if include_raw_cache:
        _include_http_cache(session, records, stats)
    return records


def export_workspace(
    engine: Engine,
    output_path: Path | str,
    *,
    include_run_metadata: bool = False,
    include_artifacts: bool = False,
    include_raw_cache: bool = False,
) -> ExportResult:
    """Export all library data plus referenced papers/runs as a safe archive."""
    stats = {"redacted": 0}
    with session_scope(engine) as session:
        records = _collect_library(
            session,
            stats,
            include_run_metadata=include_run_metadata,
            include_raw_cache=include_raw_cache,
        )
    selection: dict[str, Any] = {
        "scope": "workspace",
        "include_run_metadata": include_run_metadata,
        "include_artifacts": include_artifacts,
        "include_raw_cache": include_raw_cache,
    }
    return _build_export(
        engine,
        export_kind="workspace",
        output_path=Path(output_path),
        records=records,
        selection=selection,
        stats=stats,
        include_artifacts=include_artifacts,
        include_raw_cache=include_raw_cache,
        base_dir=Path.cwd(),
    )


def export_library(
    engine: Engine,
    output_path: Path | str,
    *,
    include_run_metadata: bool = False,
    include_artifacts: bool = False,
    include_raw_cache: bool = False,
) -> ExportResult:
    """Export library data (collections, saved papers, tags, notes, links)."""
    stats = {"redacted": 0}
    with session_scope(engine) as session:
        records = _collect_library(
            session,
            stats,
            include_run_metadata=include_run_metadata,
            include_raw_cache=include_raw_cache,
        )
    selection: dict[str, Any] = {
        "scope": "library",
        "include_run_metadata": include_run_metadata,
        "include_artifacts": include_artifacts,
        "include_raw_cache": include_raw_cache,
    }
    return _build_export(
        engine,
        export_kind="library",
        output_path=Path(output_path),
        records=records,
        selection=selection,
        stats=stats,
        include_artifacts=include_artifacts,
        include_raw_cache=include_raw_cache,
        base_dir=Path.cwd(),
    )


def export_run(
    engine: Engine,
    run_id: str,
    output_path: Path | str,
    *,
    run_kind: Literal["pipeline", "local", "auto"] = "auto",
    include_artifacts: bool = True,
    include_raw_cache: bool = False,
) -> ExportResult:
    """Export one pipeline or local run with its report/provenance metadata."""
    stats = {"redacted": 0}
    resolved_kind = run_kind
    with session_scope(engine) as session:
        run = session.get(_models.Run, run_id)
        local_run = session.get(_models.LocalRun, run_id)
        if resolved_kind == "auto":
            if run is not None:
                resolved_kind = "pipeline"
            elif local_run is not None:
                resolved_kind = "local"
            else:
                raise LookupError(f"run not found: {run_id}")
        records: dict[str, list[dict[str, Any]]] = {}
        if resolved_kind == "pipeline":
            if run is None:
                raise LookupError(f"run not found: {run_id}")
            records["runs"] = _serialize_rows("runs", [run], stats, include_raw_cache=False)
            _include_run_details(session, records, stats)
            notes = _fetch(session, "notes", where=_models.Note.run_id == run_id)
            if notes:
                records["notes"] = _serialize_rows("notes", notes, stats, include_raw_cache=False)
            _include_entities_for_runs(session, records, stats)
            _included_papers(session, records, stats)
            _include_study_metadata(session, records, stats)
            _include_calibration_tables(session, records, stats)
            _include_ontology_tables(session, records, stats)
            selected_run_kind: Literal["pipeline", "local"] = "pipeline"
        else:
            if local_run is None:
                raise LookupError(f"run not found: {run_id}")
            records["local_runs"] = _serialize_rows(
                "local_runs", [local_run], stats, include_raw_cache=False
            )
            notes = _fetch(session, "notes", where=_models.Note.local_run_id == run_id)
            if notes:
                records["notes"] = _serialize_rows("notes", notes, stats, include_raw_cache=False)
            _include_local_run_documents(session, records, stats)
            _include_study_metadata(session, records, stats)
            _include_calibration_tables(session, records, stats)
            _include_ontology_tables(session, records, stats)
            selected_run_kind = "local"
        if include_raw_cache:
            _include_http_cache(session, records, stats)
    selection: dict[str, Any] = {
        "scope": "run",
        "run_id": run_id,
        "run_kind": selected_run_kind,
        "include_artifacts": include_artifacts,
        "include_raw_cache": include_raw_cache,
    }
    return _build_export(
        engine,
        export_kind="run",
        output_path=Path(output_path),
        records=records,
        selection=selection,
        stats=stats,
        include_artifacts=include_artifacts,
        include_raw_cache=include_raw_cache,
        base_dir=Path.cwd(),
    )


def _safe_archive_path(name: str) -> str:
    if not name or name.startswith("/") or "\\" in name:
        raise ExportError(f"unsafe archive path: {name!r}", code="export_invalid")
    path = Path(name)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ExportError(f"unsafe archive path: {name!r}", code="export_invalid")
    return path.as_posix()


def _read_archive(
    path: Path,
) -> tuple[ExportManifest, dict[str, list[dict[str, Any]]], dict[str, bytes]]:
    if not path.is_file():
        raise LookupError(f"export archive not found: {path}")
    if path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ExportError("export archive exceeds size limit", code="export_invalid")
    try:
        archive = zipfile.ZipFile(path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise ExportError(f"invalid export archive: {exc}", code="export_invalid") from exc
    with archive:
        infos = archive.infolist()
        if len(infos) > MAX_ARCHIVE_ENTRIES:
            raise ExportError("export archive has too many entries", code="export_invalid")
        total_uncompressed = sum(info.file_size for info in infos)
        total_compressed = sum(info.compress_size for info in infos) or 1
        if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
            raise ExportError("export archive expands beyond safe limit", code="export_invalid")
        if total_uncompressed / total_compressed > MAX_COMPRESSION_RATIO:
            raise ExportError("export archive compression ratio is unsafe", code="export_invalid")
        names: list[str] = []
        for info in infos:
            safe_name = _safe_archive_path(info.filename)
            if info.is_dir():
                raise ExportError("directory entries are not allowed", code="export_invalid")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise ExportError("symlink archive entries are not allowed", code="export_invalid")
            if info.flag_bits & 0x1:
                raise ExportError(
                    "encrypted archive entries are not supported", code="export_invalid"
                )
            names.append(safe_name)
        if len(names) != len(set(names)):
            raise ExportError("duplicate archive entries", code="export_invalid")
        if "manifest.json" not in names:
            raise ExportError("export archive is missing manifest.json", code="export_invalid")
        try:
            manifest_payload = json.loads(archive.read("manifest.json").decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExportError(f"manifest validation failed: {exc}", code="export_invalid") from exc
        if (
            isinstance(manifest_payload, dict)
            and manifest_payload.get("schema_version") != EXPORT_SCHEMA_VERSION
        ):
            raise ExportError(
                f"unsupported export schema version: {manifest_payload.get('schema_version')!r}",
                code="export_schema_unsupported",
            )
        try:
            manifest = ExportManifest.model_validate(manifest_payload)
        except ValidationError as exc:
            raise ExportError(f"manifest validation failed: {exc}", code="export_invalid") from exc
        listed = [entry.path for entry in manifest.files]
        if len(listed) != len(set(listed)):
            raise ExportError("manifest contains duplicate files", code="export_invalid")
        expected_names = {"manifest.json", *listed}
        if set(names) != expected_names:
            raise ExportError("archive entries do not match manifest", code="export_invalid")
        if "data/records.json" not in listed:
            raise ExportError("export archive is missing data/records.json", code="export_invalid")
        payloads: dict[str, bytes] = {}
        for entry in manifest.files:
            _safe_archive_path(entry.path)
            try:
                data = archive.read(entry.path)
            except KeyError as exc:
                raise ExportError(
                    f"missing archive file: {entry.path}", code="export_invalid"
                ) from exc
            if len(data) != entry.bytes or sha256_bytes(data) != entry.sha256:
                raise ExportError(
                    f"checksum mismatch for {entry.path}",
                    code="export_checksum_mismatch",
                )
            payloads[entry.path] = data
    expected_payload = _payload_digest(
        export_kind=manifest.export_kind,
        selection=manifest.selection,
        counts=manifest.counts,
        redaction=manifest.redaction,
        files=manifest.files,
        artifacts=manifest.artifacts,
        warnings=manifest.warnings,
        db_schema_revision=manifest.db_schema_revision,
        package_version=manifest.package_version,
    )
    if expected_payload != manifest.payload_sha256:
        raise ExportError("manifest payload checksum mismatch", code="export_checksum_mismatch")
    try:
        raw_records = json.loads(payloads["data/records.json"].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExportError(f"invalid records JSON: {exc}", code="export_invalid") from exc
    if not isinstance(raw_records, dict):
        raise ExportError("records payload must be an object", code="export_invalid")
    records: dict[str, list[dict[str, Any]]] = {}
    for table, rows in raw_records.items():
        if not isinstance(table, str) or table not in _ALLOWED_TABLES:
            raise ExportError(f"unsupported exported table: {table!r}", code="export_invalid")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ExportError(f"invalid rows for table {table}", code="export_invalid")
        records[table] = rows
    actual_counts = {table: len(rows) for table, rows in sorted(records.items()) if rows}
    if actual_counts != manifest.counts:
        raise ExportError("manifest counts do not match records", code="export_invalid")
    for artifact in manifest.artifacts:
        _safe_archive_path(artifact.archive_path)
        artifact_bytes = payloads.get(artifact.archive_path)
        if (
            artifact_bytes is None
            or len(artifact_bytes) != artifact.bytes
            or sha256_bytes(artifact_bytes) != artifact.sha256
        ):
            raise ExportError(
                f"artifact checksum mismatch: {artifact.archive_path}",
                code="export_checksum_mismatch",
            )
    artifacts = {
        artifact.archive_path: payloads[artifact.archive_path]
        for artifact in manifest.artifacts
        if artifact.archive_path in payloads
    }
    _validate_records(records)
    return manifest, records, artifacts


def _parse_datetime(value: Any, *, column_name: str) -> datetime:
    if not isinstance(value, str):
        raise ExportError(f"{column_name} must be an ISO datetime string", code="export_invalid")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ExportError(
            f"{column_name} has invalid datetime value", code="export_invalid"
        ) from exc
    if parsed.tzinfo is None:
        raise ExportError(f"{column_name} must be timezone-aware", code="export_invalid")
    return parsed.astimezone(UTC)


def _documented_revision() -> str:
    versions = sorted(
        path.name[:4]
        for path in (PROJECT_ROOT / "migrations" / "versions").glob("*.py")
        if path.name[:4].isdigit()
    )
    return versions[-1] if versions else "0000"


def _validate_records(records: Mapping[str, list[dict[str, Any]]]) -> None:
    pk_sets: dict[str, set[tuple[Any, ...]]] = {}
    for table, rows in records.items():
        model = _MODEL_BY_TABLE[table]
        columns = {column.name: column for column in model.__table__.columns}
        expected_columns = set(columns)
        pk_columns = [column.name for column in model.__table__.primary_key.columns]
        seen: set[tuple[Any, ...]] = set()
        for row in rows:
            if set(row.keys()) != expected_columns:
                missing = sorted(expected_columns - set(row.keys()))
                extra = sorted(set(row.keys()) - expected_columns)
                raise ExportError(
                    f"invalid columns for {table}: missing={missing} extra={extra}",
                    code="export_invalid",
                )
            for column_name, column in columns.items():
                value = row[column_name]
                if value is None:
                    if column.nullable is False:
                        raise ExportError(
                            f"null value for required {table}.{column_name}",
                            code="export_invalid",
                        )
                    continue
                if (
                    column_name.endswith("_at") or column_name == "fetched_at"
                ) and column.type.__class__.__name__ == "UTCDateTime":
                    _parse_datetime(value, column_name=f"{table}.{column_name}")
                if column.type.__class__.__name__ == "LargeBinary":
                    if not isinstance(value, str):
                        raise ExportError(
                            f"{table}.{column_name} must be base64 text", code="export_invalid"
                        )
                    try:
                        base64.b64decode(value, validate=True)
                    except Exception as exc:
                        raise ExportError(
                            f"invalid base64 for {table}.{column_name}", code="export_invalid"
                        ) from exc
                enum_cls = getattr(column.type, "enum_class", None)
                if enum_cls is not None and not isinstance(value, str):
                    raise ExportError(
                        f"invalid enum value for {table}.{column_name}", code="export_invalid"
                    )
                if enum_cls is not None and isinstance(value, str):
                    allowed = {member.value for member in enum_cls}
                    if value not in allowed:
                        raise ExportError(
                            f"invalid enum value {value!r} for {table}.{column_name}",
                            code="export_invalid",
                        )
            pk = tuple(_canonical_pk_part(row.get(name)) for name in pk_columns)
            if pk in seen:
                raise ExportError(f"duplicate primary key in {table}", code="export_invalid")
            seen.add(pk)
        pk_sets[table] = seen
    # Validate FK references within the exported closure.
    for table, rows in records.items():
        model = _MODEL_BY_TABLE[table]
        for fk in model.__table__.foreign_keys:
            target_table = fk.column.table.name
            if target_table not in records:
                for row in rows:
                    if row.get(fk.parent.name) is not None:
                        raise ExportError(
                            f"dangling reference {table}.{fk.parent.name} -> {target_table}",
                            code="export_invalid",
                        )
                continue
            target_model = _MODEL_BY_TABLE[target_table]
            target_pk_columns = [
                column.name for column in target_model.__table__.primary_key.columns
            ]
            target_records = records[target_table]
            if len(target_pk_columns) == 1:
                target_ids = {row.get(target_pk_columns[0]) for row in target_records}
                for row in rows:
                    value = row.get(fk.parent.name)
                    if value is not None and value not in target_ids:
                        raise ExportError(
                            f"dangling reference {table}.{fk.parent.name}={value!r}",
                            code="export_invalid",
                        )
            else:
                target_tuples = {
                    tuple(row.get(name) for name in target_pk_columns) for row in target_records
                }
                for row in rows:
                    value = row.get(fk.parent.name)
                    if value is not None and not any(t[0] == value for t in target_tuples):
                        raise ExportError(
                            f"dangling reference {table}.{fk.parent.name}={value!r}",
                            code="export_invalid",
                        )


def _canonical_pk_part(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return canonical_json(value)
    return value


def validate_export(path: Path | str) -> ExportManifest:
    """Validate an export archive completely without mutating any database."""
    manifest, _, _ = _read_archive(Path(path))
    return manifest


def _convert_value(column: Any, value: Any) -> Any:
    if value is None:
        return None
    if column.type.__class__.__name__ == "UTCDateTime":
        return _parse_datetime(value, column_name=column.name)
    if column.type.__class__.__name__ == "LargeBinary":
        return base64.b64decode(value)
    enum_cls = getattr(column.type, "enum_class", None)
    if enum_cls is not None:
        return enum_cls(value)
    return value


def _check_conflicts(session: Session, records: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
    for table, rows in records.items():
        if not rows:
            continue
        model = _MODEL_BY_TABLE[table]
        pk_columns = [column.name for column in model.__table__.primary_key.columns]
        for row in rows:
            values = [row[name] for name in pk_columns]
            # JSON/datetime PKs are uncommon; convert via model columns for lookup.
            converted = [
                _convert_value(model.__table__.columns[name], value)
                for name, value in zip(pk_columns, values, strict=True)
            ]
            key: Any = converted[0] if len(converted) == 1 else tuple(converted)
            if session.get(model, key) is not None:
                raise ExportError(
                    f"import conflict: {table} record already exists",
                    code="import_conflict",
                    details={"table": table, "id": values[0] if len(values) == 1 else values},
                )


def _extract_artifacts(
    manifest: ExportManifest,
    artifacts: Mapping[str, bytes],
    artifact_dir: Path,
    *,
    overwrite_artifacts: bool,
) -> list[str]:
    written: list[str] = []
    destinations: list[tuple[Path, bytes]] = []
    for entry in manifest.artifacts:
        safe = _safe_archive_path(entry.archive_path)
        relative = Path(safe)
        if relative.parts and relative.parts[0] == "artifacts":
            relative = Path(*relative.parts[1:]) if len(relative.parts) > 1 else Path(relative.name)
        destination = artifact_dir / relative
        if destination.exists() and not overwrite_artifacts:
            raise ExportError(
                f"artifact destination already exists: {destination}",
                code="import_conflict",
                details={"path": str(destination)},
            )
        destinations.append((destination, artifacts[entry.archive_path]))
    for destination, data in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_name(f".{destination.name}.tmp")
        try:
            temp.write_bytes(data)
            os.chmod(temp, 0o600)
            os.replace(temp, destination)
            os.chmod(destination, 0o600)
        finally:
            if temp.exists():
                temp.unlink()
        written.append(str(destination))
    return written


def import_export(
    engine: Engine,
    archive_path: Path | str,
    *,
    dry_run: bool = False,
    extract_artifacts: Path | str | None = None,
    overwrite_artifacts: bool = False,
) -> ImportResult:
    """Validate and transactionally import an export archive."""
    path = Path(archive_path)
    manifest, records, artifacts = _read_archive(path)
    with session_scope(engine) as session:
        revision = _schema_revision(session)
        current_head = _documented_revision()
        if revision > current_head:
            raise ExportError(
                f"database schema revision {revision} is newer than supported {current_head}",
                code="export_schema_unsupported",
            )
        _check_conflicts(session, records)
        if dry_run:
            counts = {table: len(rows) for table, rows in sorted(records.items()) if rows}
            return ImportResult(
                source_path=str(path),
                export_kind=manifest.export_kind,
                dry_run=True,
                imported_counts=counts,
                total_rows=sum(counts.values()),
            )
        for table in _TABLE_ORDER:
            if table not in records:
                continue
            model = _MODEL_BY_TABLE[table]
            columns = {column.name: column for column in model.__table__.columns}
            for row in records[table]:
                kwargs = {name: _convert_value(columns[name], value) for name, value in row.items()}
                session.add(model(**kwargs))
            try:
                session.flush()
            except IntegrityError as exc:
                raise ExportError(
                    f"import conflict while inserting {table}: {exc.orig}",
                    code="import_conflict",
                    details={"table": table},
                ) from exc
            except SQLAlchemyError as exc:
                raise ExportError(
                    f"import failed while inserting {table}: {exc}",
                    code="export_invalid",
                    details={"table": table},
                ) from exc
        counts = {table: len(rows) for table, rows in sorted(records.items()) if rows}
    written: list[str] = []
    if extract_artifacts is not None and manifest.artifacts:
        written = _extract_artifacts(
            manifest,
            artifacts,
            Path(extract_artifacts),
            overwrite_artifacts=overwrite_artifacts,
        )
    return ImportResult(
        source_path=str(path),
        export_kind=manifest.export_kind,
        dry_run=False,
        imported_counts=counts,
        total_rows=sum(counts.values()),
        artifacts=written,
    )


class ExportService:
    """Service wrapper around workspace/library/run export and import."""

    def __init__(self, *, engine: Engine) -> None:
        self._engine = engine

    def close(self) -> None:
        self._engine.dispose()

    def export_workspace(
        self,
        output_path: Path | str,
        *,
        include_run_metadata: bool = False,
        include_artifacts: bool = False,
        include_raw_cache: bool = False,
    ) -> ExportResult:
        return export_workspace(
            self._engine,
            output_path,
            include_run_metadata=include_run_metadata,
            include_artifacts=include_artifacts,
            include_raw_cache=include_raw_cache,
        )

    def export_library(
        self,
        output_path: Path | str,
        *,
        include_run_metadata: bool = False,
        include_artifacts: bool = False,
        include_raw_cache: bool = False,
    ) -> ExportResult:
        return export_library(
            self._engine,
            output_path,
            include_run_metadata=include_run_metadata,
            include_artifacts=include_artifacts,
            include_raw_cache=include_raw_cache,
        )

    def export_run(
        self,
        run_id: str,
        output_path: Path | str,
        *,
        run_kind: Literal["pipeline", "local", "auto"] = "auto",
        include_artifacts: bool = True,
        include_raw_cache: bool = False,
    ) -> ExportResult:
        return export_run(
            self._engine,
            run_id,
            output_path,
            run_kind=run_kind,
            include_artifacts=include_artifacts,
            include_raw_cache=include_raw_cache,
        )

    def validate(self, archive_path: Path | str) -> ExportManifest:
        return validate_export(archive_path)

    def import_export(
        self,
        archive_path: Path | str,
        *,
        dry_run: bool = False,
        extract_artifacts: Path | str | None = None,
        overwrite_artifacts: bool = False,
    ) -> ImportResult:
        return import_export(
            self._engine,
            archive_path,
            dry_run=dry_run,
            extract_artifacts=extract_artifacts,
            overwrite_artifacts=overwrite_artifacts,
        )


def create_export_service(engine: Engine) -> ExportService:
    return ExportService(engine=engine)


__all__ = [
    "EXPORT_SCHEMA_VERSION",
    "ExportArtifactEntry",
    "ExportError",
    "ExportFileEntry",
    "ExportManifest",
    "ExportRedactionPolicy",
    "ExportResult",
    "ExportService",
    "ImportResult",
    "create_export_service",
    "export_library",
    "export_run",
    "export_workspace",
    "import_export",
    "validate_export",
]


# Backwards-friendly internal alias; sanitize_config is intentionally re-exported
# only conceptually, not as public API.
_ = (io, sanitize_config)
