"""Validated SQLite backup and restore with manifest checksums and migrations."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sqlite3
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.engine import Engine

from synapse import __version__
from synapse.config import get_settings
from synapse.db import models as _models  # noqa: F401 - register ORM metadata
from synapse.db.base import Base
from synapse.db.migrations import PROJECT_ROOT, run_migrations

BACKUP_MANIFEST_SCHEMA_VERSION: Literal["backup-manifest-v1"] = "backup-manifest-v1"
BACKUP_RESULT_SCHEMA_VERSION: Literal["backup-result-v1"] = "backup-result-v1"
BACKUP_VERIFICATION_SCHEMA_VERSION: Literal["backup-verification-v1"] = "backup-verification-v1"
RESTORE_RESULT_SCHEMA_VERSION: Literal["restore-result-v1"] = "restore-result-v1"

_SQLITE_HEADER = b"SQLite format 3\x00"
_REVISION_FILE_RE = re.compile(r"^(\d{4})_.*\.py$")


class BackupError(Exception):
    """Structured backup/restore validation failure."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "backup_invalid",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BackupManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["backup-manifest-v1"] = BACKUP_MANIFEST_SCHEMA_VERSION
    backup_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(ge=0)
    db_schema_revision: str = Field(min_length=1)
    package_version: str
    created_at: str
    table_counts: dict[str, int] = Field(default_factory=dict)
    sensitive_data_included: bool = True
    notes: list[str] = Field(default_factory=list)


class BackupCheckError(_StrictModel):
    code: str
    message: str
    location: str | None = None


class BackupResult(_StrictModel):
    schema_version: Literal["backup-result-v1"] = BACKUP_RESULT_SCHEMA_VERSION
    backup_path: str
    manifest_path: str
    manifest: BackupManifest


class BackupVerification(_StrictModel):
    schema_version: Literal["backup-verification-v1"] = BACKUP_VERIFICATION_SCHEMA_VERSION
    verified: bool
    backup_path: str
    manifest_path: str
    checksum_ok: bool = False
    manifest_ok: bool = False
    size_ok: bool = False
    sqlite_header_ok: bool = False
    integrity_ok: bool = False
    foreign_keys_ok: bool = False
    schema_supported: bool = False
    table_counts_ok: bool = False
    backup_sha256: str | None = None
    bytes: int | None = None
    db_schema_revision: str | None = None
    supported_schema_revision: str | None = None
    table_counts: dict[str, int] = Field(default_factory=dict)
    errors: list[BackupCheckError] = Field(default_factory=list)

    @property
    def error_codes(self) -> list[str]:
        return [error.code for error in self.errors]


class RestoreResult(_StrictModel):
    schema_version: Literal["restore-result-v1"] = RESTORE_RESULT_SCHEMA_VERSION
    source_backup: str
    target_path: str
    restored: bool = True
    source_schema_revision: str
    final_schema_revision: str
    backup_sha256: str
    target_sha256: str
    migrated: bool = False
    replaced: bool = False
    integrity_ok: bool = True
    foreign_keys_ok: bool = True
    table_counts: dict[str, int] = Field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _supported_revisions() -> list[str]:
    versions_dir = PROJECT_ROOT / "migrations" / "versions"
    revisions = sorted(
        match.group(1)
        for path in versions_dir.glob("*.py")
        if (match := _REVISION_FILE_RE.match(path.name))
    )
    return revisions


def _head_revision() -> str:
    revisions = _supported_revisions()
    if not revisions:
        raise BackupError("no database migrations found", code="backup_invalid")
    return revisions[-1]


def _sqlite_path(source: str | Path | Engine) -> Path:
    if isinstance(source, Engine):
        url = str(source.url)
    elif isinstance(source, Path):
        url = f"sqlite:///{source}"
    else:
        url = str(source)
    if not url.startswith("sqlite:///"):
        raise BackupError(
            "backup and restore support file-backed SQLite databases only",
            code="backup_unsupported_database",
            details={"url": url.split(":", 1)[0]},
        )
    raw_path = url.removeprefix("sqlite:///")
    if not raw_path or raw_path == ":memory:" or ":memory:" in raw_path:
        raise BackupError(
            "in-memory SQLite databases are not supported for backup/restore",
            code="backup_unsupported_database",
        )
    if "?" in raw_path:
        raw_path = raw_path.split("?", 1)[0]
    path = Path(raw_path)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path


def _db_url_for_path(path: Path) -> str:
    return f"sqlite:///{path}"


def _default_manifest_path(backup_path: Path) -> Path:
    return Path(str(backup_path) + ".manifest.json")


def _table_names() -> list[str]:
    return sorted(Base.metadata.tables.keys())


def _table_counts(path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error:
        return counts
    try:
        existing = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        for table in _table_names():
            if table not in existing:
                continue
            # Table names come from static SQLAlchemy metadata, never user input.
            row = connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()  # nosec B608
            counts[table] = int(row[0]) if row is not None else 0
    finally:
        connection.close()
    return counts


def _revision_from_connection(connection: sqlite3.Connection) -> str | None:
    try:
        rows = connection.execute("SELECT version_num FROM alembic_version").fetchall()
    except sqlite3.Error:
        return None
    if len(rows) != 1:
        return None
    return str(rows[0][0])


def _integrity_check(connection: sqlite3.Connection) -> tuple[bool, str]:
    try:
        rows = connection.execute("PRAGMA integrity_check").fetchall()
    except sqlite3.Error as exc:
        return False, str(exc)
    messages = [str(row[0]) for row in rows]
    return messages == ["ok"], "; ".join(messages)


def _foreign_key_check(connection: sqlite3.Connection) -> tuple[bool, str]:
    try:
        rows = connection.execute("PRAGMA foreign_key_check").fetchall()
    except sqlite3.Error as exc:
        return False, str(exc)
    return not rows, "; ".join(str(row) for row in rows)


def create_backup(
    db_url: str | Path | Engine,
    backup_path: Path | str,
    *,
    manifest_path: Path | str | None = None,
) -> BackupResult:
    """Create a consistent SQLite online backup plus checksummed manifest."""
    source_path = _sqlite_path(db_url)
    if not source_path.is_file():
        raise BackupError(
            f"source database not found: {source_path}",
            code="backup_invalid",
        )
    destination = Path(backup_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest_path_obj = (
        Path(manifest_path) if manifest_path is not None else _default_manifest_path(destination)
    )
    manifest_path_obj.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        source_conn = sqlite3.connect(str(source_path))
        dest_conn = sqlite3.connect(str(temp_path))
        try:
            source_conn.backup(dest_conn)
            dest_conn.commit()
            revision = _revision_from_connection(dest_conn)
            integrity_ok, integrity_message = _integrity_check(dest_conn)
            fk_ok, fk_message = _foreign_key_check(dest_conn)
        finally:
            dest_conn.close()
            source_conn.close()
        if revision is None:
            raise BackupError(
                "source database has no valid alembic_version",
                code="backup_invalid",
            )
        if not integrity_ok:
            raise BackupError(
                f"backup integrity check failed: {integrity_message}",
                code="backup_invalid",
            )
        if not fk_ok:
            raise BackupError(
                f"backup foreign key check failed: {fk_message}",
                code="backup_invalid",
            )
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, destination)
        os.chmod(destination, 0o600)
        table_counts = _table_counts(destination)
        manifest = BackupManifest(
            backup_sha256=_sha256_file(destination),
            bytes=destination.stat().st_size,
            db_schema_revision=revision,
            package_version=__version__,
            created_at=datetime.now(UTC).isoformat(),
            table_counts=table_counts,
            sensitive_data_included=True,
            notes=[
                "Full SQLite database snapshot; may include raw HTTP cache and LLM call metadata.",
                "No environment variables or API keys are stored in the database by Synapse.",
            ],
        )
        _write_manifest(manifest_path_obj, manifest)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return BackupResult(
        backup_path=str(destination),
        manifest_path=str(manifest_path_obj),
        manifest=manifest,
    )


def _write_manifest(path: Path, manifest: BackupManifest) -> None:
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        payload = (
            json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        temp_path.write_bytes(payload)
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, path)
        os.chmod(path, 0o600)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def verify_backup(
    backup_path: Path | str,
    *,
    manifest_path: Path | str | None = None,
    expected_sha256: str | None = None,
) -> BackupVerification:
    """Verify backup manifest, checksum, SQLite integrity, FK, and schema revision."""
    path = Path(backup_path)
    manifest_path_obj = (
        Path(manifest_path) if manifest_path is not None else _default_manifest_path(path)
    )
    head = _head_revision()
    supported = _supported_revisions()
    errors: list[BackupCheckError] = []
    checksum_ok = manifest_ok = size_ok = header_ok = False
    integrity_ok = fk_ok = schema_supported = counts_ok = False
    backup_sha: str | None = None
    size: int | None = None
    revision: str | None = None
    counts: dict[str, int] = {}
    manifest: BackupManifest | None = None

    if not path.is_file():
        errors.append(BackupCheckError(code="backup_file_missing", message="backup file not found"))
    else:
        size = path.stat().st_size
        backup_sha = _sha256_file(path)
    if not manifest_path_obj.is_file():
        errors.append(
            BackupCheckError(code="manifest_missing", message="backup manifest not found")
        )
    else:
        try:
            manifest_payload = json.loads(manifest_path_obj.read_text(encoding="utf-8"))
            manifest = BackupManifest.model_validate(manifest_payload)
            manifest_ok = True
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            errors.append(
                BackupCheckError(
                    code="manifest_invalid",
                    message=f"backup manifest is invalid: {exc}",
                    location=str(manifest_path_obj),
                )
            )
    if manifest is not None and path.is_file():
        size_ok = size == manifest.bytes
        if not size_ok:
            errors.append(
                BackupCheckError(
                    code="size_mismatch",
                    message="backup file size does not match manifest",
                )
            )
        checksum_ok = backup_sha == manifest.backup_sha256
        if expected_sha256 is not None and backup_sha != expected_sha256:
            checksum_ok = False
        if not checksum_ok:
            errors.append(
                BackupCheckError(
                    code="checksum_mismatch",
                    message="backup SHA-256 does not match manifest/expected digest",
                )
            )
    if path.is_file():
        try:
            with path.open("rb") as handle:
                header_ok = handle.read(len(_SQLITE_HEADER)) == _SQLITE_HEADER
        except OSError:
            header_ok = False
        if not header_ok:
            errors.append(
                BackupCheckError(code="invalid_sqlite_header", message="not a SQLite database file")
            )
    if path.is_file() and header_ok:
        try:
            connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        except sqlite3.Error as exc:
            errors.append(BackupCheckError(code="backup_unreadable", message=str(exc)))
        else:
            try:
                integrity_ok, integrity_message = _integrity_check(connection)
                if not integrity_ok:
                    errors.append(
                        BackupCheckError(
                            code="integrity_failed",
                            message=f"SQLite integrity_check failed: {integrity_message}",
                        )
                    )
                fk_ok, fk_message = _foreign_key_check(connection)
                if not fk_ok:
                    errors.append(
                        BackupCheckError(
                            code="foreign_key_violation",
                            message=f"SQLite foreign_key_check failed: {fk_message}",
                        )
                    )
                revision = _revision_from_connection(connection)
                if revision is None:
                    errors.append(
                        BackupCheckError(
                            code="schema_revision_missing",
                            message="alembic_version is missing or malformed",
                        )
                    )
                elif revision not in supported:
                    if revision > head:
                        errors.append(
                            BackupCheckError(
                                code="schema_too_new",
                                message=f"backup schema revision {revision} is newer than {head}",
                            )
                        )
                    else:
                        errors.append(
                            BackupCheckError(
                                code="schema_unknown",
                                message=f"backup schema revision {revision} is not recognized",
                            )
                        )
                else:
                    schema_supported = True
                counts = _table_counts(path)
                if manifest is not None:
                    mismatches = {
                        table: (expected, counts.get(table))
                        for table, expected in manifest.table_counts.items()
                        if counts.get(table) != expected
                    }
                    counts_ok = not mismatches
                    if mismatches:
                        errors.append(
                            BackupCheckError(
                                code="table_count_mismatch",
                                message=f"table counts differ from manifest: {sorted(mismatches)}",
                            )
                        )
                else:
                    counts_ok = True
            finally:
                connection.close()
    if manifest is not None and manifest.db_schema_revision != revision:
        errors.append(
            BackupCheckError(
                code="manifest_revision_mismatch",
                message="manifest schema revision does not match database",
            )
        )
        schema_supported = False

    verified = not errors
    return BackupVerification(
        verified=verified,
        backup_path=str(path),
        manifest_path=str(manifest_path_obj),
        checksum_ok=checksum_ok,
        manifest_ok=manifest_ok,
        size_ok=size_ok,
        sqlite_header_ok=header_ok,
        integrity_ok=integrity_ok,
        foreign_keys_ok=fk_ok,
        schema_supported=schema_supported,
        table_counts_ok=counts_ok,
        backup_sha256=backup_sha,
        bytes=size,
        db_schema_revision=revision,
        supported_schema_revision=head,
        table_counts=counts,
        errors=errors,
    )


def _verification_error_code(report: BackupVerification) -> str:
    codes = set(report.error_codes)
    if "schema_too_new" in codes:
        return "backup_schema_too_new"
    if "checksum_mismatch" in codes or "size_mismatch" in codes:
        return "backup_checksum_mismatch"
    return "backup_invalid"


def _cleanup_sidecars(path: Path) -> None:
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(path) + suffix)
        if sidecar.exists():
            with contextlib.suppress(OSError):
                sidecar.unlink()


def restore_backup(
    backup_path: Path | str,
    target_db_url: str | Path | Engine,
    *,
    manifest_path: Path | str | None = None,
    replace: bool = False,
    expected_sha256: str | None = None,
) -> RestoreResult:
    """Validate and atomically restore a SQLite backup, migrating older revisions."""
    backup = Path(backup_path)
    target = _sqlite_path(target_db_url)
    if backup.resolve() == target.resolve():
        raise BackupError(
            "restore target must be different from backup file",
            code="backup_invalid",
        )
    target_existed = target.exists()
    if target_existed and not replace:
        raise BackupError(
            f"restore target exists: {target}; pass replace explicitly to overwrite",
            code="restore_target_exists",
            details={"target": str(target)},
        )
    report = verify_backup(
        backup,
        manifest_path=manifest_path,
        expected_sha256=expected_sha256,
    )
    if not report.verified:
        raise BackupError(
            "backup verification failed: " + ", ".join(report.error_codes),
            code=_verification_error_code(report),
            details={"error_codes": report.error_codes},
        )
    manifest_file = Path(report.manifest_path)
    manifest = BackupManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
    head = _head_revision()
    source_revision = manifest.db_schema_revision
    if source_revision > head:
        raise BackupError(
            f"backup schema revision {source_revision} is newer than supported {head}",
            code="backup_schema_too_new",
            details={"source_revision": source_revision, "head": head},
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".restore.tmp",
        dir=str(target.parent),
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        backup_bytes = backup.read_bytes()
        if hashlib.sha256(backup_bytes).hexdigest() != manifest.backup_sha256:
            raise BackupError(
                "backup checksum changed during restore",
                code="backup_checksum_mismatch",
            )
        temp_path.write_bytes(backup_bytes)
        os.chmod(temp_path, 0o600)
        if source_revision != head:
            try:
                run_migrations(_db_url_for_path(temp_path), head)
            except Exception as exc:
                raise BackupError(
                    f"migration failed while restoring backup: {exc}",
                    code="restore_failed",
                ) from exc
            _cleanup_sidecars(temp_path)
        try:
            connection = sqlite3.connect(str(temp_path))
        except sqlite3.Error as exc:
            raise BackupError(
                f"could not open restored database: {exc}", code="restore_failed"
            ) from exc
        try:
            final_revision = _revision_from_connection(connection)
            integrity_ok, integrity_message = _integrity_check(connection)
            fk_ok, fk_message = _foreign_key_check(connection)
            final_counts = _table_counts(temp_path)
        finally:
            connection.close()
        if final_revision != head:
            raise BackupError(
                f"restored schema revision {final_revision!r} did not reach head {head}",
                code="restore_failed",
            )
        if not integrity_ok:
            raise BackupError(
                f"restored database integrity_check failed: {integrity_message}",
                code="restore_failed",
            )
        if not fk_ok:
            raise BackupError(
                f"restored database foreign_key_check failed: {fk_message}",
                code="restore_failed",
            )
        mismatched_counts = {
            table: (expected, final_counts.get(table))
            for table, expected in manifest.table_counts.items()
            if final_counts.get(table) != expected
        }
        if mismatched_counts:
            raise BackupError(
                f"restored table counts do not match pristine backup: {sorted(mismatched_counts)}",
                code="restore_failed",
            )
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, target)
        os.chmod(target, 0o600)
        _cleanup_sidecars(target)
        target_sha = _sha256_file(target)
    finally:
        if temp_path.exists():
            temp_path.unlink()
        _cleanup_sidecars(temp_path)
    return RestoreResult(
        source_backup=str(backup),
        target_path=str(target),
        source_schema_revision=source_revision,
        final_schema_revision=head,
        backup_sha256=manifest.backup_sha256,
        target_sha256=target_sha,
        migrated=source_revision != head,
        replaced=target_existed,
        integrity_ok=True,
        foreign_keys_ok=True,
        table_counts=final_counts,
    )


class BackupService:
    """Service wrapper for SQLite backup creation, verification, and restore."""

    def __init__(self, db_url: str | Engine | None = None) -> None:
        self._db_url: str | Engine = db_url or get_settings().db.url

    def create_backup(
        self,
        backup_path: Path | str,
        *,
        manifest_path: Path | str | None = None,
    ) -> BackupResult:
        return create_backup(self._db_url, backup_path, manifest_path=manifest_path)

    def verify_backup(
        self,
        backup_path: Path | str,
        *,
        manifest_path: Path | str | None = None,
        expected_sha256: str | None = None,
    ) -> BackupVerification:
        return verify_backup(
            backup_path,
            manifest_path=manifest_path,
            expected_sha256=expected_sha256,
        )

    def restore_backup(
        self,
        backup_path: Path | str,
        target_db_url: str | Path | Engine | None = None,
        *,
        manifest_path: Path | str | None = None,
        replace: bool = False,
        expected_sha256: str | None = None,
    ) -> RestoreResult:
        target: str | Path | Engine = target_db_url if target_db_url is not None else self._db_url
        return restore_backup(
            backup_path,
            target,
            manifest_path=manifest_path,
            replace=replace,
            expected_sha256=expected_sha256,
        )


def create_backup_service(db_url: str | Engine | None = None) -> BackupService:
    return BackupService(db_url)


__all__ = [
    "BACKUP_MANIFEST_SCHEMA_VERSION",
    "BackupCheckError",
    "BackupError",
    "BackupManifest",
    "BackupResult",
    "BackupService",
    "BackupVerification",
    "RESTORE_RESULT_SCHEMA_VERSION",
    "RestoreResult",
    "create_backup",
    "create_backup_service",
    "restore_backup",
    "verify_backup",
]
