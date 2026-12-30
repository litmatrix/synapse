"""Backup/restore validation, WAL, tamper, and migration compatibility tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.services import (
    BackupError,
    BackupService,
    create_backup,
    restore_backup,
    verify_backup,
)
from synapse.services.library import (
    CollectionCreate,
    LibraryService,
)


def _seed_collection(engine: Engine, name: str = "Backed Up") -> str:
    service = LibraryService(engine=engine)
    created = service.create_collection(CollectionCreate(name=name))
    service.close()
    return created.id


def _db_url(path: Path) -> str:
    return f"sqlite:///{path}"


def test_backup_verify_and_restore_roundtrip_with_wal(tmp_path: Path) -> None:
    source_path = tmp_path / "source.db"
    source_url = _db_url(source_path)
    run_migrations(source_url)
    engine = create_db_engine(source_url)
    try:
        collection_id = _seed_collection(engine)
        # Keep the engine open so committed changes can still reside in WAL.
        with engine.connect() as conn:
            mode = conn.execute(text("PRAGMA journal_mode")).scalar_one()
        assert mode == "wal"
        backup_path = tmp_path / "backups" / "snapshot.db"
        result = create_backup(engine, backup_path)
        assert result.backup_path == str(backup_path)
        assert result.manifest.db_schema_revision == "0016"
        assert result.manifest.table_counts["collections"] == 1
        assert backup_path.stat().st_mode & 0o777 == 0o600
        manifest_path = Path(result.manifest_path)
        assert manifest_path == Path(str(backup_path) + ".manifest.json")
        assert manifest_path.stat().st_mode & 0o777 == 0o600

        verification = verify_backup(backup_path)
        assert verification.verified is True
        assert verification.checksum_ok is True
        assert verification.integrity_ok is True
        assert verification.foreign_keys_ok is True
        assert verification.schema_supported is True
        assert verification.table_counts_ok is True
        assert verification.error_codes == []

        # Existing target is refused without replace and left untouched.
        target_path = tmp_path / "restored.db"
        target_path.write_bytes(b"existing database bytes")
        with pytest.raises(BackupError) as exists:
            restore_backup(backup_path, target_path)
        assert exists.value.code == "restore_target_exists"
        assert target_path.read_bytes() == b"existing database bytes"

        restored = restore_backup(backup_path, target_path, replace=True)
        assert restored.restored is True
        assert restored.migrated is False
        assert restored.replaced is True
        assert restored.final_schema_revision == "0016"
        assert restored.source_schema_revision == "0016"
        assert restored.target_sha256 == result.manifest.backup_sha256
        assert restored.table_counts["collections"] == 1

        restored_engine = create_db_engine(_db_url(target_path))
        try:
            with session_scope(restored_engine) as session:
                from synapse.db.models import Collection

                assert session.get(Collection, collection_id) is not None
        finally:
            restored_engine.dispose()
    finally:
        engine.dispose()


def test_tampered_and_invalid_backups_are_rejected(tmp_path: Path) -> None:
    source_path = tmp_path / "source.db"
    run_migrations(_db_url(source_path))
    engine = create_db_engine(_db_url(source_path))
    try:
        _seed_collection(engine)
        backup_path = tmp_path / "snapshot.db"
        result = create_backup(engine, backup_path)

        tampered = tmp_path / "tampered.db"
        tampered.write_bytes(backup_path.read_bytes() + b"tamper")
        tampered_manifest = tmp_path / "tampered.db.manifest.json"
        tampered_manifest.write_text(
            Path(result.manifest_path).read_text(encoding="utf-8"), encoding="utf-8"
        )
        report = verify_backup(tampered, manifest_path=tampered_manifest)
        assert report.verified is False
        assert "checksum_mismatch" in report.error_codes
        assert "size_mismatch" in report.error_codes

        target = tmp_path / "target.db"
        with pytest.raises(BackupError) as mismatch:
            restore_backup(tampered, target, manifest_path=tampered_manifest)
        assert mismatch.value.code == "backup_checksum_mismatch"
        assert not target.exists()

        not_sqlite = tmp_path / "not-sqlite.db"
        not_sqlite.write_bytes(b"not a sqlite file")
        invalid_report = verify_backup(not_sqlite)
        assert invalid_report.verified is False
        assert "manifest_missing" in invalid_report.error_codes

        memory_result = None
        with pytest.raises(BackupError) as unsupported:
            memory_result = create_backup("sqlite:///:memory:", tmp_path / "memory.db")
        assert memory_result is None
        assert unsupported.value.code == "backup_unsupported_database"
    finally:
        engine.dispose()


def test_restore_migrates_older_revision_to_head(tmp_path: Path) -> None:
    old_path = tmp_path / "old.db"
    old_url = _db_url(old_path)
    run_migrations(old_url, "0013")
    engine = create_db_engine(old_url)
    try:
        collection_id = _seed_collection(engine, "Old Schema")
        backup_path = tmp_path / "old-backup.db"
        result = create_backup(old_url, backup_path)
        assert result.manifest.db_schema_revision == "0013"
    finally:
        engine.dispose()

    report = verify_backup(backup_path)
    assert report.verified is True
    assert report.db_schema_revision == "0013"
    assert report.supported_schema_revision == "0016"

    target_path = tmp_path / "migrated.db"
    restored = restore_backup(backup_path, target_path)
    assert restored.migrated is True
    assert restored.source_schema_revision == "0013"
    assert restored.final_schema_revision == "0016"
    restored_engine = create_db_engine(_db_url(target_path))
    try:
        columns = {col["name"] for col in inspect(restored_engine).get_columns("runs")}
        assert "audit_bundle_path" in columns
        with session_scope(restored_engine) as session:
            from synapse.db.models import Collection

            assert session.get(Collection, collection_id) is not None
    finally:
        restored_engine.dispose()


def test_newer_than_head_backup_is_rejected(tmp_path: Path) -> None:
    source_path = tmp_path / "future.db"
    source_url = _db_url(source_path)
    run_migrations(source_url)
    engine = create_db_engine(source_url)
    try:
        with session_scope(engine) as session:
            session.execute(text("UPDATE alembic_version SET version_num = '9999'"))
        backup_path = tmp_path / "future-backup.db"
        result = create_backup(engine, backup_path)
        assert result.manifest.db_schema_revision == "9999"
    finally:
        engine.dispose()

    report = verify_backup(backup_path)
    assert report.verified is False
    assert "schema_too_new" in report.error_codes
    target = tmp_path / "target.db"
    with pytest.raises(BackupError) as too_new:
        restore_backup(backup_path, target)
    assert too_new.value.code == "backup_schema_too_new"
    assert not target.exists()


def test_backup_service_wrapper_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source_path = tmp_path / "service.db"
    source_url = _db_url(source_path)
    monkeypatch.setenv("SYNAPSE_DB__URL", source_url)
    from synapse.config import get_settings

    get_settings.cache_clear()
    run_migrations(source_url)
    service = BackupService()
    backup_path = tmp_path / "service-backup.db"
    created = service.create_backup(backup_path)
    assert created.manifest.db_schema_revision == "0016"
    assert service.verify_backup(backup_path).verified is True
    target_path = tmp_path / "service-restored.db"
    restored = service.restore_backup(backup_path, target_path)
    assert restored.restored is True
