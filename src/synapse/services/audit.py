"""Application service for exporting and verifying canonical audit bundles."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict
from sqlalchemy.engine import Engine

from synapse.config import Settings, ensure_runtime_dirs, get_settings
from synapse.core.audit import (
    AUDIT_BUNDLE_FILENAME,
    AuditBundle,
    AuditBundleError,
    AuditVerificationReport,
    build_local_audit_bundle_from_db,
    build_pipeline_audit_bundle_from_db,
    persist_local_audit_metadata,
    persist_pipeline_audit_metadata,
    verify_audit_bundle_file,
    verify_local_run_audit,
    verify_pipeline_run_audit,
    write_audit_bundle,
)
from synapse.db import repositories as repository_module
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AuditExportResult(_StrictModel):
    """Result of exporting one canonical audit bundle."""

    subject_kind: str
    subject_id: str
    bundle_path: str
    bundle_hash: str
    schema_version: str


class AuditService:
    """Export and verify pipeline/local audit bundles without LLM or network calls."""

    def __init__(self, *, engine: Engine, settings: Settings) -> None:
        self._engine = engine
        self._settings = settings

    def close(self) -> None:
        self._engine.dispose()

    def _pipeline_artifact_root(self, run_id: str) -> Path:
        with session_scope(self._engine) as session:
            run = repository_module.RunRepository(session).get(run_id)
            if run is None:
                raise AuditBundleError(f"run not found: {run_id}", code="run_not_found")
            manifest = dict(run.manifest or {})
        dossier_manifest = manifest.get("dossier")
        artifacts = (
            dossier_manifest.get("artifacts") if isinstance(dossier_manifest, dict) else None
        )
        if isinstance(artifacts, dict) and artifacts.get("json_path"):
            return Path(str(artifacts["json_path"])).parent
        return Path(self._settings.report_dir) / run_id

    def _local_artifact_root(self, run_id: str) -> Path:
        with session_scope(self._engine) as session:
            run = repository_module.LocalRunRepository(session).get(run_id)
            if run is None:
                raise AuditBundleError(f"local run not found: {run_id}", code="run_not_found")
            report_json_path = run.report_json_path
        if report_json_path:
            return Path(report_json_path).parent
        return Path(self._settings.report_dir) / "local" / run_id

    def export_pipeline_bundle(
        self,
        run_id: str,
        *,
        output_path: Path | None = None,
    ) -> AuditExportResult:
        bundle = build_pipeline_audit_bundle_from_db(
            self._engine,
            run_id,
            default_output_dir=Path(self._settings.report_dir),
        )
        target = (
            Path(output_path)
            if output_path is not None
            else Path(self._settings.report_dir) / run_id / AUDIT_BUNDLE_FILENAME
        )
        self._write_and_verify(
            bundle,
            target,
            artifact_root=self._pipeline_artifact_root(run_id),
        )
        persist_pipeline_audit_metadata(
            self._engine,
            run_id,
            bundle_path=target,
            bundle=bundle,
        )
        return AuditExportResult(
            subject_kind="pipeline_run",
            subject_id=run_id,
            bundle_path=str(target.resolve()),
            bundle_hash=bundle.bundle_hash,
            schema_version=bundle.schema_version,
        )

    def export_local_bundle(
        self,
        run_id: str,
        *,
        output_path: Path | None = None,
    ) -> AuditExportResult:
        bundle = build_local_audit_bundle_from_db(
            self._engine,
            run_id,
            settings=self._settings,
            default_report_dir=Path(self._settings.report_dir),
        )
        target = (
            Path(output_path)
            if output_path is not None
            else Path(self._settings.report_dir) / "local" / run_id / AUDIT_BUNDLE_FILENAME
        )
        self._write_and_verify(
            bundle,
            target,
            artifact_root=self._local_artifact_root(run_id),
        )
        persist_local_audit_metadata(
            self._engine,
            run_id,
            bundle_path=target,
            bundle=bundle,
        )
        return AuditExportResult(
            subject_kind="local_run",
            subject_id=run_id,
            bundle_path=str(target.resolve()),
            bundle_hash=bundle.bundle_hash,
            schema_version=bundle.schema_version,
        )

    def _write_and_verify(
        self,
        bundle: AuditBundle,
        target: Path,
        *,
        artifact_root: Path,
    ) -> None:
        write_audit_bundle(target, bundle)
        report = verify_audit_bundle_file(
            target,
            artifact_root=artifact_root,
        )
        if not report.verified:
            codes = ", ".join(report.error_codes)
            raise AuditBundleError(
                f"exported audit bundle failed verification: {codes}",
                code="audit_verification_failed",
            )

    def verify_pipeline_run(
        self,
        run_id: str,
        *,
        expected_bundle_hash: str | None = None,
    ) -> AuditVerificationReport:
        return verify_pipeline_run_audit(
            self._engine,
            run_id,
            expected_bundle_hash=expected_bundle_hash,
        )

    def verify_local_run(
        self,
        run_id: str,
        *,
        expected_bundle_hash: str | None = None,
    ) -> AuditVerificationReport:
        return verify_local_run_audit(
            self._engine,
            run_id,
            expected_bundle_hash=expected_bundle_hash,
        )

    def verify_bundle(
        self,
        path: Path,
        *,
        artifact_root: Path | None = None,
        expected_bundle_hash: str | None = None,
    ) -> AuditVerificationReport:
        return verify_audit_bundle_file(
            Path(path),
            artifact_root=artifact_root,
            expected_bundle_hash=expected_bundle_hash,
        )


def create_audit_service(settings: Settings | None = None) -> AuditService:
    """Build an audit service backed by the configured database."""
    resolved = settings or get_settings()
    ensure_runtime_dirs(resolved)
    run_migrations(resolved.db.url)
    engine = create_db_engine(resolved.db.url)
    return AuditService(engine=engine, settings=resolved)
