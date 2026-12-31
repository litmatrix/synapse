"""Safe deletion dry-run manifests, state-bound tokens, and cascade audit."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import or_, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from synapse.core.audit import sha256_json
from synapse.db import models as _models  # noqa: F401 - register ORM metadata
from synapse.db.base import Base
from synapse.db.engine import session_scope

DELETION_DRY_RUN_SCHEMA_VERSION: Literal["deletion-dry-run-v1"] = "deletion-dry-run-v1"
DELETION_AUDIT_SCHEMA_VERSION: Literal["deletion-audit-v1"] = "deletion-audit-v1"

DeletionTargetKind = Literal["collection", "saved_paper", "tag", "note", "run", "local_run"]
_ALLOWED_TARGETS = frozenset({"collection", "saved_paper", "tag", "note", "run", "local_run"})
_MODEL_BY_TABLE: dict[str, type[Any]] = {
    mapper.class_.__tablename__: mapper.class_ for mapper in Base.registry.mappers
}


class DeletionError(Exception):
    """Structured deletion safety failure."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        details: Mapping[str, Any] | None = None,
        manifest: DeletionDryRun | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = dict(details or {})
        self.manifest = manifest


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DeletionTarget(_StrictModel):
    kind: DeletionTargetKind
    id: str
    label: str
    operation: Literal["hard_delete"] = "hard_delete"


class DeletionTableImpact(_StrictModel):
    table: str
    count: int = Field(ge=0)
    row_ids: list[str] = Field(default_factory=list)


class DeletionDryRun(_StrictModel):
    schema_version: Literal["deletion-dry-run-v1"] = DELETION_DRY_RUN_SCHEMA_VERSION
    target: DeletionTarget
    affected: list[DeletionTableImpact] = Field(default_factory=list)
    retained: list[DeletionTableImpact] = Field(default_factory=list)
    affected_total: int = 0
    retained_total: int = 0
    state_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    confirmation_token: str
    blocked_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class DeletionAudit(_StrictModel):
    schema_version: Literal["deletion-audit-v1"] = DELETION_AUDIT_SCHEMA_VERSION
    target: DeletionTarget
    deleted: bool = True
    removed: list[DeletionTableImpact] = Field(default_factory=list)
    retained: list[DeletionTableImpact] = Field(default_factory=list)
    affected_total: int = 0
    retained_total: int = 0
    state_fingerprint: str
    foreign_key_check_passed: bool = True
    orphan_check_passed: bool = True
    artifacts_removed: list[str] = Field(default_factory=list)
    executed_at: str


def _ids(
    session: Session,
    table: str,
    where: Any | None = None,
) -> list[str]:
    model = _MODEL_BY_TABLE[table]
    pk_columns = list(model.__table__.primary_key.columns)
    stmt = select(*pk_columns)
    if where is not None:
        stmt = stmt.where(where)
    identifiers: list[str] = []
    for row in session.execute(stmt).all():
        values = [value.isoformat() if hasattr(value, "isoformat") else value for value in row]
        identifiers.append(":".join(str(value) for value in values))
    identifiers.sort()
    return identifiers


def _impact(table: str, ids: list[str]) -> DeletionTableImpact | None:
    if not ids:
        return None
    return DeletionTableImpact(table=table, count=len(ids), row_ids=ids)


def _build_impacts(
    items: list[DeletionTableImpact | None],
) -> list[DeletionTableImpact]:
    return [item for item in items if item is not None]


def _collect_impacts(
    session: Session,
    kind: str,
    target_id: str,
) -> tuple[
    str,
    list[DeletionTableImpact],
    list[DeletionTableImpact],
    list[str],
    list[str],
]:
    affected: list[DeletionTableImpact | None] = []
    retained: list[DeletionTableImpact | None] = []
    warnings: list[str] = []
    artifacts: list[str] = []

    if kind == "collection":
        collection = session.get(_models.Collection, target_id)
        if collection is None:
            raise DeletionError(
                f"collection not found: {target_id}",
                code="delete_target_not_found",
                details={"kind": kind, "id": target_id},
            )
        label = collection.name
        memberships = _ids(
            session,
            "collection_papers",
            _models.CollectionPaper.collection_id == target_id,
        )
        saved_ids = sorted(
            {
                str(value)
                for value in session.scalars(
                    select(_models.CollectionPaper.saved_paper_id).where(
                        _models.CollectionPaper.collection_id == target_id
                    )
                )
            }
        )
        tag_ids = sorted(
            {
                str(value)
                for value in session.scalars(
                    select(_models.CollectionTag.tag_id).where(
                        _models.CollectionTag.collection_id == target_id
                    )
                )
            }
        )
        claim_ids = _ids(
            session,
            "ledger_claims",
            _models.LedgerClaim.collection_id == target_id,
        )
        claim_evidence_ids: list[str] = []
        claim_link_ids: list[str] = []
        claim_event_ids: list[str] = []
        if claim_ids:
            claim_evidence_ids = _ids(
                session,
                "ledger_claim_evidence",
                _models.LedgerClaimEvidence.ledger_claim_id.in_(claim_ids),
            )
            claim_link_ids = _ids(
                session,
                "ledger_claim_links",
                _models.LedgerClaimLink.ledger_claim_id.in_(claim_ids),
            )
            claim_event_ids = _ids(
                session,
                "ledger_claim_status_events",
                _models.LedgerClaimStatusEvent.ledger_claim_id.in_(claim_ids),
            )
        note_filter = (
            or_(
                _models.Note.collection_id == target_id,
                _models.Note.ledger_claim_id.in_(claim_ids),
            )
            if claim_ids
            else _models.Note.collection_id == target_id
        )
        alert_baseline_ids = _ids(
            session,
            "alert_baselines",
            _models.AlertBaseline.collection_id == target_id,
        )
        alert_comparison_ids = _ids(
            session,
            "alert_comparisons",
            or_(
                _models.AlertComparison.collection_id == target_id,
                _models.AlertComparison.baseline_id.in_(alert_baseline_ids),
            )
            if alert_baseline_ids
            else _models.AlertComparison.collection_id == target_id,
        )
        alert_record_ids = _ids(
            session,
            "alert_records",
            or_(
                _models.AlertRecord.collection_id == target_id,
                _models.AlertRecord.baseline_id.in_(alert_baseline_ids),
                _models.AlertRecord.comparison_id.in_(alert_comparison_ids),
            )
            if alert_baseline_ids or alert_comparison_ids
            else _models.AlertRecord.collection_id == target_id,
        )
        affected.extend(
            [
                _impact("collections", [target_id]),
                _impact("collection_papers", memberships),
                _impact(
                    "collection_tags",
                    _ids(
                        session,
                        "collection_tags",
                        _models.CollectionTag.collection_id == target_id,
                    ),
                ),
                _impact("ledger_claims", claim_ids),
                _impact("ledger_claim_evidence", claim_evidence_ids),
                _impact("ledger_claim_links", claim_link_ids),
                _impact("ledger_claim_status_events", claim_event_ids),
                _impact(
                    "notes",
                    _ids(
                        session,
                        "notes",
                        note_filter,
                    ),
                ),
                _impact(
                    "collection_runs",
                    _ids(
                        session,
                        "collection_runs",
                        _models.CollectionRun.collection_id == target_id,
                    ),
                ),
                _impact(
                    "collection_local_runs",
                    _ids(
                        session,
                        "collection_local_runs",
                        _models.CollectionLocalRun.collection_id == target_id,
                    ),
                ),
                _impact("alert_records", alert_record_ids),
                _impact("alert_comparisons", alert_comparison_ids),
                _impact("alert_baselines", alert_baseline_ids),
            ]
        )
        retained.extend(
            [
                _impact("saved_papers", saved_ids),
                _impact("tags", tag_ids),
                _impact(
                    "library_import_jobs",
                    _ids(
                        session,
                        "library_import_jobs",
                        _models.LibraryImportJob.collection_id == target_id,
                    ),
                ),
            ]
        )
    elif kind == "saved_paper":
        saved = session.get(_models.SavedPaper, target_id)
        if saved is None:
            raise DeletionError(
                f"saved paper not found: {target_id}",
                code="delete_target_not_found",
                details={"kind": kind, "id": target_id},
            )
        paper = session.get(_models.Paper, saved.paper_id)
        label = paper.title if paper is not None else str(saved.paper_id)
        collection_ids = sorted(
            {
                str(value)
                for value in session.scalars(
                    select(_models.CollectionPaper.collection_id).where(
                        _models.CollectionPaper.saved_paper_id == target_id
                    )
                )
            }
        )
        tag_ids = sorted(
            {
                str(value)
                for value in session.scalars(
                    select(_models.SavedPaperTag.tag_id).where(
                        _models.SavedPaperTag.saved_paper_id == target_id
                    )
                )
            }
        )
        affected.extend(
            [
                _impact("saved_papers", [target_id]),
                _impact(
                    "collection_papers",
                    _ids(
                        session,
                        "collection_papers",
                        _models.CollectionPaper.saved_paper_id == target_id,
                    ),
                ),
                _impact(
                    "saved_paper_tags",
                    _ids(
                        session,
                        "saved_paper_tags",
                        _models.SavedPaperTag.saved_paper_id == target_id,
                    ),
                ),
                _impact(
                    "notes",
                    _ids(
                        session,
                        "notes",
                        _models.Note.saved_paper_id == target_id,
                    ),
                ),
                _impact(
                    "ledger_claim_links",
                    _ids(
                        session,
                        "ledger_claim_links",
                        _models.LedgerClaimLink.saved_paper_id == target_id,
                    ),
                ),
            ]
        )
        retained.extend(
            [
                _impact("collections", collection_ids),
                _impact("tags", tag_ids),
                _impact("papers", [str(saved.paper_id)]),
            ]
        )
    elif kind == "tag":
        tag = session.get(_models.Tag, target_id)
        if tag is None:
            raise DeletionError(
                f"tag not found: {target_id}",
                code="delete_target_not_found",
                details={"kind": kind, "id": target_id},
            )
        label = tag.name
        saved_ids = sorted(
            {
                str(value)
                for value in session.scalars(
                    select(_models.SavedPaperTag.saved_paper_id).where(
                        _models.SavedPaperTag.tag_id == target_id
                    )
                )
            }
        )
        collection_ids = sorted(
            {
                str(value)
                for value in session.scalars(
                    select(_models.CollectionTag.collection_id).where(
                        _models.CollectionTag.tag_id == target_id
                    )
                )
            }
        )
        affected.extend(
            [
                _impact("tags", [target_id]),
                _impact(
                    "saved_paper_tags",
                    _ids(
                        session,
                        "saved_paper_tags",
                        _models.SavedPaperTag.tag_id == target_id,
                    ),
                ),
                _impact(
                    "collection_tags",
                    _ids(
                        session,
                        "collection_tags",
                        _models.CollectionTag.tag_id == target_id,
                    ),
                ),
            ]
        )
        retained.extend(
            [
                _impact("saved_papers", saved_ids),
                _impact("collections", collection_ids),
            ]
        )
    elif kind == "note":
        note = session.get(_models.Note, target_id)
        if note is None:
            raise DeletionError(
                f"note not found: {target_id}",
                code="delete_target_not_found",
                details={"kind": kind, "id": target_id},
            )
        label = note.title or target_id
        affected.append(_impact("notes", [target_id]))
    elif kind == "run":
        run = session.get(_models.Run, target_id)
        if run is None:
            raise DeletionError(
                f"run not found: {target_id}",
                code="delete_target_not_found",
                details={"kind": kind, "id": target_id},
            )
        label = f"{run.entity_a_text} -> {run.entity_c_text}"
        paper_ids = sorted(
            {
                str(value)
                for value in session.scalars(
                    select(_models.RunPaper.paper_id).where(_models.RunPaper.run_id == target_id)
                )
            }
        )
        llm_ids = _ids(session, "llm_calls", _models.LLMCall.run_id == target_id)
        affected.extend(
            [
                _impact("runs", [target_id]),
                _impact(
                    "run_papers",
                    _ids(
                        session,
                        "run_papers",
                        _models.RunPaper.run_id == target_id,
                    ),
                ),
                _impact(
                    "run_bridges",
                    _ids(
                        session,
                        "run_bridges",
                        _models.RunBridge.run_id == target_id,
                    ),
                ),
                _impact(
                    "bridge_paths",
                    _ids(
                        session,
                        "bridge_paths",
                        _models.BridgePathRow.run_id == target_id,
                    ),
                ),
                _impact(
                    "hypotheses",
                    _ids(
                        session,
                        "hypotheses",
                        _models.Hypothesis.run_id == target_id,
                    ),
                ),
                _impact(
                    "citation_edges",
                    _ids(
                        session,
                        "citation_edges",
                        _models.CitationEdge.run_id == target_id,
                    ),
                ),
                _impact(
                    "discovery_paths",
                    _ids(
                        session,
                        "discovery_paths",
                        _models.DiscoveryPath.run_id == target_id,
                    ),
                ),
                _impact(
                    "similar_work_candidates",
                    _ids(
                        session,
                        "similar_work_candidates",
                        _models.SimilarWorkCandidate.run_id == target_id,
                    ),
                ),
                _impact(
                    "notes",
                    _ids(
                        session,
                        "notes",
                        _models.Note.run_id == target_id,
                    ),
                ),
                _impact(
                    "collection_runs",
                    _ids(
                        session,
                        "collection_runs",
                        _models.CollectionRun.run_id == target_id,
                    ),
                ),
                _impact(
                    "ledger_claim_links",
                    _ids(
                        session,
                        "ledger_claim_links",
                        or_(
                            _models.LedgerClaimLink.run_id == target_id,
                            _models.LedgerClaimLink.hypothesis_id.in_(
                                select(_models.Hypothesis.id).where(
                                    _models.Hypothesis.run_id == target_id
                                )
                            ),
                        ),
                    ),
                ),
            ]
        )
        retained.extend(
            [
                _impact("papers", paper_ids),
                _impact("llm_calls", llm_ids),
            ]
        )
        if run.audit_bundle_path:
            artifacts.append(run.audit_bundle_path)
    elif kind == "local_run":
        local_run = session.get(_models.LocalRun, target_id)
        if local_run is None:
            raise DeletionError(
                f"local run not found: {target_id}",
                code="delete_target_not_found",
                details={"kind": kind, "id": target_id},
            )
        label = local_run.query
        document_ids = [int(value) for value in (local_run.document_ids or [])]
        collection_ids = sorted(
            {
                str(value)
                for value in session.scalars(
                    select(_models.CollectionLocalRun.collection_id).where(
                        _models.CollectionLocalRun.local_run_id == target_id
                    )
                )
            }
        )
        job_ids: list[str] = []
        if document_ids:
            job_ids = _ids(
                session,
                "ingestion_jobs",
                _models.IngestionJob.document_id.in_(document_ids),
            )
        affected.extend(
            [
                _impact("local_runs", [target_id]),
                _impact(
                    "notes",
                    _ids(
                        session,
                        "notes",
                        _models.Note.local_run_id == target_id,
                    ),
                ),
                _impact(
                    "collection_local_runs",
                    _ids(
                        session,
                        "collection_local_runs",
                        _models.CollectionLocalRun.local_run_id == target_id,
                    ),
                ),
                _impact(
                    "ledger_claim_links",
                    _ids(
                        session,
                        "ledger_claim_links",
                        _models.LedgerClaimLink.local_run_id == target_id,
                    ),
                ),
            ]
        )
        retained.extend(
            [
                _impact("papers", [str(value) for value in sorted(document_ids)]),
                _impact("ingestion_jobs", job_ids),
                _impact("collections", collection_ids),
            ]
        )
        for path in (
            local_run.report_json_path,
            local_run.report_markdown_path,
            local_run.audit_bundle_path,
        ):
            if path:
                artifacts.append(path)
    else:
        raise DeletionError(
            f"unsupported deletion target kind: {kind}",
            code="invalid_argument",
            details={"kind": kind},
        )

    if kind == "run":
        warnings.append("run artifacts are retained unless delete_artifacts is requested")
    if kind == "local_run":
        warnings.append("local corpus documents, ingestion jobs, and artifacts are retained")
    return label, _build_impacts(affected), _build_impacts(retained), artifacts, warnings


def _state_fingerprint(
    target: DeletionTarget,
    affected: list[DeletionTableImpact],
    retained: list[DeletionTableImpact],
) -> str:
    payload = {
        "operation": target.operation,
        "target": target.model_dump(mode="json"),
        "affected": [item.model_dump(mode="json") for item in affected],
        "retained": [item.model_dump(mode="json") for item in retained],
    }
    return sha256_json(payload)


def _token_for(fingerprint: str, target: DeletionTarget) -> str:
    signature = sha256_json(
        {
            "operation": target.operation,
            "kind": target.kind,
            "id": target.id,
            "state_fingerprint": fingerprint,
        }
    )
    return f"dd1.{fingerprint}.{signature}"


def _build_manifest(
    session: Session,
    target_kind: str,
    target_id: str,
) -> tuple[DeletionDryRun, list[str]]:
    if target_kind not in _ALLOWED_TARGETS:
        raise DeletionError(
            f"unsupported deletion target kind: {target_kind}",
            code="invalid_argument",
            details={"kind": target_kind},
        )
    label, affected, retained, artifacts, warnings = _collect_impacts(
        session, target_kind, target_id
    )
    target = DeletionTarget(kind=target_kind, id=target_id, label=label)  # type: ignore[arg-type]
    fingerprint = _state_fingerprint(target, affected, retained)
    manifest = DeletionDryRun(
        target=target,
        affected=affected,
        retained=retained,
        affected_total=sum(item.count for item in affected),
        retained_total=sum(item.count for item in retained),
        state_fingerprint=fingerprint,
        confirmation_token=_token_for(fingerprint, target),
        blocked_reasons=[],
        warnings=warnings,
    )
    return manifest, artifacts


def prepare_delete(engine: Engine, target_kind: str, target_id: str) -> DeletionDryRun:
    """Build a deterministic dry-run deletion manifest and confirmation token."""
    with session_scope(engine) as session:
        manifest, _ = _build_manifest(session, target_kind, target_id)
        return manifest


def _verify_token(manifest: DeletionDryRun, token: str | None) -> None:
    if token is None or not token.strip():
        raise DeletionError(
            "confirmation token is required for hard delete; run dry-run first",
            code="confirmation_required",
            manifest=manifest,
            details={"confirmation_token": manifest.confirmation_token},
        )
    parts = token.strip().split(".")
    if len(parts) != 3 or parts[0] != "dd1":
        raise DeletionError(
            "invalid confirmation token",
            code="invalid_confirmation_token",
            manifest=manifest,
        )
    token_fingerprint, signature = parts[1], parts[2]
    if token_fingerprint != manifest.state_fingerprint:
        raise DeletionError(
            "target state changed since dry-run; prepare a new manifest",
            code="stale_dry_run",
            manifest=manifest,
            details={"current_confirmation_token": manifest.confirmation_token},
        )
    expected = _token_for(manifest.state_fingerprint, manifest.target)
    if token != expected or signature != expected.split(".")[2]:
        raise DeletionError(
            "invalid confirmation token",
            code="invalid_confirmation_token",
            manifest=manifest,
        )


def _foreign_key_violations(session: Session) -> list[dict[str, Any]]:
    bind = session.get_bind()
    if bind.dialect.name != "sqlite":
        return []
    rows = session.execute(text("PRAGMA foreign_key_check")).all()
    return [
        {
            "table": str(row[0]),
            "rowid": str(row[1]),
            "parent": str(row[2]),
            "fkid": str(row[3]),
        }
        for row in rows
    ]


def _delete_artifacts(paths: list[str]) -> list[str]:
    removed: list[str] = []
    for raw in sorted(set(paths)):
        path = Path(raw)
        try:
            if path.is_file():
                path.unlink()
                removed.append(str(path))
        except OSError:
            continue
    return removed


def execute_delete(
    engine: Engine,
    target_kind: str,
    target_id: str,
    confirmation_token: str | None,
    *,
    delete_artifacts: bool = False,
) -> DeletionAudit:
    """Execute an audited hard delete bound to a fresh dry-run token."""
    artifacts_to_delete: list[str] = []
    with session_scope(engine) as session:
        manifest, artifacts = _build_manifest(session, target_kind, target_id)
        _verify_token(manifest, confirmation_token)
        model = _MODEL_BY_TABLE.get(
            {
                "collection": "collections",
                "saved_paper": "saved_papers",
                "tag": "tags",
                "note": "notes",
                "run": "runs",
                "local_run": "local_runs",
            }[target_kind]
        )
        if model is None:
            raise DeletionError(
                f"unsupported deletion target kind: {target_kind}",
                code="invalid_argument",
            )
        target = session.get(model, target_id)
        if target is None:
            raise DeletionError(
                f"target disappeared before delete: {target_kind} {target_id}",
                code="stale_dry_run",
                manifest=manifest,
            )
        session.delete(target)
        session.flush()
        violations = _foreign_key_violations(session)
        if violations:
            raise DeletionError(
                "foreign key consistency check failed after delete",
                code="orphan_rows_detected",
                details={"violations": violations},
            )
        if session.get(model, target_id) is not None:
            raise DeletionError(
                "delete target still exists after cascade",
                code="orphan_rows_detected",
            )
        if delete_artifacts:
            artifacts_to_delete = artifacts
    removed_artifacts = _delete_artifacts(artifacts_to_delete)
    return DeletionAudit(
        target=manifest.target,
        removed=manifest.affected,
        retained=manifest.retained,
        affected_total=manifest.affected_total,
        retained_total=manifest.retained_total,
        state_fingerprint=manifest.state_fingerprint,
        foreign_key_check_passed=True,
        orphan_check_passed=True,
        artifacts_removed=removed_artifacts,
        executed_at=datetime.now(UTC).isoformat(),
    )


class DeletionService:
    """Service wrapper for dry-run deletion manifests and audited execution."""

    def __init__(self, *, engine: Engine) -> None:
        self._engine = engine

    def close(self) -> None:
        self._engine.dispose()

    def prepare_delete(self, target_kind: str, target_id: str) -> DeletionDryRun:
        return prepare_delete(self._engine, target_kind, target_id)

    def execute_delete(
        self,
        target_kind: str,
        target_id: str,
        confirmation_token: str | None,
        *,
        delete_artifacts: bool = False,
    ) -> DeletionAudit:
        return execute_delete(
            self._engine,
            target_kind,
            target_id,
            confirmation_token,
            delete_artifacts=delete_artifacts,
        )


__all__ = [
    "DELETION_AUDIT_SCHEMA_VERSION",
    "DELETION_DRY_RUN_SCHEMA_VERSION",
    "DeletionAudit",
    "DeletionDryRun",
    "DeletionError",
    "DeletionService",
    "DeletionTableImpact",
    "DeletionTarget",
    "execute_delete",
    "prepare_delete",
]
