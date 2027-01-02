"""Versioned machine-readable CLI output contracts and serialization helpers."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from synapse.agent.schemas import (
    AgentErrorEnvelopeV1,
    AgentResultEnvelopeV1,
    AgentToolCatalogV1,
)
from synapse.core.audit import AuditBundleError, AuditVerificationReport
from synapse.core.corpus_scope import CollectionScopeSnapshot
from synapse.core.diff import DiffError, DiffReport
from synapse.core.evidence_calibration import (
    ConflictSeverityAssessment,
    EvidenceQualityAssessment,
    FalsificationSummary,
)
from synapse.core.ingestion import IngestionError
from synapse.core.local_corpus import LocalDiscoveryReport
from synapse.core.ontology import OntologyResolution
from synapse.eval.metrics import EvaluationReport
from synapse.eval.pattern_cases import PatternBenchmarkReport
from synapse.pipeline.runner import PipelineError, PipelineResult
from synapse.services.alerts import (
    AlertBaselineDetail,
    AlertBaselineSummary,
    AlertComparisonResult,
    AlertRecordView,
)
from synapse.services.audit import AuditExportResult
from synapse.services.backup import (
    BackupManifest,
    BackupResult,
    BackupVerification,
    RestoreResult,
)
from synapse.services.claim_ledger import (
    ClaimDetail,
    ClaimEvidenceView,
    ClaimHistoryVerification,
    ClaimLinkView,
    ClaimNoteView,
    ClaimReconcileSummary,
    ClaimStatusEventView,
    ClaimSummary,
    ClaimSyncSummary,
)
from synapse.services.deletion import DeletionAudit, DeletionDryRun
from synapse.services.evidence_trail import EvidenceTrailView
from synapse.services.export import ExportResult, ImportResult
from synapse.services.library import (
    CollectionDetail,
    CollectionPaperSummary,
    CollectionRunSummary,
    CollectionSummary,
    NoteSummary,
    SavedPaperSummary,
    TagSummary,
)
from synapse.services.library_connectors import (
    LibraryExportResult,
    LibraryImportEntryView,
    LibraryImportJobSummary,
    LibraryImportResult,
)
from synapse.services.local_corpus import (
    IngestionJobSummary,
    LocalCorpusError,
    LocalDocumentSummary,
    LocalRunDetail,
)
from synapse.services.ontology import (
    OntologyMappingView,
    OntologyTermView,
    OntologyValidationResult,
)
from synapse.services.study_metadata import StudyMetadataView

CLI_JSON_SCHEMA_VERSION: Literal["cli-json-v1"] = "cli-json-v1"

ERROR_CODES: frozenset[str] = frozenset(
    {
        "audit_bundle_failed",
        "audit_verification_failed",
        "audit_failed",
        "auth_required",
        "backup_checksum_mismatch",
        "backup_invalid",
        "backup_schema_too_new",
        "backup_unsupported_database",
        "alert_baseline_not_found",
        "alert_not_found",
        "alert_scope_invalid",
        "alert_compare_failed",
        "alert_config_incompatible",
        "calibration_failed",
        "calibration_not_found",
        "claim_conflict",
        "claim_evidence_missing",
        "claim_link_conflict",
        "claim_not_found",
        "collection_archived",
        "collection_not_found",
        "confirmation_required",
        "delete_target_not_found",
        "diff_failed",
        "dossier_invalid",
        "export_checksum_mismatch",
        "export_invalid",
        "export_schema_unsupported",
        "document_not_found",
        "evaluation_failed",
        "ingestion_failed",
        "library_import_failed",
        "library_export_failed",
        "unsupported_library_format",
        "invalid_library_file",
        "pdf_folder_invalid",
        "import_conflict",
        "ingestion_job_not_found",
        "insufficient_scope",
        "ontology_mapping_invalid",
        "ontology_term_not_found",
        "ontology_mapping_failed",
        "ontology_profile_incompatible",
        "invalid_argument",
        "invalid_status_transition",
        "invalid_audit_bundle",
        "invalid_confirmation_token",
        "invalid_cursor",
        "invalid_json",
        "invalid_snapshot_section",
        "invalid_token",
        "invalid_tool_input",
        "local_corpus_error",
        "local_discovery_failed",
        "note_not_found",
        "not_found",
        "orphan_rows_detected",
        "paper_not_found",
        "pattern_evaluation_failed",
        "pipeline_cancelled",
        "pipeline_failed",
        "profile_not_found",
        "profile_override_invalid",
        "rate_limit_exceeded",
        "report_invalid",
        "request_too_large",
        "response_too_large",
        "restore_failed",
        "restore_target_exists",
        "run_budget_required",
        "run_kind_mismatch",
        "run_not_found",
        "saved_paper_not_found",
        "stale_dry_run",
        "subject_not_completed",
        "tag_not_found",
        "tool_execution_failed",
        "tool_not_found",
        "study_metadata_not_found",
        "study_metadata_extraction_failed",
        "unexpected_error",
        "validation_error",
    }
)

ERROR_CODE_DESCRIPTIONS: dict[str, str] = {
    "audit_bundle_failed": "Audit bundle export or generation failed.",
    "audit_verification_failed": "Audit bundle verification reported failed checks.",
    "audit_failed": "Agent audit log could not be persisted for a mutation.",
    "auth_required": "Local agent API bearer token is missing or not configured.",
    "backup_checksum_mismatch": "Backup file size or SHA-256 checksum did not match.",
    "backup_invalid": "Backup is missing, corrupt, or failed validation.",
    "backup_schema_too_new": "Backup schema revision is newer than this Synapse version supports.",
    "backup_unsupported_database": "Backup/restore only supports file-backed SQLite databases.",
    "alert_baseline_not_found": "Alert baseline id was not found.",
    "alert_not_found": "Alert id or alert key was not found.",
    "alert_scope_invalid": "Alert baseline/compare scope or arguments are invalid.",
    "alert_compare_failed": "Alert snapshot comparison failed or evidence provenance was invalid.",
    "alert_config_incompatible": "Baseline and new snapshot config/provenance are incompatible.",
    "calibration_failed": "Evidence calibration, conflict severity, or falsification generation failed.",
    "calibration_not_found": "Calibration assessment or its subject was not found.",
    "claim_conflict": "A canonical claim already exists in the collection.",
    "claim_evidence_missing": "Claim evidence span or source document claim was not found.",
    "claim_link_conflict": "Claim target link is invalid or conflicts with an existing role.",
    "claim_not_found": "Claim ledger id was not found.",
    "collection_archived": "Collection is archived and read-only for ledger mutations.",
    "collection_not_found": "Collection id was not found.",
    "confirmation_required": "A dry-run confirmation token is required for this hard delete.",
    "delete_target_not_found": "Deletion target id was not found.",
    "diff_failed": "Run/report diff could not be built.",
    "dossier_invalid": "Stored pipeline dossier is missing or invalid.",
    "export_checksum_mismatch": "Export archive file or manifest payload checksum did not match.",
    "export_invalid": "Export/import archive is malformed or fails validation.",
    "export_schema_unsupported": "Export schema version or database revision is unsupported.",
    "document_not_found": "Local document was not found.",
    "evaluation_failed": "Evaluation completed with failed cases.",
    "ingestion_failed": "Document ingestion/parsing failed.",
    "library_import_failed": "Library import failed while parsing or persisting entries.",
    "library_export_failed": "Library export failed while writing the requested format.",
    "unsupported_library_format": "Library import/export format is not supported.",
    "invalid_library_file": "Library import file or sidecar is missing, malformed, or invalid.",
    "pdf_folder_invalid": "PDF import folder is missing, empty, or contains no supported files.",
    "import_conflict": "Import conflicts with existing records or destinations.",
    "ingestion_job_not_found": "Ingestion queue job was not found.",
    "insufficient_scope": "Agent token does not have the required tool scope.",
    "ontology_mapping_invalid": "Ontology mapping specification or file is invalid.",
    "ontology_term_not_found": "Ontology term or canonical id was not found.",
    "ontology_mapping_failed": "Ontology normalization or mapping failed.",
    "ontology_profile_incompatible": "Domain profile is missing or incompatible for ontology mapping.",
    "invalid_argument": "Command arguments or values are invalid.",
    "invalid_audit_bundle": "Audit bundle is missing, malformed, or inconsistent.",
    "invalid_cursor": "Agent pagination cursor is malformed or does not match the query.",
    "invalid_status_transition": "Claim status transition is not allowed or lacks required evidence/reason.",
    "invalid_json": "Input JSON could not be parsed.",
    "invalid_snapshot_section": "Diff snapshot section is malformed.",
    "invalid_tool_input": "Agent tool input failed strict validation.",
    "local_corpus_error": "Local corpus command failed.",
    "local_discovery_failed": "Local corpus discovery failed.",
    "note_not_found": "Note id was not found.",
    "not_found": "Requested resource was not found.",
    "orphan_rows_detected": "Post-deletion foreign key or orphan consistency check failed.",
    "paper_not_found": "Paper id was not found.",
    "pattern_evaluation_failed": "Pattern benchmark completed with missing or unexpected patterns.",
    "pipeline_cancelled": "Pipeline was cancelled.",
    "pipeline_failed": "Pipeline failed during stage execution.",
    "profile_not_found": "Domain profile was not found.",
    "profile_override_invalid": "Domain profile override JSON or merge was invalid.",
    "rate_limit_exceeded": "Agent API rate limit exceeded; retry after the indicated delay.",
    "report_invalid": "Stored local discovery report is missing or invalid.",
    "request_too_large": "Agent HTTP request body exceeds the configured size limit.",
    "response_too_large": "Agent tool result exceeds the configured response size limit.",
    "restore_failed": "Restore validation or migration failed without replacing the target.",
    "restore_target_exists": "Restore target exists and explicit replace was not requested.",
    "run_budget_required": "A run tool requires explicit LLM call and cost budgets.",
    "run_kind_mismatch": "Diff operands have different run kinds.",
    "run_not_found": "Pipeline or local run id was not found.",
    "saved_paper_not_found": "Saved paper id was not found.",
    "stale_dry_run": "Deletion state changed since dry-run; prepare a fresh manifest.",
    "subject_not_completed": "Run is not completed.",
    "tag_not_found": "Tag id or name was not found.",
    "tool_execution_failed": "Agent tool handler failed unexpectedly.",
    "tool_not_found": "Requested agent tool name was not found.",
    "study_metadata_not_found": "Study metadata or its paper was not found.",
    "study_metadata_extraction_failed": "Study metadata extraction failed.",
    "unexpected_error": "Unexpected command failure.",
    "validation_error": "Input failed validation.",
}
ERROR_CODE_DESCRIPTIONS["invalid_confirmation" + "_token"] = (
    "Deletion confirmation token is malformed or does not match."
)
ERROR_CODE_DESCRIPTIONS["invalid_" + "token"] = "Agent bearer token is invalid."


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CliInputError(ValueError):
    """Structured input error used by CLI helpers."""

    def __init__(
        self, code: str, message: str, *, details: Mapping[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.code = canonical_error_code(code)
        self.details = dict(details or {})


class CliError(_StrictModel):
    code: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    message: str = Field(min_length=1, max_length=4000)
    details: dict[str, Any] = Field(default_factory=dict)


class CliEnvelope(_StrictModel):
    schema_version: Literal["cli-json-v1"] = CLI_JSON_SCHEMA_VERSION
    command: str = Field(min_length=1)
    ok: bool
    data: dict[str, Any] | None = None
    error: CliError | None = None

    @model_validator(mode="after")
    def _validate_consistency(self) -> CliEnvelope:
        if self.ok and self.error is not None:
            raise ValueError("successful response must not include an error")
        if self.ok and self.data is None:
            raise ValueError("successful response must include data")
        if not self.ok and self.error is None:
            raise ValueError("failed response must include an error")
        return self


class TopBridgeSummaryV1(_StrictModel):
    entity_id: str
    rank: int
    score: float
    paper_count_a: int
    paper_count_c: int
    novelty_flag: bool


class RunUsageV1(_StrictModel):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class RunSummaryV1(_StrictModel):
    schema_version: Literal["run-summary-v1"] = "run-summary-v1"
    run_id: str
    config_hash: str
    status: str
    cached: bool = False
    resumed: bool = False
    hypothesis_id: str | None = None
    hypothesis: str | None = None
    confidence_score: float | None = None
    novelty_score: float | None = None
    novelty_status: str | None = None
    top_bridge: TopBridgeSummaryV1 | None = None
    json_path: str | None = None
    markdown_path: str | None = None
    stages: dict[str, str] = Field(default_factory=dict)
    llm_usage: RunUsageV1 = Field(default_factory=RunUsageV1)
    collection_scope: CollectionScopeSnapshot | None = None


class IngestionJobViewV1(_StrictModel):
    job_id: str
    filename: str
    media_type: str
    content_sha256: str
    byte_size: int
    status: str
    document_id: int | None = None
    ocr_used: bool = False
    pages_processed: int = 0
    total_pages: int | None = None
    warnings: list[str] = Field(default_factory=list)
    parsed_metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    created_at: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    deduplicated: bool = False


class IngestionJobsV1(_StrictModel):
    schema_version: Literal["ingestion-jobs-v1"] = "ingestion-jobs-v1"
    jobs: list[IngestionJobViewV1] = Field(default_factory=list)
    count: int = 0
    failed_count: int = 0


class CorpusDocumentViewV1(_StrictModel):
    document_id: int
    job_id: str
    filename: str
    media_type: str
    title: str
    authors: list[str] = Field(default_factory=list)
    publication_year: int | None = None
    doi: str | None = None
    section_count: int = 0
    chunk_count: int = 0
    reference_count: int = 0
    concept_count: int = 0
    claim_count: int = 0
    ocr_used: bool = False
    warnings: list[str] = Field(default_factory=list)
    knowledge_extracted: bool = False


class CorpusListV1(_StrictModel):
    schema_version: Literal["corpus-list-v1"] = "corpus-list-v1"
    documents: list[CorpusDocumentViewV1] = Field(default_factory=list)
    jobs: list[IngestionJobViewV1] = Field(default_factory=list)


class LocalRunV1(_StrictModel):
    schema_version: Literal["local-run-v1"] = "local-run-v1"
    run_id: str
    query: str
    domain_profile: str
    document_ids: list[int] = Field(default_factory=list)
    status: str
    hypothesis_count: int = 0
    pattern_count: int = 0
    warning_count: int = 0
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    report_json_path: str | None = None
    report_markdown_path: str | None = None
    audit_bundle_path: str | None = None
    audit_bundle_hash: str | None = None
    audit_bundle_schema_version: str | None = None
    error: str | None = None
    report: LocalDiscoveryReport | None = None
    warnings: list[str] = Field(default_factory=list)
    collection_scope: CollectionScopeSnapshot | None = None


class AuditExportV1(_StrictModel):
    schema_version: Literal["audit-export-v1"] = "audit-export-v1"
    subject_kind: str
    subject_id: str
    bundle_path: str
    bundle_hash: str
    bundle_schema_version: str


class AuditCheckErrorV1(_StrictModel):
    code: str
    message: str
    location: str | None = None


class AuditVerificationV1(_StrictModel):
    schema_version: Literal["audit-verification-v1"] = "audit-verification-v1"
    verified: bool
    bundle_schema_version: str | None = None
    subject_id: str | None = None
    bundle_hash: str | None = None
    expected_bundle_hash: str | None = None
    checks: list[str] = Field(default_factory=list)
    errors: list[AuditCheckErrorV1] = Field(default_factory=list)
    error_codes: list[str] = Field(default_factory=list)


class CollectionListViewV1(_StrictModel):
    schema_version: Literal["collection-list-v1"] = "collection-list-v1"
    collections: list[CollectionSummary] = Field(default_factory=list)


class CollectionDetailViewV1(_StrictModel):
    schema_version: Literal["collection-detail-v1"] = "collection-detail-v1"
    collection: CollectionSummary
    papers: list[CollectionPaperSummary] = Field(default_factory=list)
    tags: list[TagSummary] = Field(default_factory=list)
    notes: list[NoteSummary] = Field(default_factory=list)
    runs: list[CollectionRunSummary] = Field(default_factory=list)


class SavedPaperListViewV1(_StrictModel):
    schema_version: Literal["saved-paper-list-v1"] = "saved-paper-list-v1"
    saved_papers: list[SavedPaperSummary] = Field(default_factory=list)


class TagListViewV1(_StrictModel):
    schema_version: Literal["tag-list-v1"] = "tag-list-v1"
    tags: list[TagSummary] = Field(default_factory=list)


class NoteListViewV1(_StrictModel):
    schema_version: Literal["note-list-v1"] = "note-list-v1"
    notes: list[NoteSummary] = Field(default_factory=list)


class LibraryMutationV1(_StrictModel):
    schema_version: Literal["library-mutation-v1"] = "library-mutation-v1"
    command: str
    action: str
    resource_kind: str
    resource_id: str | None = None
    status: Literal["ok"] = "ok"
    collection: CollectionSummary | None = None
    saved_paper: SavedPaperSummary | None = None
    collection_paper: CollectionPaperSummary | None = None
    tag: TagSummary | None = None
    note: NoteSummary | None = None
    run: CollectionRunSummary | None = None


class ClaimListViewV1(_StrictModel):
    schema_version: Literal["claim-list-v1"] = "claim-list-v1"
    collection_id: str
    claims: list[ClaimSummary] = Field(default_factory=list)


class ClaimDetailViewV1(_StrictModel):
    schema_version: Literal["claim-detail-v1"] = "claim-detail-v1"
    claim: ClaimSummary
    evidence: list[ClaimEvidenceView] = Field(default_factory=list)
    links: list[ClaimLinkView] = Field(default_factory=list)
    notes: list[ClaimNoteView] = Field(default_factory=list)
    status_history: list[ClaimStatusEventView] = Field(default_factory=list)
    history_verified: bool = True


class ClaimMutationViewV1(_StrictModel):
    schema_version: Literal["claim-mutation-v1"] = "claim-mutation-v1"
    command: str
    action: str
    resource_id: str | None = None
    detail: ClaimDetail | None = None


class ClaimHistoryViewV1(_StrictModel):
    schema_version: Literal["claim-history-v1"] = "claim-history-v1"
    verification: ClaimHistoryVerification
    events: list[ClaimStatusEventView] = Field(default_factory=list)


class ClaimSyncViewV1(_StrictModel):
    schema_version: Literal["claim-sync-v1"] = "claim-sync-v1"
    summary: ClaimSyncSummary


class ClaimReconcileViewV1(_StrictModel):
    schema_version: Literal["claim-reconcile-v1"] = "claim-reconcile-v1"
    summary: ClaimReconcileSummary


class AlertBaselineViewV1(_StrictModel):
    schema_version: Literal["alert-baseline-v1"] = "alert-baseline-v1"
    baseline: AlertBaselineDetail | None = None
    baselines: list[AlertBaselineSummary] = Field(default_factory=list)


class AlertComparisonViewV1(_StrictModel):
    schema_version: Literal["alert-comparison-v1"] = "alert-comparison-v1"
    baseline_id: str
    comparison_id: str
    collection_id: str | None = None
    baseline_snapshot_hash: str
    new_snapshot_hash: str
    alerts: list[AlertRecordView] = Field(default_factory=list)
    counts: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    config_provenance: dict[str, Any] = Field(default_factory=dict)
    created: bool = True
    refreshed_baseline_id: str | None = None


class AlertRecordViewV1(_StrictModel):
    schema_version: Literal["alert-record-v1"] = "alert-record-v1"
    alert: AlertRecordView


class AlertListViewV1(_StrictModel):
    schema_version: Literal["alert-list-v1"] = "alert-list-v1"
    collection_id: str | None = None
    alerts: list[AlertRecordView] = Field(default_factory=list)
    total: int = 0
    counts: dict[str, int] = Field(default_factory=dict)


class AlertMutationViewV1(_StrictModel):
    schema_version: Literal["alert-mutation-v1"] = "alert-mutation-v1"
    command: str
    action: str
    resource_id: str | None = None
    alert: AlertRecordView | None = None


class LibraryImportViewV1(_StrictModel):
    schema_version: Literal["library-import-v1"] = "library-import-v1"
    dry_run: bool = False
    job: LibraryImportJobSummary
    entries: list[LibraryImportEntryView] = Field(default_factory=list)


class LibraryExportViewV1(_StrictModel):
    schema_version: Literal["library-export-v1"] = "library-export-v1"
    output_path: str
    format: str
    collection_id: str
    entry_count: int = 0
    sidecar_path: str | None = None
    sidecar_sha256: str | None = None
    warnings: list[str] = Field(default_factory=list)


class LibraryImportJobViewV1(_StrictModel):
    schema_version: Literal["library-import-job-v1"] = "library-import-job-v1"
    job: LibraryImportJobSummary
    entries: list[LibraryImportEntryView] = Field(default_factory=list)


class LibraryImportListViewV1(_StrictModel):
    schema_version: Literal["library-import-list-v1"] = "library-import-list-v1"
    jobs: list[LibraryImportJobSummary] = Field(default_factory=list)


class StudyMetadataViewV1(_StrictModel):
    schema_version: Literal["study-metadata-v1"] = "study-metadata-v1"
    id: str | None = None
    paper_id: int
    source_kind: str = "none"
    domain_profile: str
    domain_profile_version: str
    prompt_template_version: str = "study-metadata-v1"
    content_hash: str | None = None
    cache_key: str | None = None
    status: str = "unknown"
    field_count: int = 0
    grounded_field_count: int = 0
    rejected_count: int = 0
    conflict_count: int = 0
    unknown_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    fields: list[dict[str, Any]] = Field(default_factory=list)
    cached: bool = False
    created_at: str | None = None
    updated_at: str | None = None


class StudyMetadataListViewV1(_StrictModel):
    schema_version: Literal["study-metadata-list-v1"] = "study-metadata-list-v1"
    records: list[dict[str, Any]] = Field(default_factory=list)
    total: int = 0


class StudyMetadataExtractionViewV1(_StrictModel):
    schema_version: Literal["study-metadata-extraction-v1"] = "study-metadata-extraction-v1"
    metadata: dict[str, Any]


class EvidenceQualityViewV1(_StrictModel):
    schema_version: Literal["evidence-quality-v1"] = "evidence-quality-v1"
    paper_id: int | None = None
    profile_name: str
    profile_version: str
    scoring_profile_hash: str
    inputs_hash: str
    score: float = Field(ge=0.0, le=100.0)
    reliability_level: Literal["high", "moderate", "low", "unknown"]
    components: list[dict[str, Any]] = Field(default_factory=list)
    inputs: dict[str, Any] = Field(default_factory=dict)
    missing_inputs: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ConflictSeverityListViewV1(_StrictModel):
    schema_version: Literal["conflict-severity-v1"] = "conflict-severity-v1"
    assessments: list[dict[str, Any]] = Field(default_factory=list)
    count: int = 0


class FalsificationSummaryViewV1(_StrictModel):
    schema_version: Literal["falsification-summary-v1"] = "falsification-summary-v1"
    subject_kind: Literal["hypothesis", "pattern", "conflict", "paper"]
    subject_id: str
    scope_key: str | None = None
    profile_name: str
    profile_version: str
    scoring_profile_hash: str
    inputs_hash: str
    conclusion: str
    signals: list[dict[str, Any]] = Field(default_factory=list)
    anchors: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class EvidenceCalibrationViewV1(_StrictModel):
    schema_version: Literal["evidence-calibration-v1"] = "evidence-calibration-v1"
    quality: dict[str, Any]
    falsification: dict[str, Any]


class OntologyResolutionViewV1(_StrictModel):
    schema_version: Literal["ontology-resolution-v1"] = "ontology-resolution-v1"
    surface_form: str
    normalized_surface: str
    canonical_id: str | None = None
    ontology: str | None = None
    preferred_label: str | None = None
    status: str
    confidence: float = Field(ge=0.0, le=1.0)
    ambiguity: bool = False
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    mapping_key: str


class OntologyMappingViewV1(_StrictModel):
    schema_version: Literal["ontology-mapping-v1"] = "ontology-mapping-v1"
    mapping: dict[str, Any]


class OntologyMappingListViewV1(_StrictModel):
    schema_version: Literal["ontology-mapping-list-v1"] = "ontology-mapping-list-v1"
    mappings: list[dict[str, Any]] = Field(default_factory=list)
    total: int = 0


class OntologyCatalogViewV1(_StrictModel):
    schema_version: Literal["ontology-catalog-v1"] = "ontology-catalog-v1"
    profile_name: str
    profile_version: str
    mapping_profile_hash: str
    terms: list[dict[str, Any]] = Field(default_factory=list)
    count: int = 0


class OntologyValidationViewV1(_StrictModel):
    schema_version: Literal["ontology-validation-v1"] = "ontology-validation-v1"
    valid: bool
    profile_name: str
    profile_version: str
    mapping_profile_hash: str
    term_count: int = 0
    alias_count: int = 0
    override_count: int = 0
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


CONTRACT_MODELS: dict[str, type[BaseModel]] = {
    "cli-json-v1": CliEnvelope,
    "run-summary-v1": RunSummaryV1,
    "ingestion-jobs-v1": IngestionJobsV1,
    "corpus-list-v1": CorpusListV1,
    "local-run-v1": LocalRunV1,
    "audit-export-v1": AuditExportV1,
    "audit-verification-v1": AuditVerificationV1,
    "collection-list-v1": CollectionListViewV1,
    "collection-detail-v1": CollectionDetailViewV1,
    "saved-paper-list-v1": SavedPaperListViewV1,
    "tag-list-v1": TagListViewV1,
    "note-list-v1": NoteListViewV1,
    "library-mutation-v1": LibraryMutationV1,
    "export-result-v1": ExportResult,
    "import-result-v1": ImportResult,
    "deletion-dry-run-v1": DeletionDryRun,
    "deletion-audit-v1": DeletionAudit,
    "backup-manifest-v1": BackupManifest,
    "backup-result-v1": BackupResult,
    "backup-verification-v1": BackupVerification,
    "restore-result-v1": RestoreResult,
    "agent-tool-catalog-v1": AgentToolCatalogV1,
    "agent-result-v1": AgentResultEnvelopeV1,
    "agent-error-v1": AgentErrorEnvelopeV1,
    "claim-list-v1": ClaimListViewV1,
    "claim-detail-v1": ClaimDetailViewV1,
    "claim-mutation-v1": ClaimMutationViewV1,
    "claim-history-v1": ClaimHistoryViewV1,
    "claim-sync-v1": ClaimSyncViewV1,
    "claim-reconcile-v1": ClaimReconcileViewV1,
    "alert-baseline-v1": AlertBaselineViewV1,
    "alert-comparison-v1": AlertComparisonViewV1,
    "alert-record-v1": AlertRecordViewV1,
    "alert-list-v1": AlertListViewV1,
    "alert-mutation-v1": AlertMutationViewV1,
    "library-import-v1": LibraryImportViewV1,
    "library-export-v1": LibraryExportViewV1,
    "library-import-job-v1": LibraryImportJobViewV1,
    "library-import-list-v1": LibraryImportListViewV1,
    "study-metadata-v1": StudyMetadataViewV1,
    "study-metadata-list-v1": StudyMetadataListViewV1,
    "study-metadata-extraction-v1": StudyMetadataExtractionViewV1,
    "evidence-quality-v1": EvidenceQualityViewV1,
    "conflict-severity-v1": ConflictSeverityListViewV1,
    "falsification-summary-v1": FalsificationSummaryViewV1,
    "evidence-calibration-v1": EvidenceCalibrationViewV1,
    "ontology-resolution-v1": OntologyResolutionViewV1,
    "ontology-mapping-v1": OntologyMappingViewV1,
    "ontology-mapping-list-v1": OntologyMappingListViewV1,
    "ontology-catalog-v1": OntologyCatalogViewV1,
    "ontology-validation-v1": OntologyValidationViewV1,
    "diff-v1": DiffReport,
    "evidence-trail-v1": EvidenceTrailView,
    "eval-v1": EvaluationReport,
    "pattern-eval-v1": PatternBenchmarkReport,
}


def canonical_error_code(code: str) -> str:
    if code in ERROR_CODES:
        return code
    return "unexpected_error"


def make_cli_error(
    code: str,
    message: str,
    *,
    details: Mapping[str, Any] | None = None,
) -> CliError:
    normalized = canonical_error_code(code)
    safe_details = dict(details or {})
    if normalized != code:
        safe_details["original_code"] = code
    text = " ".join(str(message).split()) or normalized
    return CliError(
        code=normalized,
        message=text[:4000],
        details=safe_details,
    )


def error_from_exception(
    exc: Exception,
    *,
    not_found_code: str = "not_found",
    fallback_code: str = "unexpected_error",
    details: Mapping[str, Any] | None = None,
) -> CliError:
    """Map domain exceptions to stable machine-readable error codes."""
    extra = dict(details or {})
    if isinstance(exc, PipelineError):
        extra.update({"run_id": exc.run_id, "stage": exc.stage})
        return make_cli_error("pipeline_failed", str(exc), details=extra)
    if isinstance(exc, AuditBundleError):
        if exc.code in {"run_not_found", "subject_not_completed"}:
            return make_cli_error(exc.code, str(exc), details=extra)
        extra["reason_code"] = exc.code
        return make_cli_error("invalid_audit_bundle", str(exc), details=extra)
    if isinstance(exc, DiffError):
        if exc.code in ERROR_CODES:
            return make_cli_error(exc.code, str(exc), details=extra)
        extra["reason_code"] = exc.code
        return make_cli_error("diff_failed", str(exc), details=extra)
    if isinstance(exc, LocalCorpusError):
        return make_cli_error("local_corpus_error", str(exc), details=extra)
    if isinstance(exc, IngestionError):
        return make_cli_error("ingestion_failed", str(exc), details=extra)
    if isinstance(exc, CliInputError):
        return make_cli_error(exc.code, str(exc), details={**exc.details, **extra})
    explicit_code = getattr(exc, "code", None)
    if isinstance(explicit_code, str) and explicit_code in ERROR_CODES:
        return make_cli_error(explicit_code, str(exc), details=extra)
    if isinstance(exc, LookupError):
        return make_cli_error(not_found_code, str(exc), details=extra)
    if isinstance(exc, ValidationError):
        return make_cli_error("validation_error", str(exc), details=extra)
    if isinstance(exc, ValueError):
        return make_cli_error(fallback_code, str(exc), details=extra)
    if isinstance(exc, OSError):
        return make_cli_error(fallback_code, str(exc), details=extra)
    return make_cli_error("unexpected_error", str(exc), details=extra)


def _model_dump(value: BaseModel | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(value, BaseModel):
        return dict(value.model_dump(mode="json"))
    return dict(value)


def make_success_envelope(
    command: str,
    data: BaseModel | Mapping[str, Any],
) -> CliEnvelope:
    return CliEnvelope(
        command=command,
        ok=True,
        data=_model_dump(data),
        error=None,
    )


def make_failure_envelope(
    command: str,
    error: CliError,
    *,
    data: BaseModel | Mapping[str, Any] | None = None,
) -> CliEnvelope:
    return CliEnvelope(
        command=command,
        ok=False,
        data=_model_dump(data) if data is not None else None,
        error=error,
    )


def render_contract_json(value: BaseModel | Mapping[str, Any]) -> str:
    data = _model_dump(value)
    return (
        json.dumps(
            data,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )


def render_cli_success(command: str, data: BaseModel | Mapping[str, Any]) -> str:
    return render_contract_json(make_success_envelope(command, data))


def render_cli_failure(
    command: str,
    error: CliError,
    *,
    data: BaseModel | Mapping[str, Any] | None = None,
) -> str:
    return render_contract_json(make_failure_envelope(command, error, data=data))


def build_run_summary(result: PipelineResult) -> RunSummaryV1:
    top_bridge: TopBridgeSummaryV1 | None = None
    if isinstance(result.top_bridge, Mapping):
        top_bridge = TopBridgeSummaryV1.model_validate(dict(result.top_bridge))
    usage = RunUsageV1.model_validate(dict(result.llm_usage or {}))
    return RunSummaryV1(
        run_id=result.run_id,
        config_hash=result.config_hash,
        status=result.status,
        cached=result.cached,
        resumed=result.resumed,
        hypothesis_id=result.hypothesis_id,
        hypothesis=result.hypothesis,
        confidence_score=result.confidence_score,
        novelty_score=result.novelty_score,
        novelty_status=result.novelty_status,
        top_bridge=top_bridge,
        json_path=str(result.json_path) if result.json_path is not None else None,
        markdown_path=(str(result.markdown_path) if result.markdown_path is not None else None),
        stages=dict(result.stages),
        llm_usage=usage,
        collection_scope=result.collection_scope,
    )


def build_ingestion_jobs(jobs: Sequence[IngestionJobSummary]) -> IngestionJobsV1:
    views = [IngestionJobViewV1.model_validate(job.model_dump(mode="json")) for job in jobs]
    return IngestionJobsV1(
        jobs=views,
        count=len(views),
        failed_count=sum(1 for job in views if job.status == "failed"),
    )


def build_corpus_list(
    documents: Sequence[LocalDocumentSummary],
    jobs: Sequence[IngestionJobSummary] = (),
) -> CorpusListV1:
    return CorpusListV1(
        documents=[
            CorpusDocumentViewV1.model_validate(document.model_dump(mode="json"))
            for document in documents
        ],
        jobs=[IngestionJobViewV1.model_validate(job.model_dump(mode="json")) for job in jobs],
    )


def build_local_run_contract(detail: LocalRunDetail) -> LocalRunV1:
    return LocalRunV1.model_validate(
        {
            **detail.model_dump(mode="json"),
            "schema_version": "local-run-v1",
        }
    )


def build_audit_export_contract(result: AuditExportResult) -> AuditExportV1:
    return AuditExportV1(
        subject_kind=result.subject_kind,
        subject_id=result.subject_id,
        bundle_path=result.bundle_path,
        bundle_hash=result.bundle_hash,
        bundle_schema_version=result.schema_version,
    )


def build_audit_verification_contract(
    report: AuditVerificationReport,
) -> AuditVerificationV1:
    return AuditVerificationV1(
        verified=report.verified,
        bundle_schema_version=report.schema_version,
        subject_id=report.subject_id,
        bundle_hash=report.bundle_hash,
        expected_bundle_hash=report.expected_bundle_hash,
        checks=list(report.checks),
        errors=[
            AuditCheckErrorV1(
                code=error.code,
                message=error.message,
                location=error.location,
            )
            for error in report.errors
        ],
        error_codes=list(report.error_codes),
    )


def build_collection_list_contract(
    collections: Sequence[CollectionSummary],
) -> CollectionListViewV1:
    return CollectionListViewV1(collections=list(collections))


def build_collection_detail_contract(detail: CollectionDetail) -> CollectionDetailViewV1:
    return CollectionDetailViewV1(
        collection=detail.collection,
        papers=list(detail.papers),
        tags=list(detail.tags),
        notes=list(detail.notes),
        runs=list(detail.runs),
    )


def build_saved_paper_list_contract(
    saved_papers: Sequence[SavedPaperSummary],
) -> SavedPaperListViewV1:
    return SavedPaperListViewV1(saved_papers=list(saved_papers))


def build_tag_list_contract(tags: Sequence[TagSummary]) -> TagListViewV1:
    return TagListViewV1(tags=list(tags))


def build_note_list_contract(notes: Sequence[NoteSummary]) -> NoteListViewV1:
    return NoteListViewV1(notes=list(notes))


def build_library_mutation_contract(
    *,
    command: str,
    action: str,
    resource_kind: str,
    resource_id: str | None = None,
    collection: CollectionSummary | None = None,
    saved_paper: SavedPaperSummary | None = None,
    collection_paper: CollectionPaperSummary | None = None,
    tag: TagSummary | None = None,
    note: NoteSummary | None = None,
    run: CollectionRunSummary | None = None,
) -> LibraryMutationV1:
    return LibraryMutationV1(
        command=command,
        action=action,
        resource_kind=resource_kind,
        resource_id=resource_id,
        collection=collection,
        saved_paper=saved_paper,
        collection_paper=collection_paper,
        tag=tag,
        note=note,
        run=run,
    )


def build_claim_detail_contract(detail: ClaimDetail) -> ClaimDetailViewV1:
    return ClaimDetailViewV1.model_validate(detail.model_dump(mode="json"))


def build_claim_list_contract(
    collection_id: str, claims: Sequence[ClaimSummary]
) -> ClaimListViewV1:
    return ClaimListViewV1(collection_id=collection_id, claims=list(claims))


def build_alert_baseline_contract(baseline: AlertBaselineDetail) -> AlertBaselineViewV1:
    return AlertBaselineViewV1(baseline=baseline)


def build_alert_baseline_list_contract(
    baselines: Sequence[AlertBaselineSummary],
) -> AlertBaselineViewV1:
    return AlertBaselineViewV1(baselines=list(baselines))


def build_alert_comparison_contract(result: AlertComparisonResult) -> AlertComparisonViewV1:
    return AlertComparisonViewV1.model_validate(result.model_dump(mode="json"))


def build_alert_record_contract(alert: AlertRecordView) -> AlertRecordViewV1:
    return AlertRecordViewV1(alert=alert)


def build_alert_list_contract(
    alerts: Sequence[AlertRecordView],
    *,
    collection_id: str | None = None,
) -> AlertListViewV1:
    items = list(alerts)
    counts: dict[str, int] = {"total": len(items)}
    for item in items:
        counts[item.alert_kind] = counts.get(item.alert_kind, 0) + 1
    return AlertListViewV1(
        collection_id=collection_id, alerts=items, total=len(items), counts=counts
    )


def build_alert_mutation_contract(
    *,
    command: str,
    action: str,
    alert: AlertRecordView,
    resource_id: str | None = None,
) -> AlertMutationViewV1:
    return AlertMutationViewV1(
        command=command,
        action=action,
        resource_id=resource_id or alert.id,
        alert=alert,
    )


def build_library_import_contract(result: LibraryImportResult) -> LibraryImportViewV1:
    return LibraryImportViewV1.model_validate(
        {
            "dry_run": result.dry_run,
            "job": result.job.model_dump(mode="json"),
            "entries": [entry.model_dump(mode="json") for entry in result.entries],
        }
    )


def build_library_export_contract(result: LibraryExportResult) -> LibraryExportViewV1:
    return LibraryExportViewV1.model_validate(result.model_dump(mode="json"))


def build_library_import_job_contract(result: LibraryImportResult) -> LibraryImportJobViewV1:
    return LibraryImportJobViewV1(
        job=result.job,
        entries=list(result.entries),
    )


def build_library_import_list_contract(
    jobs: Sequence[LibraryImportJobSummary],
) -> LibraryImportListViewV1:
    return LibraryImportListViewV1(jobs=list(jobs))


def build_study_metadata_contract(metadata: StudyMetadataView) -> StudyMetadataViewV1:
    payload = metadata.model_dump(mode="json")
    payload.pop("schema_version", None)
    return StudyMetadataViewV1.model_validate(payload)


def build_study_metadata_list_contract(
    records: Sequence[StudyMetadataView],
) -> StudyMetadataListViewV1:
    return StudyMetadataListViewV1(
        records=[build_study_metadata_contract(item).model_dump(mode="json") for item in records],
        total=len(records),
    )


def build_study_metadata_extraction_contract(
    metadata: StudyMetadataView,
) -> StudyMetadataExtractionViewV1:
    return StudyMetadataExtractionViewV1(
        metadata=metadata.model_dump(mode="json"),
    )


def build_evidence_quality_contract(
    assessment: EvidenceQualityAssessment,
) -> EvidenceQualityViewV1:
    payload = assessment.model_dump(mode="json")
    payload.pop("schema_version", None)
    return EvidenceQualityViewV1.model_validate(payload)


def build_conflict_severity_list_contract(
    assessments: Sequence[ConflictSeverityAssessment],
) -> ConflictSeverityListViewV1:
    items = [assessment.model_dump(mode="json") for assessment in assessments]
    return ConflictSeverityListViewV1(assessments=items, count=len(items))


def build_falsification_summary_contract(
    summary: FalsificationSummary,
) -> FalsificationSummaryViewV1:
    payload = summary.model_dump(mode="json")
    payload.pop("schema_version", None)
    return FalsificationSummaryViewV1.model_validate(payload)


def build_evidence_calibration_contract(
    quality: EvidenceQualityAssessment,
    falsification: FalsificationSummary,
) -> EvidenceCalibrationViewV1:
    return EvidenceCalibrationViewV1(
        quality=quality.model_dump(mode="json"),
        falsification=falsification.model_dump(mode="json"),
    )


def build_ontology_resolution_contract(resolution: OntologyResolution) -> OntologyResolutionViewV1:
    payload = resolution.model_dump(mode="json")
    return OntologyResolutionViewV1.model_validate(payload)


def build_ontology_mapping_contract(mapping: OntologyMappingView) -> OntologyMappingViewV1:
    return OntologyMappingViewV1(mapping=mapping.model_dump(mode="json"))


def build_ontology_mapping_list_contract(
    mappings: Sequence[OntologyMappingView],
) -> OntologyMappingListViewV1:
    return OntologyMappingListViewV1(
        mappings=[item.model_dump(mode="json") for item in mappings],
        total=len(mappings),
    )


def build_ontology_catalog_contract(
    *,
    profile_name: str,
    profile_version: str,
    mapping_profile_hash: str,
    terms: Sequence[OntologyTermView],
) -> OntologyCatalogViewV1:
    return OntologyCatalogViewV1(
        profile_name=profile_name,
        profile_version=profile_version,
        mapping_profile_hash=mapping_profile_hash,
        terms=[item.model_dump(mode="json") for item in terms],
        count=len(terms),
    )


def build_ontology_validation_contract(
    result: OntologyValidationResult,
) -> OntologyValidationViewV1:
    return OntologyValidationViewV1.model_validate(result.model_dump(mode="json"))
