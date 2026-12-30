"""Strict versioned input/output schemas for local agent tools."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from synapse import __version__
from synapse.core.bridge_paths import BridgePath
from synapse.core.communities import Community
from synapse.core.corpus_scope import CollectionScopeSnapshot
from synapse.core.diff import DiffReport
from synapse.core.patterns import DiscoveryPattern
from synapse.core.validation import StructuredValidationPlan
from synapse.db.base import CollectionKind, PaperSource
from synapse.domains.base import (
    DocumentChunk,
    DocumentSection,
    EvidenceSpan,
    SourceReference,
    StoredClaim,
    StoredConcept,
)
from synapse.services.library import (
    CollectionSummary,
    NoteSummary,
    SavedPaperSummary,
    TagSummary,
)
from synapse.services.local_corpus import LocalDocumentSummary


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AgentErrorViewV1(_StrictModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class AgentErrorEnvelopeV1(_StrictModel):
    schema_version: Literal["agent-error-v1"] = "agent-error-v1"
    request_id: str
    ok: Literal[False] = False
    error: AgentErrorViewV1


class AgentResultEnvelopeV1(_StrictModel):
    schema_version: Literal["agent-result-v1"] = "agent-result-v1"
    request_id: str
    tool: str
    ok: bool
    data: dict[str, Any] | None = None
    error: AgentErrorViewV1 | None = None
    truncated: bool = False
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> AgentResultEnvelopeV1:
        if self.ok and self.error is not None:
            raise ValueError("successful agent result must not include an error")
        if not self.ok and self.error is None:
            raise ValueError("failed agent result must include an error")
        return self


class AgentToolDescriptorV1(_StrictModel):
    name: str
    description: str
    required_scope: Literal["read", "write", "run"]
    read_only: bool
    destructive: bool = False
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


class AgentToolCatalogV1(_StrictModel):
    schema_version: Literal["agent-tool-catalog-v1"] = "agent-tool-catalog-v1"
    server_name: str = "synapse"
    server_version: str = __version__
    tools: list[AgentToolDescriptorV1] = Field(default_factory=list)


# --- Shared input constraints -------------------------------------------------


class _ListInput(_StrictModel):
    limit: int = Field(default=20, ge=1, le=100)
    cursor: str | None = Field(default=None, max_length=512)


# --- Paper search / retrieval ------------------------------------------------


class SearchPapersInput(_ListInput):
    query: str = Field(default="", max_length=200)
    source: PaperSource | None = None
    saved_only: bool = False


class PaperSummaryViewV1(_StrictModel):
    id: int
    source: str
    source_id: str
    pmid: str | None = None
    doi: str | None = None
    title: str
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    mesh_terms: list[str] = Field(default_factory=list)
    journal: str | None = None
    pub_year: int | None = None
    content_hash: str
    fetched_at: str
    created_at: str
    updated_at: str


class PaperListPageV1(_StrictModel):
    schema_version: Literal["agent-paper-list-v1"] = "agent-paper-list-v1"
    items: list[PaperSummaryViewV1] = Field(default_factory=list)
    next_cursor: str | None = None
    truncated: bool = False


class GetPaperInput(_StrictModel):
    paper_id: int = Field(ge=1)
    include_chunks: bool = False
    max_chunks: int = Field(default=5, ge=1, le=20)
    max_chunk_chars: int = Field(default=1000, ge=100, le=4000)


class PaperChunkViewV1(_StrictModel):
    chunk_index: int
    section_index: int | None = None
    page: int | None = None
    text: str
    start_offset: int | None = None
    end_offset: int | None = None
    truncated: bool = False


class PaperDetailViewV1(_StrictModel):
    schema_version: Literal["agent-paper-v1"] = "agent-paper-v1"
    paper: PaperSummaryViewV1
    chunks: list[PaperChunkViewV1] = Field(default_factory=list)
    truncated: bool = False


# --- Local documents and claims ---------------------------------------------


class ListLocalDocumentsInput(_ListInput):
    pass


class LocalDocumentListPageV1(_StrictModel):
    schema_version: Literal["agent-local-document-list-v1"] = "agent-local-document-list-v1"
    items: list[LocalDocumentSummary] = Field(default_factory=list)
    next_cursor: str | None = None
    truncated: bool = False


class GetLocalDocumentInput(_StrictModel):
    document_id: int = Field(ge=1)
    max_sections: int = Field(default=20, ge=1, le=50)
    max_chunks: int = Field(default=20, ge=1, le=50)
    max_references: int = Field(default=20, ge=1, le=50)
    max_concepts: int = Field(default=20, ge=1, le=50)
    max_claims: int = Field(default=20, ge=1, le=50)
    max_text_chars: int = Field(default=1000, ge=100, le=5000)


class LocalDocumentDetailViewV1(_StrictModel):
    schema_version: Literal["agent-local-document-v1"] = "agent-local-document-v1"
    document: LocalDocumentSummary
    sections: list[DocumentSection] = Field(default_factory=list)
    chunks: list[DocumentChunk] = Field(default_factory=list)
    references: list[SourceReference] = Field(default_factory=list)
    concepts: list[StoredConcept] = Field(default_factory=list)
    claims: list[StoredClaim] = Field(default_factory=list)
    truncated: bool = False
    warnings: list[str] = Field(default_factory=list)


class ListClaimsInput(_ListInput):
    document_id: int | None = Field(default=None, ge=1)
    query: str | None = Field(default=None, max_length=200)


class ClaimSummaryViewV1(_StrictModel):
    claim_id: int
    document_id: int
    claim_key: str
    subject: str
    predicate: str
    object: str
    polarity: str
    confidence: float
    chunk_index: int
    evidence_quote: str
    qualifiers: list[str] = Field(default_factory=list)
    evidence_count: int = 0


class ClaimListPageV1(_StrictModel):
    schema_version: Literal["agent-claim-list-v1"] = "agent-claim-list-v1"
    items: list[ClaimSummaryViewV1] = Field(default_factory=list)
    next_cursor: str | None = None
    truncated: bool = False


class GetClaimEvidenceInput(_StrictModel):
    claim_id: int = Field(ge=1)
    max_quote_chars: int = Field(default=800, ge=100, le=5000)


class ClaimEvidenceViewV1(_StrictModel):
    schema_version: Literal["agent-claim-evidence-v1"] = "agent-claim-evidence-v1"
    claim: ClaimSummaryViewV1
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    all_verified: bool = True
    truncated: bool = False


# --- Runs, dossiers, evidence, patterns, paths, communities, diff, audit ----


class ListRunsInput(_ListInput):
    kind: Literal["all", "pipeline", "local"] = "all"
    status: str | None = Field(default=None, max_length=32)


class RunSummaryViewV1(_StrictModel):
    kind: Literal["pipeline", "local"]
    run_id: str
    status: str
    label: str
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    confidence_score: float | None = None
    novelty_score: float | None = None
    novelty_status: str | None = None
    has_dossier: bool = False
    hypothesis_count: int = 0
    pattern_count: int = 0
    error: str | None = None
    collection_scope: CollectionScopeSnapshot | None = None


class RunListPageV1(_StrictModel):
    schema_version: Literal["agent-run-list-v1"] = "agent-run-list-v1"
    items: list[RunSummaryViewV1] = Field(default_factory=list)
    next_cursor: str | None = None
    truncated: bool = False


class GetRunInput(_StrictModel):
    run_id: str = Field(min_length=1, max_length=64)
    kind: Literal["auto", "pipeline", "local"] = "auto"
    include_dossier: bool = False
    max_dossier_chars: int = Field(default=20000, ge=1000, le=100000)


class RunDetailViewV1(_StrictModel):
    schema_version: Literal["agent-run-v1"] = "agent-run-v1"
    kind: Literal["pipeline", "local"]
    run_id: str
    status: str
    label: str
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    confidence_score: float | None = None
    novelty_score: float | None = None
    novelty_status: str | None = None
    hypothesis_count: int = 0
    pattern_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    stages: dict[str, str] = Field(default_factory=dict)
    has_dossier: bool = False
    has_audit_bundle: bool = False
    bridge_path_count: int = 0
    dossier: str | None = None
    dossier_truncated: bool = False
    collection_scope: CollectionScopeSnapshot | None = None


class GetDossierInput(_StrictModel):
    run_id: str = Field(min_length=1, max_length=64)
    kind: Literal["auto", "pipeline", "local"] = "auto"
    max_chars: int = Field(default=20000, ge=1000, le=100000)


class DossierContentViewV1(_StrictModel):
    schema_version: Literal["agent-dossier-v1"] = "agent-dossier-v1"
    run_id: str
    kind: Literal["pipeline", "local"]
    content_type: Literal["application/json"] = "application/json"
    content: str
    truncated: bool = False


class GetEvidenceTrailInput(_StrictModel):
    run_id: str = Field(min_length=1, max_length=64)
    local: bool = False
    focus: Literal[
        "all",
        "hypothesis",
        "chain_step",
        "protocol_item",
        "claim",
        "bridge",
        "bridge_path",
        "pattern",
        "structured_plan_item",
    ] = "all"
    focus_id: str | None = Field(default=None, max_length=128)
    include_unverified: bool = True
    max_roots: int = Field(default=25, ge=1, le=100)
    max_evidence_per_root: int = Field(default=20, ge=1, le=100)
    max_total_records: int = Field(default=200, ge=1, le=1000)
    max_total_chars: int = Field(default=50_000, ge=1_000, le=500_000)
    max_quote_chars: int = Field(default=800, ge=100, le=5000)
    strict_dangling: bool = False


class FindPatternsInput(_ListInput):
    run_id: str = Field(min_length=1, max_length=64)
    kind: Literal[
        "all",
        "contradiction",
        "gap",
        "cross_domain_transfer",
    ] = "all"


class PatternListPageV1(_StrictModel):
    schema_version: Literal["agent-pattern-list-v1"] = "agent-pattern-list-v1"
    run_id: str
    items: list[DiscoveryPattern] = Field(default_factory=list)
    next_cursor: str | None = None
    truncated: bool = False


class GetBridgePathsInput(_ListInput):
    run_id: str = Field(min_length=1, max_length=64)
    local: bool | None = None


class BridgePathListPageV1(_StrictModel):
    schema_version: Literal["agent-bridge-path-list-v1"] = "agent-bridge-path-list-v1"
    run_id: str
    items: list[BridgePath] = Field(default_factory=list)
    next_cursor: str | None = None
    truncated: bool = False


class GetCommunitiesInput(_ListInput):
    run_id: str = Field(min_length=1, max_length=64)
    local: bool | None = None


class CommunityListPageV1(_StrictModel):
    schema_version: Literal["agent-community-list-v1"] = "agent-community-list-v1"
    run_id: str
    items: list[Community] = Field(default_factory=list)
    next_cursor: str | None = None
    truncated: bool = False


class DiffRunsInput(_StrictModel):
    left_run_id: str = Field(min_length=1, max_length=64)
    right_run_id: str = Field(min_length=1, max_length=64)
    local: bool = False
    max_entries: int = Field(default=100, ge=1, le=500)
    max_value_chars: int = Field(default=500, ge=50, le=2000)


class DiffViewV1(_StrictModel):
    schema_version: Literal["agent-diff-v1"] = "agent-diff-v1"
    report: DiffReport


class VerifyRunAuditInput(_StrictModel):
    run_id: str = Field(min_length=1, max_length=64)
    local: bool = False
    expected_bundle_hash: str | None = Field(default=None, min_length=64, max_length=64)


class AuditVerificationViewV1(_StrictModel):
    schema_version: Literal["agent-audit-verification-v1"] = "agent-audit-verification-v1"
    verified: bool
    bundle_schema_version: str | None = None
    subject_id: str | None = None
    bundle_hash: str | None = None
    expected_bundle_hash: str | None = None
    checks: list[str] = Field(default_factory=list)
    error_codes: list[str] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)


class GetValidationPlanInput(_StrictModel):
    run_id: str = Field(min_length=1, max_length=64)
    kind: Literal["auto", "pipeline", "local"] = "auto"


class ValidationPlanViewV1(_StrictModel):
    schema_version: Literal["agent-validation-plan-v1"] = "agent-validation-plan-v1"
    run_id: str
    kind: Literal["pipeline", "local"]
    plan_kind: Literal["structured", "experimental_protocol", "none"]
    plan: dict[str, Any] | None = None


class VerifyValidationPlanInput(_StrictModel):
    plan: StructuredValidationPlan
    domain_profile: str = Field(default="engineering", min_length=1, max_length=64)
    chain_length: int = Field(ge=1, le=50)
    allowed_pmids: list[str] | None = Field(default=None, max_length=100)
    known_pmids: list[str] | None = Field(default=None, max_length=100)


class ValidationVerificationViewV1(_StrictModel):
    schema_version: Literal["agent-validation-verification-v1"] = "agent-validation-verification-v1"
    passed: bool
    checked_pmids: list[str] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)


# --- Library read/write ------------------------------------------------------


class ListCollectionsInput(_ListInput):
    include_archived: bool = False
    kind: CollectionKind | None = None


class CollectionListPageV1(_StrictModel):
    schema_version: Literal["agent-collection-list-v1"] = "agent-collection-list-v1"
    items: list[CollectionSummary] = Field(default_factory=list)
    next_cursor: str | None = None
    truncated: bool = False


class GetCollectionInput(_StrictModel):
    collection_id: str = Field(min_length=1, max_length=64)
    max_papers: int = Field(default=50, ge=1, le=100)
    max_tags: int = Field(default=50, ge=1, le=100)
    max_notes: int = Field(default=50, ge=1, le=100)
    max_runs: int = Field(default=50, ge=1, le=100)


class ListSavedPapersInput(_ListInput):
    pass


class SavedPaperListPageV1(_StrictModel):
    schema_version: Literal["agent-saved-paper-list-v1"] = "agent-saved-paper-list-v1"
    items: list[SavedPaperSummary] = Field(default_factory=list)
    next_cursor: str | None = None
    truncated: bool = False


class ListTagsInput(_ListInput):
    pass


class TagListPageV1(_StrictModel):
    schema_version: Literal["agent-tag-list-v1"] = "agent-tag-list-v1"
    items: list[TagSummary] = Field(default_factory=list)
    next_cursor: str | None = None
    truncated: bool = False


class ListNotesInput(_ListInput):
    collection_id: str | None = Field(default=None, max_length=64)
    saved_paper_id: str | None = Field(default=None, max_length=64)
    run_id: str | None = Field(default=None, max_length=64)
    local_run_id: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _one_target(self) -> ListNotesInput:
        targets = [self.collection_id, self.saved_paper_id, self.run_id, self.local_run_id]
        if sum(1 for target in targets if target is not None) != 1:
            raise ValueError("exactly one note target id is required")
        return self


class NoteListPageV1(_StrictModel):
    schema_version: Literal["agent-note-list-v1"] = "agent-note-list-v1"
    items: list[NoteSummary] = Field(default_factory=list)
    next_cursor: str | None = None
    truncated: bool = False


class CreateCollectionInput(_StrictModel):
    name: str = Field(min_length=1, max_length=200)
    kind: CollectionKind = CollectionKind.COLLECTION
    description: str = Field(default="", max_length=4000)


class UpdateCollectionInput(_StrictModel):
    collection_id: str = Field(min_length=1, max_length=64)
    name: str | None = Field(default=None, min_length=1, max_length=200)
    kind: CollectionKind | None = None
    description: str | None = Field(default=None, max_length=4000)

    @model_validator(mode="after")
    def _has_change(self) -> UpdateCollectionInput:
        if self.name is None and self.kind is None and self.description is None:
            raise ValueError("at least one collection field must be provided")
        return self


class SavePaperInput(_StrictModel):
    paper_id: int = Field(ge=1)


class AddPaperToCollectionInput(_StrictModel):
    collection_id: str = Field(min_length=1, max_length=64)
    paper_id: int = Field(ge=1)
    position: int | None = Field(default=None, ge=0, le=100_000)


class CreateTagInput(_StrictModel):
    name: str = Field(min_length=1, max_length=100)
    color: str | None = Field(default=None, max_length=16)


class TagSavedPaperInput(_StrictModel):
    saved_paper_id: str = Field(min_length=1, max_length=64)
    tag_name: str = Field(min_length=1, max_length=100)
    color: str | None = Field(default=None, max_length=16)


class TagCollectionInput(_StrictModel):
    collection_id: str = Field(min_length=1, max_length=64)
    tag_name: str = Field(min_length=1, max_length=100)
    color: str | None = Field(default=None, max_length=16)


class CreateNoteInput(_StrictModel):
    body: str = Field(min_length=1, max_length=50000)
    title: str | None = Field(default=None, max_length=200)
    collection_id: str | None = Field(default=None, max_length=64)
    saved_paper_id: str | None = Field(default=None, max_length=64)
    run_id: str | None = Field(default=None, max_length=64)
    local_run_id: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _one_target(self) -> CreateNoteInput:
        targets = [self.collection_id, self.saved_paper_id, self.run_id, self.local_run_id]
        if sum(1 for target in targets if target is not None) != 1:
            raise ValueError("exactly one note target id is required")
        return self


class UpdateNoteInput(_StrictModel):
    note_id: str = Field(min_length=1, max_length=64)
    title: str | None = Field(default=None, max_length=200)
    body: str | None = Field(default=None, min_length=1, max_length=50000)

    @model_validator(mode="after")
    def _has_change(self) -> UpdateNoteInput:
        if self.title is None and self.body is None:
            raise ValueError("provide title and/or body")
        return self


class LinkRunInput(_StrictModel):
    collection_id: str = Field(min_length=1, max_length=64)
    run_id: str = Field(min_length=1, max_length=64)
    local: bool = False


class AgentAckV1(_StrictModel):
    schema_version: Literal["agent-tool-ack-v1"] = "agent-tool-ack-v1"
    success: Literal[True] = True
    action: str
    resource_kind: str
    resource_id: str


# --- Explicit-budget run tools ---------------------------------------------


class RunPipelineInput(_StrictModel):
    entity_a: str = Field(min_length=1, max_length=200)
    entity_c: str = Field(min_length=1, max_length=200)
    domain_profile: str = Field(default="biomedical", min_length=1, max_length=64)
    before_year: int | None = Field(default=None, ge=1800, le=2200)
    max_papers_per_side: int = Field(default=100, ge=1, le=500)
    claim_extraction: bool = False
    max_llm_calls: int = Field(ge=1, le=50)
    max_cost_usd: float = Field(ge=0.0, le=100.0)
    collection_id: str | None = Field(default=None, max_length=64)
    project_id: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _one_scope(self) -> RunPipelineInput:
        if self.collection_id is not None and self.project_id is not None:
            raise ValueError("collection_id and project_id are mutually exclusive")
        return self


class RunPipelineOutput(_StrictModel):
    schema_version: Literal["agent-run-launch-v1"] = "agent-run-launch-v1"
    kind: Literal["pipeline"] = "pipeline"
    success: bool
    run_id: str | None = None
    cached: bool = False
    cancelled: bool = False
    error: str | None = None
    status: str = "failed"
    hypothesis_count: int = 0
    warnings: list[str] = Field(default_factory=list)


class RunLocalDiscoveryInput(_StrictModel):
    query: str = Field(min_length=1, max_length=500)
    document_ids: list[int] | None = Field(default=None, max_length=20)
    domain_profile: str = Field(default="engineering", min_length=1, max_length=64)
    force_extract: bool = False
    max_llm_calls: int = Field(ge=1, le=50)
    max_cost_usd: float = Field(ge=0.0, le=100.0)
    collection_id: str | None = Field(default=None, max_length=64)
    project_id: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _one_scope(self) -> RunLocalDiscoveryInput:
        if self.collection_id is not None and self.project_id is not None:
            raise ValueError("collection_id and project_id are mutually exclusive")
        return self


class RunLocalDiscoveryOutput(_StrictModel):
    schema_version: Literal["agent-run-launch-v1"] = "agent-run-launch-v1"
    kind: Literal["local"] = "local"
    success: bool = True
    run_id: str
    cached: bool = False
    cancelled: bool = False
    error: str | None = None
    status: str = "completed"
    hypothesis_count: int = 0
    pattern_count: int = 0
    warnings: list[str] = Field(default_factory=list)


__all__ = [name for name in globals() if name.endswith(("Input", "V1", "Output"))]
