"""Domain-neutral profile and schema models for Synapse.

A domain profile bundles the configurable parts of the discovery pipeline:
document sources, concept/claim schemas, validation templates, and scoring
dimensions. Pipeline code should consume these abstractions instead of
hard-coding biomedical assumptions.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConceptTypeSpec(_StrictModel):
    """One allowed concept type in a domain."""

    name: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str = ""


class ConceptSchema(_StrictModel):
    """Concept types and normalization rules extracted from documents."""

    id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    types: tuple[ConceptTypeSpec, ...] = Field(min_length=1)
    default_allowed_types: tuple[str, ...] = Field(min_length=1)
    identifier_pattern: str | None = None

    @model_validator(mode="after")
    def _validate_default_types(self) -> ConceptSchema:
        names = {spec.name for spec in self.types}
        if len(names) != len(self.types):
            raise ValueError("concept type names must be unique")
        missing = [name for name in self.default_allowed_types if name not in names]
        if missing:
            raise ValueError(f"default concept types are not declared: {missing}")
        return self

    @property
    def type_names(self) -> frozenset[str]:
        return frozenset(spec.name for spec in self.types)

    def label_for(self, name: str) -> str:
        for spec in self.types:
            if spec.name == name:
                return spec.label
        return name


RelationPolarity = Literal["positive", "negative", "neutral"]


class RelationSpec(_StrictModel):
    """One allowed claim relation in a domain."""

    name: str = Field(min_length=1)
    label: str = Field(min_length=1)
    directed: bool = True
    polarity: RelationPolarity = "neutral"
    description: str = ""


class ClaimSchema(_StrictModel):
    """Relation and chain vocabulary for extracted claims and hypotheses."""

    id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    relations: tuple[RelationSpec, ...] = Field(min_length=1)
    chain_roles: tuple[str, ...] = ("A_to_B", "B_to_C", "B_to_B")

    @model_validator(mode="after")
    def _validate_relations(self) -> ClaimSchema:
        names = {spec.name for spec in self.relations}
        if len(names) != len(self.relations):
            raise ValueError("claim relation names must be unique")
        if len(set(self.chain_roles)) != len(self.chain_roles):
            raise ValueError("chain roles must be unique")
        return self

    @property
    def relation_names(self) -> frozenset[str]:
        return frozenset(spec.name for spec in self.relations)

    def relation_spec(self, name: str) -> RelationSpec | None:
        normalized = name.strip().casefold().replace(" ", "_")
        for spec in self.relations:
            if spec.name == normalized:
                return spec
        return None

    def relation_polarity(self, name: str) -> RelationPolarity:
        spec = self.relation_spec(name)
        return spec.polarity if spec is not None else "neutral"

    def relation_directed(self, name: str) -> bool:
        spec = self.relation_spec(name)
        return spec.directed if spec is not None else True


class ValidationSectionSpec(_StrictModel):
    """Description of one section in a validation template."""

    name: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = ""
    required: bool = True
    min_items: int = Field(default=1, ge=0)
    requires_evidence: bool = False


class ValidationTemplate(_StrictModel):
    """Domain-specific validation plan prompt, schema, and section contract."""

    id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    title: str = Field(min_length=1)
    schema_name: str = Field(min_length=1)
    system_prompt: str = Field(min_length=1)
    task_instructions: str = Field(min_length=1)
    repair_instructions: str = Field(min_length=1)
    sections: tuple[ValidationSectionSpec, ...] = Field(min_length=1)


class ScoringThresholds(_StrictModel):
    """Declarative novelty status thresholds on the 0-100 score scale."""

    novel_threshold: float = Field(default=70.0, ge=0.0, le=100.0)
    semi_novel_threshold: float = Field(default=40.0, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _validate_order(self) -> ScoringThresholds:
        if self.semi_novel_threshold > self.novel_threshold:
            raise ValueError("semi_novel_threshold must not exceed novel_threshold")
        return self


class ConfidenceScoringSpec(_StrictModel):
    """Declarative normalization and sub-weight spec for confidence scoring."""

    support_cap: float = Field(default=3.0, gt=0.0)
    citation_breadth_cap: float = Field(default=4.0, gt=0.0)
    mechanistic_role_weight: float = Field(default=0.4, ge=0.0)
    mechanistic_direction_weight: float = Field(default=0.3, ge=0.0)
    mechanistic_quote_weight: float = Field(default=0.3, ge=0.0)
    required_roles: tuple[str, ...] = ("A_to_B", "B_to_C")
    critic_verdict_scores: dict[str, float] = Field(
        default_factory=lambda: {"accept": 1.0, "revise": 0.5, "reject": 0.0}
    )

    @field_validator("critic_verdict_scores")
    @classmethod
    def _validate_verdict_scores(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("critic verdict scores must not be empty")
        for verdict, score in value.items():
            if score < 0.0 or score > 1.0:
                raise ValueError(f"critic verdict score for {verdict!r} must be between 0 and 1")
        return value

    @model_validator(mode="after")
    def _validate_mechanistic_weights(self) -> ConfidenceScoringSpec:
        total = (
            self.mechanistic_role_weight
            + self.mechanistic_direction_weight
            + self.mechanistic_quote_weight
        )
        if total <= 0.0:
            raise ValueError("mechanistic completeness weights must sum to a positive value")
        return self


class NoveltyScoringSpec(_StrictModel):
    """Declarative normalization spec for novelty component scoring."""

    direct_absence_full: float = Field(default=1.0, ge=0.0, le=1.0)
    direct_absence_overlap_penalty: float = Field(default=0.75, ge=0.0, le=1.0)
    direct_absence_tolerance_scale: float = Field(default=0.5, ge=0.0, le=1.0)
    citation_absence_full: float = Field(default=1.0, ge=0.0, le=1.0)
    citation_absence_scale: float = Field(default=1.0, ge=0.0, le=1.0)


class StudyQualityScoringSpec(_StrictModel):
    """Optional profile-configurable study metadata component for confidence scoring."""

    enabled: bool = False
    weight: float = Field(default=0.0, ge=0.0, le=1.0)
    required_fields: tuple[str, ...] = (
        "study_type",
        "model_population",
        "sample_size",
        "endpoints",
    )
    penalties: dict[str, float] = Field(
        default_factory=lambda: {"conflict": 0.25, "unknown": 0.10, "not_reported": 0.15}
    )

    @field_validator("penalties")
    @classmethod
    def _validate_penalties(cls, value: dict[str, float]) -> dict[str, float]:
        for key, penalty in value.items():
            if key not in {"conflict", "unknown", "not_reported"}:
                raise ValueError(f"unknown study quality penalty state: {key}")
            if penalty < 0.0 or penalty > 1.0:
                raise ValueError(f"study quality penalty for {key!r} must be between 0 and 1")
        return value


class ScoringProfile(_StrictModel):
    """Configurable scoring dimensions, specs, thresholds, and penalties."""

    confidence_rubric_version: str = Field(min_length=1)
    confidence_weights: dict[str, float]
    novelty_rubric_version: str = Field(min_length=1)
    novelty_weights: dict[str, float]
    critic_issue_penalties: dict[str, float] = Field(
        default_factory=lambda: {"high": 0.25, "medium": 0.10, "low": 0.02}
    )
    bridge_scoring_version: str = Field(default="bridge-score-v1", min_length=1)
    confidence_spec: ConfidenceScoringSpec = Field(default_factory=ConfidenceScoringSpec)
    novelty_spec: NoveltyScoringSpec = Field(default_factory=NoveltyScoringSpec)
    study_quality: StudyQualityScoringSpec = Field(default_factory=StudyQualityScoringSpec)
    thresholds: ScoringThresholds = Field(default_factory=ScoringThresholds)

    @field_validator("confidence_weights", "novelty_weights", "critic_issue_penalties")
    @classmethod
    def _validate_non_negative(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("scoring dimensions must not be empty")
        for key, weight in value.items():
            if weight < 0:
                raise ValueError(f"scoring weight for {key!r} must be non-negative")
        if sum(value.values()) <= 0.0:
            raise ValueError("scoring weights must sum to a positive value")
        return value


class DocumentSection(_StrictModel):
    """A logical document section with source offsets."""

    section_index: int = Field(ge=0)
    title: str | None = None
    level: int = Field(default=1, ge=0)
    text: str = Field(min_length=1)
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, ge=0)


class DocumentChunk(_StrictModel):
    """A retrievable text chunk belonging to a source document."""

    chunk_index: int = Field(ge=0)
    section_index: int | None = Field(default=None, ge=0)
    text: str = Field(min_length=1)
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, ge=0)
    page: int | None = Field(default=None, ge=1)


class SourceDocument(_StrictModel):
    """Domain-neutral source document record with sections and chunks."""

    document_id: int | None = None
    source: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    title: str = ""
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    publication_year: int | None = None
    doi: str | None = None
    pmid: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    sections: list[DocumentSection] = Field(default_factory=list)
    chunks: list[DocumentChunk] = Field(default_factory=list)


class SourceReference(_StrictModel):
    """A parsed bibliographic reference attached to a source document."""

    raw_text: str = Field(min_length=1)
    title: str | None = None
    authors: str | None = None
    year: int | None = None
    doi: str | None = None
    pmid: str | None = None


class ExtractedConcept(_StrictModel):
    """One grounded concept extracted from a document chunk."""

    name: str = Field(min_length=1)
    concept_type: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    chunk_index: int = Field(ge=0)
    evidence_quote: str = Field(min_length=1)


ClaimPolarity = Literal["positive", "negative", "neutral", "mixed"]


class EvidenceSpan(_StrictModel):
    """Verified source span supporting an extracted concept or claim."""

    document_id: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)
    section_index: int | None = Field(default=None, ge=0)
    page: int | None = Field(default=None, ge=1)
    quote: str = Field(min_length=1)
    quote_hash: str = Field(default="", max_length=64)
    start_char: int | None = Field(default=None, ge=0)
    end_char: int | None = Field(default=None, ge=0)
    document_start_offset: int | None = Field(default=None, ge=0)
    document_end_offset: int | None = Field(default=None, ge=0)
    verification_method: str = "exact"
    verified: bool = False

    @model_validator(mode="after")
    def _validate_offsets(self) -> EvidenceSpan:
        if (
            self.start_char is not None
            and self.end_char is not None
            and self.end_char <= self.start_char
        ):
            raise ValueError("evidence span end_char must be greater than start_char")
        if (
            self.document_start_offset is not None
            and self.document_end_offset is not None
            and self.document_end_offset <= self.document_start_offset
        ):
            raise ValueError(
                "evidence span document_end_offset must be greater than document_start_offset"
            )
        return self


class ExtractedClaim(_StrictModel):
    """One grounded subject-predicate-object claim extracted from a chunk."""

    subject: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    object: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    chunk_index: int = Field(ge=0)
    evidence_quote: str = Field(min_length=1)
    polarity: ClaimPolarity = "positive"
    qualifiers: list[str] = Field(default_factory=list)
    evidence: list[EvidenceSpan] = Field(default_factory=list)


class DocumentKnowledge(_StrictModel):
    """Structured LLM output for one batch of document chunks."""

    concepts: list[ExtractedConcept] = Field(default_factory=list)
    claims: list[ExtractedClaim] = Field(default_factory=list)


class StoredConcept(_StrictModel):
    """Aggregated concept node persisted for a source document."""

    document_id: int
    normalized_name: str = Field(min_length=1)
    name: str = Field(min_length=1)
    concept_type: str = Field(min_length=1)
    mention_count: int = Field(ge=1)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_quotes: list[dict[str, Any]] = Field(default_factory=list)


class StoredClaim(_StrictModel):
    """Grounded claim edge persisted for a source document."""

    document_id: int
    subject: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    object: str = Field(min_length=1)
    subject_normalized: str = Field(min_length=1)
    object_normalized: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    chunk_index: int = Field(ge=0)
    evidence_quote: str = Field(min_length=1)
    claim_key: str = ""
    polarity: ClaimPolarity = "positive"
    qualifiers: list[str] = Field(default_factory=list)
    subject_canonical: str | None = None
    object_canonical: str | None = None
    evidence: list[EvidenceSpan] = Field(default_factory=list)


class StudyFallbackPattern(_StrictModel):
    """One deterministic grounded pattern for study metadata fallback extraction."""

    field_name: str = Field(min_length=1)
    pattern: str = Field(min_length=1)
    value: str = ""
    confidence: float = Field(default=0.6, ge=0.0, le=1.0)


class StudyMetadataSpec(_StrictModel):
    """Profile-configurable study design/quality metadata schema and fallback rules."""

    enabled: bool = True
    allowed_fields: tuple[str, ...] = (
        "study_type",
        "model_population",
        "intervention_exposure",
        "sample_size",
        "endpoints",
        "limitations",
        "publication_type",
    )
    study_types: tuple[str, ...] = ()
    publication_types: tuple[str, ...] = ()
    fallback_patterns: tuple[StudyFallbackPattern, ...] = ()
    max_fields_per_document: int = Field(default=20, ge=1)
    max_batches_per_document: int = Field(default=2, ge=1)
    batch_chars: int = Field(default=6000, ge=500)
    batch_chunks: int = Field(default=8, ge=1)
    sample_size_max: int = Field(default=10_000_000, ge=1)


class DomainProfile(_StrictModel):
    """Complete domain configuration consumed by the pipeline core."""

    name: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    description: str = ""
    sources: tuple[str, ...] = ("pubmed",)
    default_extractor: str = "pubtator3"
    citation_source: str | None = "europepmc"
    concepts: ConceptSchema
    claims: ClaimSchema
    validation: ValidationTemplate
    scoring: ScoringProfile
    study_metadata: StudyMetadataSpec = Field(default_factory=StudyMetadataSpec)


def _canonical_model_hash(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def scoring_profile_hash(profile: ScoringProfile) -> str:
    """Return a stable content hash for a scoring profile."""
    return _canonical_model_hash(profile.model_dump(mode="json"))


def domain_profile_hash(profile: DomainProfile) -> str:
    """Return a stable content hash for a complete domain profile."""
    return _canonical_model_hash(profile.model_dump(mode="json"))


def resolve_concept_names(
    *,
    explicit: frozenset[str] | None,
    legacy_types: tuple[object, ...] | list[object] | frozenset[object],
    legacy_default: frozenset[str],
    profile: DomainProfile | None,
) -> frozenset[str]:
    """Resolve allowed concept type names from explicit, legacy, or profile config."""
    if explicit is not None:
        return frozenset(explicit)
    legacy_values = frozenset(
        str(item.value) if hasattr(item, "value") else str(item) for item in legacy_types
    )
    if profile is not None and legacy_values == legacy_default:
        return frozenset(profile.concepts.default_allowed_types)
    return legacy_values
