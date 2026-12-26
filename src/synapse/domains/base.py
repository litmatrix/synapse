"""Domain-neutral profile and schema models for Synapse.

A domain profile bundles the configurable parts of the discovery pipeline:
document sources, concept/claim schemas, validation templates, and scoring
dimensions. Pipeline code should consume these abstractions instead of
hard-coding biomedical assumptions.
"""

from __future__ import annotations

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


class ScoringProfile(_StrictModel):
    """Configurable scoring dimensions, rubric versions, and penalties."""

    confidence_rubric_version: str = Field(min_length=1)
    confidence_weights: dict[str, float]
    novelty_rubric_version: str = Field(min_length=1)
    novelty_weights: dict[str, float]
    critic_issue_penalties: dict[str, float] = Field(
        default_factory=lambda: {"high": 0.25, "medium": 0.10, "low": 0.02}
    )
    bridge_scoring_version: str = Field(default="bridge-score-v1", min_length=1)

    @field_validator("confidence_weights", "novelty_weights", "critic_issue_penalties")
    @classmethod
    def _validate_non_negative(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("scoring dimensions must not be empty")
        for key, weight in value.items():
            if weight < 0:
                raise ValueError(f"scoring weight for {key!r} must be non-negative")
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
