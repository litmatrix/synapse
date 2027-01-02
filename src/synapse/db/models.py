"""SQLAlchemy ORM models for the Synapse knowledge store."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from synapse.db.base import (
    Base,
    CollectionKind,
    EntityType,
    MentionSource,
    NoveltyStatus,
    PaperSource,
    RunPaperSide,
    RunStatus,
    UTCDateTime,
    enum_type,
    utcnow,
)


class Paper(Base):
    __tablename__ = "papers"
    __table_args__ = (UniqueConstraint("source", "source_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source: Mapped[PaperSource] = mapped_column(
        enum_type(PaperSource, "paper_source"), nullable=False
    )
    source_id: Mapped[str] = mapped_column(Text, nullable=False)
    pmid: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    doi: Mapped[str | None] = mapped_column(Text, nullable=True, index=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    abstract: Mapped[str | None] = mapped_column(Text, nullable=True)
    authors: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    mesh_terms: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    journal: Mapped[str | None] = mapped_column(Text, nullable=True)
    pub_year: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utcnow, onupdate=utcnow
    )


class DocumentSection(Base):
    __tablename__ = "document_sections"
    __table_args__ = (
        UniqueConstraint("document_id", "section_index"),
        Index("ix_document_sections_document_id", "document_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    section_index: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    level: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    start_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    end_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index"),
        Index("ix_document_chunks_document_id", "document_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    section_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    start_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    end_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class Entity(Base):
    __tablename__ = "entities"

    entity_id: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    entity_type: Mapped[EntityType] = mapped_column(
        enum_type(EntityType, "entity_type"), nullable=False
    )
    source_db: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class EntityAlias(Base):
    __tablename__ = "entity_aliases"
    __table_args__ = (UniqueConstraint("entity_id", "normalized_alias"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entity_id: Mapped[str] = mapped_column(
        ForeignKey("entities.entity_id", ondelete="CASCADE"), nullable=False
    )
    alias: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_alias: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(32), nullable=False)


class Mention(Base):
    __tablename__ = "mentions"
    __table_args__ = (
        UniqueConstraint("paper_id", "entity_id"),
        Index("ix_mentions_entity_id_paper_id", "entity_id", "paper_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    entity_id: Mapped[str] = mapped_column(
        ForeignKey("entities.entity_id", ondelete="CASCADE"), nullable=False
    )
    mention_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    sample_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    source: Mapped[MentionSource] = mapped_column(
        enum_type(MentionSource, "mention_source"), nullable=False
    )
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)


class EntityCooccurrence(Base):
    __tablename__ = "entity_cooccurrence"
    __table_args__ = (
        CheckConstraint("entity_a_id < entity_b_id", name="entity_order"),
        Index("ix_entity_cooccurrence_scope_entity_b", "scope_key", "entity_b_id"),
    )

    scope_key: Mapped[str] = mapped_column(Text, primary_key=True)
    entity_a_id: Mapped[str] = mapped_column(
        ForeignKey("entities.entity_id", ondelete="CASCADE"), primary_key=True
    )
    entity_b_id: Mapped[str] = mapped_column(
        ForeignKey("entities.entity_id", ondelete="CASCADE"), primary_key=True
    )
    paper_count: Mapped[int] = mapped_column(Integer, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class Run(Base):
    __tablename__ = "runs"
    __table_args__ = (Index("ix_runs_entity_pair", "entity_a_text", "entity_c_text"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    entity_a_text: Mapped[str] = mapped_column(Text, nullable=False)
    entity_c_text: Mapped[str] = mapped_column(Text, nullable=False)
    entity_a_id: Mapped[str | None] = mapped_column(
        ForeignKey("entities.entity_id", ondelete="SET NULL"), nullable=True
    )
    entity_c_id: Mapped[str | None] = mapped_column(
        ForeignKey("entities.entity_id", ondelete="SET NULL"), nullable=True
    )
    constraints: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    config_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    status: Mapped[RunStatus] = mapped_column(
        enum_type(RunStatus, "run_status"), nullable=False, default=RunStatus.PENDING, index=True
    )
    pipeline_version: Mapped[str] = mapped_column(String(32), nullable=False)
    config_snapshot: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    manifest: Mapped[dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict, server_default=text("'{}'")
    )
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    audit_bundle_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    audit_bundle_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    audit_bundle_schema_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class RunPaper(Base):
    __tablename__ = "run_papers"
    __table_args__ = (Index("ix_run_papers_paper_id", "paper_id"),)

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True
    )
    side: Mapped[RunPaperSide] = mapped_column(
        enum_type(RunPaperSide, "run_paper_side"), nullable=False
    )


class RunBridge(Base):
    __tablename__ = "run_bridges"
    __table_args__ = (UniqueConstraint("run_id", "rank"),)

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)
    entity_id: Mapped[str] = mapped_column(
        ForeignKey("entities.entity_id", ondelete="CASCADE"), primary_key=True
    )
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    paper_count_a: Mapped[int] = mapped_column(Integer, nullable=False)
    paper_count_c: Mapped[int] = mapped_column(Integer, nullable=False)
    novelty_flag: Mapped[bool] = mapped_column(Boolean, nullable=False)
    details: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)


class BridgePathRow(Base):
    __tablename__ = "bridge_paths"
    __table_args__ = (
        UniqueConstraint("run_id", "path_hash"),
        Index("ix_bridge_paths_run_id", "run_id"),
        Index("ix_bridge_paths_run_id_rank", "run_id", "rank"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), nullable=False)
    path_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    path_kind: Mapped[str] = mapped_column(String(16), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    hops: Mapped[int] = mapped_column(Integer, nullable=False)
    nodes: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    labels: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    community_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    crosses_communities: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    score_components: Mapped[dict[str, float]] = mapped_column(JSON, nullable=False, default=dict)
    source_anchors: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    target_anchors: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    steps: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    supporting_pmids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    supporting_documents: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    supporting_claims: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    supporting_evidence: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class Hypothesis(Base):
    __tablename__ = "hypotheses"
    __table_args__ = (Index("ix_hypotheses_run_id", "run_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), nullable=False)
    hypothesis_text: Mapped[str] = mapped_column(Text, nullable=False)
    causal_chain: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    experimental_protocol: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    confidence_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    novelty_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    novelty_status: Mapped[NoveltyStatus | None] = mapped_column(
        enum_type(NoveltyStatus, "novelty_status"), nullable=True
    )
    model: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_template_version: Mapped[str] = mapped_column(String(32), nullable=False)
    pipeline_version: Mapped[str] = mapped_column(String(32), nullable=False)
    dossier: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class HttpCache(Base):
    __tablename__ = "http_cache"
    __table_args__ = (Index("ix_http_cache_source_fetched_at", "source", "fetched_at"),)

    request_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    method: Mapped[str] = mapped_column(String(8), nullable=False, default="GET")
    url: Mapped[str] = mapped_column(Text, nullable=False)
    params: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    content_type: Mapped[str | None] = mapped_column(Text, nullable=True)
    body: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)
    expires_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    etag: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_modified: Mapped[str | None] = mapped_column(Text, nullable=True)


class LLMCall(Base):
    __tablename__ = "llm_calls"
    __table_args__ = (Index("ix_llm_calls_run_id", "run_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str | None] = mapped_column(
        ForeignKey("runs.id", ondelete="SET NULL"), nullable=True
    )
    stage: Mapped[str] = mapped_column(String(32), nullable=False)
    provider: Mapped[str | None] = mapped_column(Text, nullable=True)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_template_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    prompt_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    messages: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    response_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        Index("ix_ingestion_jobs_content_sha256", "content_sha256"),
        Index("ix_ingestion_jobs_status", "status"),
        Index("ix_ingestion_jobs_document_id", "document_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    filename: Mapped[str] = mapped_column(Text, nullable=False)
    media_type: Mapped[str] = mapped_column(String(32), nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    byte_size: Mapped[int] = mapped_column(Integer, nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    document_id: Mapped[int | None] = mapped_column(
        ForeignKey("papers.id", ondelete="SET NULL"), nullable=True
    )
    ocr_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    pages_processed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_pages: Mapped[int | None] = mapped_column(Integer, nullable=True)
    warnings: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    parsed_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class DocumentReference(Base):
    __tablename__ = "document_references"
    __table_args__ = (
        UniqueConstraint("document_id", "reference_index"),
        Index("ix_document_references_document_id", "document_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    reference_index: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    authors: Mapped[str | None] = mapped_column(Text, nullable=True)
    year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    doi: Mapped[str | None] = mapped_column(Text, nullable=True)
    pmid: Mapped[str | None] = mapped_column(String(32), nullable=True)
    resolved_document_id: Mapped[int | None] = mapped_column(
        ForeignKey("papers.id", ondelete="SET NULL"), nullable=True
    )


class DocumentConcept(Base):
    __tablename__ = "document_concepts"
    __table_args__ = (
        UniqueConstraint("document_id", "normalized_name", "concept_type"),
        Index("ix_document_concepts_document_id", "document_id"),
        Index("ix_document_concepts_normalized_name", "normalized_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    normalized_name: Mapped[str] = mapped_column(Text, nullable=False)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    concept_type: Mapped[str] = mapped_column(String(64), nullable=False)
    mention_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    evidence_quotes: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )


class DocumentClaim(Base):
    __tablename__ = "document_claims"
    __table_args__ = (
        Index("ix_document_claims_document_id", "document_id"),
        Index("ix_document_claims_subject_normalized", "subject_normalized"),
        Index("ix_document_claims_object_normalized", "object_normalized"),
        Index("ix_document_claims_claim_key", "claim_key"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    subject: Mapped[str] = mapped_column(Text, nullable=False)
    predicate: Mapped[str] = mapped_column(String(64), nullable=False)
    object: Mapped[str] = mapped_column(Text, nullable=False)
    subject_normalized: Mapped[str] = mapped_column(Text, nullable=False)
    object_normalized: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    evidence_quote: Mapped[str] = mapped_column(Text, nullable=False)
    claim_key: Mapped[str] = mapped_column(
        String(64), nullable=False, default="", server_default=text("''")
    )
    polarity: Mapped[str] = mapped_column(
        String(16), nullable=False, default="positive", server_default=text("'positive'")
    )
    qualifiers: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list, server_default=text("'[]'")
    )
    subject_canonical: Mapped[str | None] = mapped_column(Text, nullable=True)
    object_canonical: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class ClaimEvidence(Base):
    __tablename__ = "claim_evidence"
    __table_args__ = (
        Index("ix_claim_evidence_claim_id", "claim_id"),
        Index("ix_claim_evidence_document_id", "document_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    claim_id: Mapped[int] = mapped_column(
        ForeignKey("document_claims.id", ondelete="CASCADE"), nullable=False
    )
    document_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    section_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    quote: Mapped[str] = mapped_column(Text, nullable=False)
    quote_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    start_char: Mapped[int | None] = mapped_column(Integer, nullable=True)
    end_char: Mapped[int | None] = mapped_column(Integer, nullable=True)
    document_start_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    document_end_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    verification_method: Mapped[str] = mapped_column(String(32), nullable=False, default="exact")
    verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class ClaimExtractionCache(Base):
    __tablename__ = "claim_extraction_cache"
    __table_args__ = (
        UniqueConstraint("paper_id", "cache_key"),
        Index("ix_claim_extraction_cache_paper_id", "paper_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    cache_key: Mapped[str] = mapped_column(String(64), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    domain_profile: Mapped[str] = mapped_column(String(64), nullable=False)
    domain_profile_version: Mapped[str] = mapped_column(String(32), nullable=False)
    prompt_template_version: Mapped[str] = mapped_column(String(32), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False)
    claim_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    evidence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rejected_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    warnings: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class CitationEdge(Base):
    __tablename__ = "citation_edges"
    __table_args__ = (
        UniqueConstraint("run_id", "citing_pmid", "cited_pmid"),
        Index("ix_citation_edges_run_id", "run_id"),
        Index("ix_citation_edges_citing_pmid", "citing_pmid"),
        Index("ix_citation_edges_cited_pmid", "cited_pmid"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), nullable=False)
    citing_pmid: Mapped[str] = mapped_column(String(32), nullable=False)
    cited_pmid: Mapped[str] = mapped_column(String(32), nullable=False)
    discovered_via: Mapped[str] = mapped_column(String(16), nullable=False)
    queried_pmid: Mapped[str] = mapped_column(String(32), nullable=False)
    first_hop: Mapped[int] = mapped_column(Integer, nullable=False)
    first_root_pmid: Mapped[str] = mapped_column(String(32), nullable=False)
    record_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class DiscoveryPath(Base):
    __tablename__ = "discovery_paths"
    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "path_kind",
            "side",
            "root_pmid",
            "target_pmid",
            "path_hash",
        ),
        Index("ix_discovery_paths_run_id", "run_id"),
        Index("ix_discovery_paths_target_pmid", "target_pmid"),
        Index("ix_discovery_paths_root_pmid", "root_pmid"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), nullable=False)
    path_kind: Mapped[str] = mapped_column(String(20), nullable=False)
    side: Mapped[str | None] = mapped_column(String(2), nullable=True)
    root_pmid: Mapped[str] = mapped_column(String(32), nullable=False)
    target_pmid: Mapped[str] = mapped_column(String(32), nullable=False)
    depth: Mapped[int] = mapped_column(Integer, nullable=False)
    nodes: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    steps: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    path_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class SimilarWorkCandidate(Base):
    __tablename__ = "similar_work_candidates"
    __table_args__ = (
        UniqueConstraint("run_id", "side", "method", "candidate_pmid"),
        Index("ix_similar_work_candidates_run_id", "run_id"),
        Index("ix_similar_work_candidates_candidate_pmid", "candidate_pmid"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), nullable=False)
    side: Mapped[str | None] = mapped_column(String(2), nullable=True)
    anchor_pmid: Mapped[str] = mapped_column(String(32), nullable=False)
    anchor_pmids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    candidate_pmid: Mapped[str] = mapped_column(String(32), nullable=False)
    method: Mapped[str] = mapped_column(String(32), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    shared_neighbor_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    shared_neighbors: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    component_scores: Mapped[dict[str, float]] = mapped_column(JSON, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="candidate")
    exclusion_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class TextEmbedding(Base):
    __tablename__ = "text_embeddings"
    __table_args__ = (
        UniqueConstraint("target_kind", "target_id", "model"),
        Index("ix_text_embeddings_target_kind_model", "target_kind", "model"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    target_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    target_id: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    vector: Mapped[list[float]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class PaperEmbedding(Base):
    __tablename__ = "paper_embeddings"
    __table_args__ = (
        UniqueConstraint("paper_id", "model"),
        Index("ix_paper_embeddings_paper_id", "paper_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    model: Mapped[str] = mapped_column(Text, nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    vector: Mapped[list[float]] = mapped_column(JSON, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class LocalRun(Base):
    __tablename__ = "local_runs"
    __table_args__ = (Index("ix_local_runs_status", "status"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    domain_profile: Mapped[str] = mapped_column(String(64), nullable=False)
    document_ids: Mapped[list[int]] = mapped_column(JSON, nullable=False, default=list)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    report: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    report_json_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    report_markdown_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    warnings: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    scope_collection_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    scope_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    scope_provenance: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    audit_bundle_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    audit_bundle_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    audit_bundle_schema_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class Collection(Base):
    __tablename__ = "collections"
    __table_args__ = (Index("ix_collections_kind_archived_at", "kind", "archived_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    kind: Mapped[CollectionKind] = mapped_column(
        enum_type(CollectionKind, "collection_kind"),
        nullable=False,
        default=CollectionKind.COLLECTION,
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(
        Text, nullable=False, default="", server_default=text("''")
    )
    archived_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utcnow, onupdate=utcnow
    )


class SavedPaper(Base):
    __tablename__ = "saved_papers"
    __table_args__ = (
        UniqueConstraint("paper_id"),
        Index("ix_saved_papers_saved_at", "saved_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    saved_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class CollectionPaper(Base):
    __tablename__ = "collection_papers"
    __table_args__ = (
        Index("ix_collection_papers_saved_paper_id", "saved_paper_id"),
        Index(
            "ix_collection_papers_collection_id_position",
            "collection_id",
            "position",
        ),
    )

    collection_id: Mapped[str] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), primary_key=True
    )
    saved_paper_id: Mapped[str] = mapped_column(
        ForeignKey("saved_papers.id", ondelete="CASCADE"), primary_key=True
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    added_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class Tag(Base):
    __tablename__ = "tags"
    __table_args__ = (UniqueConstraint("normalized_name"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_name: Mapped[str] = mapped_column(Text, nullable=False)
    color: Mapped[str | None] = mapped_column(String(16), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class SavedPaperTag(Base):
    __tablename__ = "saved_paper_tags"
    __table_args__ = (Index("ix_saved_paper_tags_tag_id", "tag_id"),)

    saved_paper_id: Mapped[str] = mapped_column(
        ForeignKey("saved_papers.id", ondelete="CASCADE"), primary_key=True
    )
    tag_id: Mapped[str] = mapped_column(ForeignKey("tags.id", ondelete="CASCADE"), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class CollectionTag(Base):
    __tablename__ = "collection_tags"
    __table_args__ = (Index("ix_collection_tags_tag_id", "tag_id"),)

    collection_id: Mapped[str] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), primary_key=True
    )
    tag_id: Mapped[str] = mapped_column(ForeignKey("tags.id", ondelete="CASCADE"), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class LedgerClaim(Base):
    __tablename__ = "ledger_claims"
    __table_args__ = (
        UniqueConstraint("collection_id", "claim_key"),
        CheckConstraint(
            "status IN ('proposed','supported','contested','validated','rejected','stale')",
            name="valid_status",
        ),
        Index("ix_ledger_claims_collection_id_status", "collection_id", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    collection_id: Mapped[str] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), nullable=False
    )
    claim_key: Mapped[str] = mapped_column(String(64), nullable=False)
    subject: Mapped[str] = mapped_column(Text, nullable=False)
    predicate: Mapped[str] = mapped_column(Text, nullable=False)
    object: Mapped[str] = mapped_column(Text, nullable=False)
    subject_normalized: Mapped[str] = mapped_column(Text, nullable=False)
    predicate_normalized: Mapped[str] = mapped_column(Text, nullable=False)
    object_normalized: Mapped[str] = mapped_column(Text, nullable=False)
    polarity: Mapped[str] = mapped_column(String(16), nullable=False, default="positive")
    qualifiers: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="proposed")
    status_changed_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utcnow
    )
    evidence_state_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utcnow, onupdate=utcnow
    )


class LedgerClaimEvidence(Base):
    __tablename__ = "ledger_claim_evidence"
    __table_args__ = (
        CheckConstraint(
            "stance IN ('supporting','opposing','context')",
            name="valid_stance",
        ),
        Index("ix_ledger_claim_evidence_ledger_claim_id", "ledger_claim_id"),
        Index("ix_ledger_claim_evidence_document_claim_id", "document_claim_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    ledger_claim_id: Mapped[str] = mapped_column(
        ForeignKey("ledger_claims.id", ondelete="CASCADE"), nullable=False
    )
    document_claim_id: Mapped[int] = mapped_column(
        ForeignKey("document_claims.id", ondelete="CASCADE"), nullable=False
    )
    claim_evidence_id: Mapped[int | None] = mapped_column(
        ForeignKey("claim_evidence.id", ondelete="CASCADE"), nullable=True
    )
    stance: Mapped[str] = mapped_column(String(16), nullable=False, default="supporting")
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class LedgerClaimLink(Base):
    __tablename__ = "ledger_claim_links"
    __table_args__ = (
        CheckConstraint(
            "role IN ('supporting','opposing','context','reference')",
            name="valid_role",
        ),
        CheckConstraint(
            "target_kind IN ('saved_paper','paper','run','local_run','hypothesis','pattern')",
            name="valid_target_kind",
        ),
        CheckConstraint(
            "(CASE WHEN saved_paper_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN paper_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN run_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN local_run_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN hypothesis_id IS NOT NULL THEN 1 ELSE 0 END) = 1",
            name="exactly_one_target",
        ),
        Index("ix_ledger_claim_links_ledger_claim_id", "ledger_claim_id"),
        Index("ix_ledger_claim_links_saved_paper_id", "saved_paper_id"),
        Index("ix_ledger_claim_links_paper_id", "paper_id"),
        Index("ix_ledger_claim_links_run_id", "run_id"),
        Index("ix_ledger_claim_links_local_run_id", "local_run_id"),
        Index("ix_ledger_claim_links_hypothesis_id", "hypothesis_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    ledger_claim_id: Mapped[str] = mapped_column(
        ForeignKey("ledger_claims.id", ondelete="CASCADE"), nullable=False
    )
    target_kind: Mapped[str] = mapped_column(String(20), nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False, default="reference")
    saved_paper_id: Mapped[str | None] = mapped_column(
        ForeignKey("saved_papers.id", ondelete="CASCADE"), nullable=True
    )
    paper_id: Mapped[int | None] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=True
    )
    run_id: Mapped[str | None] = mapped_column(
        ForeignKey("runs.id", ondelete="CASCADE"), nullable=True
    )
    local_run_id: Mapped[str | None] = mapped_column(
        ForeignKey("local_runs.id", ondelete="CASCADE"), nullable=True
    )
    hypothesis_id: Mapped[str | None] = mapped_column(
        ForeignKey("hypotheses.id", ondelete="CASCADE"), nullable=True
    )
    pattern_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    link_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSON, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class LedgerClaimStatusEvent(Base):
    __tablename__ = "ledger_claim_status_events"
    __table_args__ = (
        UniqueConstraint("ledger_claim_id", "sequence"),
        Index(
            "ix_ledger_claim_status_events_ledger_claim_id_sequence", "ledger_claim_id", "sequence"
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    ledger_claim_id: Mapped[str] = mapped_column(
        ForeignKey("ledger_claims.id", ondelete="CASCADE"), nullable=False
    )
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    from_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    to_status: Mapped[str] = mapped_column(String(20), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    reviewer: Mapped[str] = mapped_column(String(64), nullable=False, default="local")
    evidence_counts: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    evidence_state_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    previous_event_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    event_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class Note(Base):
    __tablename__ = "notes"
    __table_args__ = (
        CheckConstraint(
            "(CASE WHEN collection_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN saved_paper_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN run_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN local_run_id IS NOT NULL THEN 1 ELSE 0 END + "
            "CASE WHEN ledger_claim_id IS NOT NULL THEN 1 ELSE 0 END) = 1",
            name="exactly_one_target_v2",
        ),
        Index("ix_notes_collection_id", "collection_id"),
        Index("ix_notes_saved_paper_id", "saved_paper_id"),
        Index("ix_notes_run_id", "run_id"),
        Index("ix_notes_local_run_id", "local_run_id"),
        Index("ix_notes_ledger_claim_id", "ledger_claim_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    collection_id: Mapped[str | None] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), nullable=True
    )
    saved_paper_id: Mapped[str | None] = mapped_column(
        ForeignKey("saved_papers.id", ondelete="CASCADE"), nullable=True
    )
    run_id: Mapped[str | None] = mapped_column(
        ForeignKey("runs.id", ondelete="CASCADE"), nullable=True
    )
    local_run_id: Mapped[str | None] = mapped_column(
        ForeignKey("local_runs.id", ondelete="CASCADE"), nullable=True
    )
    ledger_claim_id: Mapped[str | None] = mapped_column(
        ForeignKey("ledger_claims.id", ondelete="CASCADE"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utcnow, onupdate=utcnow
    )


class CollectionRun(Base):
    __tablename__ = "collection_runs"
    __table_args__ = (Index("ix_collection_runs_run_id", "run_id"),)

    collection_id: Mapped[str] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), primary_key=True
    )
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)
    linked_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class CollectionLocalRun(Base):
    __tablename__ = "collection_local_runs"
    __table_args__ = (Index("ix_collection_local_runs_local_run_id", "local_run_id"),)

    collection_id: Mapped[str] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), primary_key=True
    )
    local_run_id: Mapped[str] = mapped_column(
        ForeignKey("local_runs.id", ondelete="CASCADE"), primary_key=True
    )
    linked_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class AlertBaseline(Base):
    __tablename__ = "alert_baselines"
    __table_args__ = (
        UniqueConstraint("scope_key", "snapshot_hash"),
        CheckConstraint("scope_kind IN ('collection','query')", name="valid_scope_kind"),
        CheckConstraint(
            "source_kind IN ('collection','local_run','pipeline_run')",
            name="valid_source_kind",
        ),
        Index("ix_alert_baselines_collection_id_scope_kind", "collection_id", "scope_kind"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    collection_id: Mapped[str | None] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), nullable=True
    )
    scope_kind: Mapped[str] = mapped_column(String(16), nullable=False)
    scope_key: Mapped[str] = mapped_column(String(200), nullable=False)
    label: Mapped[str | None] = mapped_column(Text, nullable=True)
    query: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_kind: Mapped[str] = mapped_column(String(32), nullable=False, default="collection")
    source_run_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    source_local_run_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False)
    snapshot_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    snapshot: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class AlertComparison(Base):
    __tablename__ = "alert_comparisons"
    __table_args__ = (
        UniqueConstraint("baseline_id", "new_snapshot_hash"),
        Index("ix_alert_comparisons_collection_id", "collection_id"),
        Index("ix_alert_comparisons_baseline_id", "baseline_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    baseline_id: Mapped[str] = mapped_column(
        ForeignKey("alert_baselines.id", ondelete="CASCADE"), nullable=False
    )
    collection_id: Mapped[str | None] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), nullable=True
    )
    new_snapshot_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    new_snapshot: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    counts: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    warnings: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    config_provenance: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class AlertRecord(Base):
    __tablename__ = "alert_records"
    __table_args__ = (
        CheckConstraint(
            "alert_kind IN ('new_supporting_evidence','new_opposing_evidence',"
            "'new_contradiction','gap_filled','new_transfer_candidate',"
            "'source_document_changed','source_document_retracted')",
            name="valid_kind",
        ),
        CheckConstraint(
            "status IN ('open','acknowledged','dismissed')",
            name="valid_status",
        ),
        Index(
            "ix_alert_records_collection_id_status_kind",
            "collection_id",
            "status",
            "alert_kind",
        ),
        Index("ix_alert_records_baseline_id_created_at", "baseline_id", "created_at"),
        Index("ix_alert_records_comparison_id", "comparison_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    alert_key: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    collection_id: Mapped[str | None] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), nullable=True
    )
    baseline_id: Mapped[str] = mapped_column(
        ForeignKey("alert_baselines.id", ondelete="CASCADE"), nullable=False
    )
    comparison_id: Mapped[str] = mapped_column(
        ForeignKey("alert_comparisons.id", ondelete="CASCADE"), nullable=False
    )
    alert_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="open")
    title: Mapped[str] = mapped_column(Text, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    claim_key: Mapped[str | None] = mapped_column(String(64), nullable=True)
    pattern_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    subject: Mapped[str | None] = mapped_column(Text, nullable=True)
    predicate: Mapped[str | None] = mapped_column(Text, nullable=True)
    object: Mapped[str | None] = mapped_column(Text, nullable=True)
    polarity: Mapped[str | None] = mapped_column(String(16), nullable=True)
    document_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    paper_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    run_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    local_run_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    evidence: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    provenance: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    reviewer: Mapped[str | None] = mapped_column(String(64), nullable=True)
    review_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utcnow, onupdate=utcnow
    )


class LibraryImportJob(Base):
    __tablename__ = "library_import_jobs"
    __table_args__ = (
        CheckConstraint(
            "source_format IN ('bibtex','ris','zotero','pdf_folder')",
            name="valid_source_format",
        ),
        CheckConstraint(
            "status IN ('completed','completed_with_warnings','failed')",
            name="valid_status",
        ),
        Index("ix_library_import_jobs_source_format", "source_format"),
        Index("ix_library_import_jobs_collection_id", "collection_id"),
        Index("ix_library_import_jobs_created_at", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    source_format: Mapped[str] = mapped_column(String(16), nullable=False)
    source_name: Mapped[str] = mapped_column(Text, nullable=False)
    source_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    collection_id: Mapped[str | None] = mapped_column(
        ForeignKey("collections.id", ondelete="SET NULL"), nullable=True
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    total_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    deduplicated_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    conflict_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    skipped_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    warning_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    warnings: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    provenance: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class LibraryImportEntry(Base):
    __tablename__ = "library_import_entries"
    __table_args__ = (
        CheckConstraint(
            "status IN ('created','updated','deduplicated','conflict','skipped','failed')",
            name="valid_status",
        ),
        Index("ix_library_import_entries_job_id", "job_id"),
        Index("ix_library_import_entries_paper_id", "paper_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    job_id: Mapped[str] = mapped_column(
        ForeignKey("library_import_jobs.id", ondelete="CASCADE"), nullable=False
    )
    source_index: Mapped[int] = mapped_column(Integer, nullable=False)
    source_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_sha256: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    raw_entry: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    parsed_fields: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    paper_id: Mapped[int | None] = mapped_column(
        ForeignKey("papers.id", ondelete="SET NULL"), nullable=True
    )
    saved_paper_id: Mapped[str | None] = mapped_column(
        ForeignKey("saved_papers.id", ondelete="SET NULL"), nullable=True
    )
    matched_by: Mapped[str | None] = mapped_column(String(16), nullable=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    warnings: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class PaperBibliographicMetadata(Base):
    __tablename__ = "paper_bibliographic_metadata"
    __table_args__ = (
        CheckConstraint(
            "source_format IN ('bibtex','ris','zotero','pdf_folder')",
            name="valid_source_format",
        ),
        Index("ix_paper_bibliographic_metadata_source_format", "source_format"),
    )

    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True
    )
    source_format: Mapped[str] = mapped_column(String(16), nullable=False)
    source_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    fields: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    raw_entry_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class StudyMetadataRecord(Base):
    __tablename__ = "study_metadata_records"
    __table_args__ = (
        CheckConstraint(
            "source_kind IN ('llm','pattern_fallback','metadata_fallback')",
            name="valid_source_kind",
        ),
        CheckConstraint(
            "status IN ('extracted','cached','partial','unknown','failed')",
            name="valid_status",
        ),
        UniqueConstraint("paper_id", "domain_profile", "schema_version", "cache_key"),
        Index("ix_study_metadata_records_paper_id", "paper_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    source_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    domain_profile: Mapped[str] = mapped_column(String(64), nullable=False)
    domain_profile_version: Mapped[str] = mapped_column(String(32), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False)
    prompt_template_version: Mapped[str] = mapped_column(String(32), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    cache_key: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="extracted")
    field_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    grounded_field_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rejected_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    conflict_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    unknown_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    warnings: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utcnow, onupdate=utcnow
    )


class StudyMetadataField(Base):
    __tablename__ = "study_metadata_fields"
    __table_args__ = (
        CheckConstraint(
            "field_name IN ('study_type','model_population','intervention_exposure',"
            "'sample_size','endpoints','limitations','publication_type')",
            name="valid_field_name",
        ),
        CheckConstraint(
            "state IN ('reported','unknown','not_reported','conflict')",
            name="valid_state",
        ),
        UniqueConstraint("record_id", "field_name"),
        Index("ix_study_metadata_fields_record_id", "record_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    record_id: Mapped[str] = mapped_column(
        ForeignKey("study_metadata_records.id", ondelete="CASCADE"), nullable=False
    )
    field_name: Mapped[str] = mapped_column(String(32), nullable=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    value_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    value_json: Mapped[Any | None] = mapped_column(JSON, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    source_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    conflict_candidates: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class StudyMetadataEvidence(Base):
    __tablename__ = "study_metadata_evidence"
    __table_args__ = (
        CheckConstraint(
            "role IN ('primary','supporting','conflict')",
            name="valid_role",
        ),
        Index("ix_study_metadata_evidence_field_id", "field_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    field_id: Mapped[str] = mapped_column(
        ForeignKey("study_metadata_fields.id", ondelete="CASCADE"), nullable=False
    )
    document_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    section_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    quote: Mapped[str] = mapped_column(Text, nullable=False)
    quote_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    start_char: Mapped[int | None] = mapped_column(Integer, nullable=True)
    end_char: Mapped[int | None] = mapped_column(Integer, nullable=True)
    document_start_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    document_end_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    verification_method: Mapped[str] = mapped_column(String(32), nullable=False, default="exact")
    verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    role: Mapped[str] = mapped_column(String(16), nullable=False, default="primary")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class EvidenceQualityAssessment(Base):
    __tablename__ = "evidence_quality_assessments"
    __table_args__ = (
        CheckConstraint(
            "reliability_level IN ('high','moderate','low','unknown')",
            name="valid_reliability_level",
        ),
        UniqueConstraint("paper_id", "scoring_profile_hash", "inputs_hash"),
        Index("ix_evidence_quality_assessments_paper_id", "paper_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    profile_name: Mapped[str] = mapped_column(String(64), nullable=False)
    profile_version: Mapped[str] = mapped_column(String(32), nullable=False)
    scoring_profile_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    inputs_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    reliability_level: Mapped[str] = mapped_column(String(16), nullable=False)
    components: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    inputs: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    missing_inputs: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    warnings: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class ConflictSeverityAssessment(Base):
    __tablename__ = "conflict_severity_assessments"
    __table_args__ = (
        CheckConstraint(
            "target_kind IN ('pattern','pair','hypothesis')",
            name="valid_target_kind",
        ),
        CheckConstraint(
            "severity IN ('none','low','moderate','high','critical')",
            name="valid_severity",
        ),
        UniqueConstraint("target_kind", "target_id", "scoring_profile_hash", "inputs_hash"),
        Index("ix_conflict_severity_assessments_target", "target_kind", "target_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    target_kind: Mapped[str] = mapped_column(String(20), nullable=False)
    target_id: Mapped[str] = mapped_column(String(128), nullable=False)
    subject_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    scope_key: Mapped[str | None] = mapped_column(String(160), nullable=True)
    profile_name: Mapped[str] = mapped_column(String(64), nullable=False)
    profile_version: Mapped[str] = mapped_column(String(32), nullable=False)
    scoring_profile_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    inputs_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    severity_score: Mapped[float] = mapped_column(Float, nullable=False)
    support_score: Mapped[float] = mapped_column(Float, nullable=False)
    oppose_score: Mapped[float] = mapped_column(Float, nullable=False)
    components: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    disagreement_summary: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    inputs: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    missing_inputs: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    warnings: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class FalsificationSummary(Base):
    __tablename__ = "falsification_summaries"
    __table_args__ = (
        CheckConstraint(
            "subject_kind IN ('hypothesis','pattern','conflict','paper')",
            name="valid_subject_kind",
        ),
        UniqueConstraint("subject_kind", "subject_id", "scoring_profile_hash", "inputs_hash"),
        Index("ix_falsification_summaries_subject", "subject_kind", "subject_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    subject_kind: Mapped[str] = mapped_column(String(20), nullable=False)
    subject_id: Mapped[str] = mapped_column(String(128), nullable=False)
    scope_key: Mapped[str | None] = mapped_column(String(160), nullable=True)
    scoring_profile_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    inputs_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    conclusion: Mapped[str] = mapped_column(Text, nullable=False)
    signals: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    anchors: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    inputs: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    warnings: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class OntologyTerm(Base):
    __tablename__ = "ontology_terms"
    __table_args__ = (
        CheckConstraint(
            "status IN ('active','deprecated','archived','removed')",
            name="valid_status",
        ),
        Index("ix_ontology_terms_ontology_status", "ontology", "status"),
    )

    canonical_id: Mapped[str] = mapped_column(Text, primary_key=True)
    ontology: Mapped[str] = mapped_column(String(32), nullable=False)
    preferred_label: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active")
    replaced_by_canonical_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    definition: Mapped[str | None] = mapped_column(Text, nullable=True)
    term_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="profile")
    source_version: Mapped[str] = mapped_column(String(64), nullable=False, default="1")
    profile_name: Mapped[str] = mapped_column(String(64), nullable=False)
    profile_version: Mapped[str] = mapped_column(String(32), nullable=False)
    mapping_profile_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(), nullable=False, default=utcnow, onupdate=utcnow
    )


class OntologyAlias(Base):
    __tablename__ = "ontology_aliases"
    __table_args__ = (
        CheckConstraint(
            "status IN ('active','deprecated','archived')",
            name="valid_status",
        ),
        UniqueConstraint("canonical_id", "normalized_alias", "source", "profile_name"),
        Index(
            "ix_ontology_aliases_profile_normalized",
            "profile_name",
            "mapping_profile_hash",
            "normalized_alias",
            "status",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    canonical_id: Mapped[str] = mapped_column(
        ForeignKey("ontology_terms.canonical_id", ondelete="CASCADE"), nullable=False
    )
    alias: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_alias: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="synonym")
    language: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.9)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active")
    profile_name: Mapped[str] = mapped_column(String(64), nullable=False)
    mapping_profile_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class OntologyMapping(Base):
    __tablename__ = "ontology_mappings"
    __table_args__ = (
        CheckConstraint(
            "status IN ('mapped_exact','mapped_synonym','mapped_normalized',"
            "'manual_override','ambiguous','unmapped','deprecated','archived',"
            "'removed','conflict')",
            name="valid_status",
        ),
        CheckConstraint(
            "scope_kind IN ('profile','paper','run','local_run','collection')",
            name="valid_scope_kind",
        ),
        CheckConstraint(
            "target_kind IN ('entity','concept','claim_subject','claim_object','pattern_concept')",
            name="valid_target_kind",
        ),
        UniqueConstraint(
            "scope_kind",
            "scope_id",
            "target_kind",
            "target_ref",
            "normalized_surface",
            "mapping_profile_hash",
            "inputs_hash",
            name="uq_ontology_mappings_target",
        ),
        Index("ix_ontology_mappings_scope", "scope_kind", "scope_id"),
        Index("ix_ontology_mappings_paper_id", "paper_id"),
        Index("ix_ontology_mappings_normalized_surface", "normalized_surface"),
        Index("ix_ontology_mappings_canonical_id", "canonical_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    paper_id: Mapped[int | None] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=True
    )
    scope_kind: Mapped[str] = mapped_column(String(20), nullable=False)
    scope_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    target_kind: Mapped[str] = mapped_column(String(20), nullable=False)
    target_ref: Mapped[str] = mapped_column(Text, nullable=False)
    surface_form: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_surface: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    ontology: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    candidates: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    provenance: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    mapping_profile_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    inputs_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)


class AgentAuditEvent(Base):
    """Audit metadata for one authenticated MCP/HTTP/agent tool invocation."""

    __tablename__ = "agent_audit_events"
    __table_args__ = (
        Index("ix_agent_audit_events_created_at", "created_at"),
        Index("ix_agent_audit_events_request_id", "request_id"),
        Index("ix_agent_audit_events_tool_name", "tool_name"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, default=utcnow)
    transport: Mapped[str] = mapped_column(String(16), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(64), nullable=False)
    required_scope: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    token_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    args_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    result_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    truncated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
