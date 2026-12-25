"""Pydantic data-transfer objects returned by source API clients."""

from __future__ import annotations

from pydantic import BaseModel, Field

from synapse.db.base import EntityType


class PubMedSearchResult(BaseModel):
    count: int
    pmids: list[str] = Field(default_factory=list)
    query_translation: str | None = None


class PubMedArticle(BaseModel):
    pmid: str
    title: str
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    journal: str | None = None
    pub_year: int | None = None
    doi: str | None = None
    pmcid: str | None = None
    mesh_terms: list[str] = Field(default_factory=list)
    publication_types: list[str] = Field(default_factory=list)


class EntityMention(BaseModel):
    entity_id: str
    name: str
    entity_type: EntityType
    mention_count: int = 1
    sample_text: str | None = None
    surface_forms: list[str] = Field(default_factory=list)


class CitationRecord(BaseModel):
    source: str
    id: str
    pmid: str | None = None
    title: str | None = None
    author_string: str | None = None
    journal: str | None = None
    pub_year: int | None = None
    doi: str | None = None
    cited_by_count: int | None = None
