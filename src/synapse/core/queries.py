"""Query construction and retrieval constraints for Stage 1."""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, Field, model_validator

MIN_YEAR = 1800
MAX_YEAR = 2200
MAX_PUBMED_IDS = 10_000


def normalize_phrase(text: str) -> str:
    """Normalize an entity phrase for use inside a quoted PubMed query term."""
    normalized = unicodedata.normalize("NFKC", text)
    for quote in ('"', "“", "”", "„", "‟"):
        normalized = normalized.replace(quote, " ")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        raise ValueError("query phrase must not be empty")
    return normalized


class QuerySpec(BaseModel):
    """Entity query text plus optional explicit synonyms."""

    text: str
    synonyms: tuple[str, ...] = ()

    def phrases(self) -> list[str]:
        seen: set[str] = set()
        phrases: list[str] = []
        for raw in (self.text, *self.synonyms):
            phrase = normalize_phrase(raw)
            key = phrase.casefold()
            if key in seen:
                continue
            seen.add(key)
            phrases.append(phrase)
        return phrases


class RetrievalConstraints(BaseModel):
    """Limits and filters controlling Stage 1 retrieval."""

    before_year: int | None = Field(default=None, ge=MIN_YEAR, le=MAX_YEAR)
    after_year: int | None = Field(default=None, ge=MIN_YEAR, le=MAX_YEAR)
    max_papers_per_side: int = Field(default=500, ge=1)
    max_search_ids: int = Field(default=2000, ge=1, le=MAX_PUBMED_IDS)
    max_direct_ids: int = Field(default=200, ge=0)
    include_mesh: bool = False
    citation_check_limit: int = Field(default=10, ge=0)
    max_direct_overlap_ratio: float = Field(default=0.01, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_year_range(self) -> RetrievalConstraints:
        if (
            self.after_year is not None
            and self.before_year is not None
            and self.after_year >= self.before_year
        ):
            raise ValueError("after_year must be earlier than before_year")
        return self


def build_entity_query(spec: QuerySpec, *, include_mesh: bool = False) -> str:
    """Build a PubMed query for one entity using quoted title/abstract phrases."""
    terms: list[str] = []
    for phrase in spec.phrases():
        terms.append(f'"{phrase}"[tiab]')
        if include_mesh:
            terms.append(f'"{phrase}"[MeSH Terms]')
    return "(" + " OR ".join(terms) + ")"


def build_direct_query(query_a: str, query_c: str) -> str:
    """Build the intersection query detecting direct A-C co-mentions."""
    return f"({query_a}) AND ({query_c})"


def date_bounds(constraints: RetrievalConstraints) -> tuple[str | None, str | None]:
    """Return inclusive PubMed ``mindate``/``maxdate`` bounds for publication dates.

    PubMed silently ignores date filtering when only one of ``mindate`` or
    ``maxdate`` is supplied, so a single-sided cutoff is paired with a wide
    default bound on the other side. No cutoff means no date parameters.
    """
    if constraints.after_year is None and constraints.before_year is None:
        return None, None
    mindate = (
        f"{constraints.after_year}/01/01"
        if constraints.after_year is not None
        else f"{MIN_YEAR}/01/01"
    )
    maxdate = (
        f"{constraints.before_year - 1}/12/31"
        if constraints.before_year is not None
        else f"{MAX_YEAR}/12/31"
    )
    return mindate, maxdate


def corpus_scope_key(corpus_hash: str) -> str:
    """Derive the co-occurrence scope key for a retrieved corpus hash."""
    return f"corpus:{corpus_hash[:16]}"
