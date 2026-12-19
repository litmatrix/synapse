"""Tests for Stage 1 query construction and constraints."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from synapse.core.queries import (
    QuerySpec,
    RetrievalConstraints,
    build_direct_query,
    build_entity_query,
    corpus_scope_key,
    date_bounds,
    normalize_phrase,
)


def test_normalize_phrase_collapses_whitespace_and_quotes() -> None:
    assert normalize_phrase('  "Fish   oil"  ') == "Fish oil"
    assert normalize_phrase("Raynaud’s   disease") == "Raynaud’s disease"
    assert normalize_phrase("“fish oil”") == "fish oil"


def test_normalize_phrase_rejects_empty_values() -> None:
    with pytest.raises(ValueError):
        normalize_phrase("   ")
    with pytest.raises(ValueError):
        normalize_phrase('""')


def test_query_spec_deduplicates_phrases_case_insensitively() -> None:
    spec = QuerySpec(text="fish oil", synonyms=("fish oils", "Fish Oil", "Fish Oils"))

    assert spec.phrases() == ["fish oil", "fish oils"]


def test_build_entity_query_tiab_only() -> None:
    spec = QuerySpec(text="fish oil", synonyms=("fish oils",))

    query = build_entity_query(spec)

    assert query == '("fish oil"[tiab] OR "fish oils"[tiab])'


def test_build_entity_query_with_mesh() -> None:
    spec = QuerySpec(text="fish oil")

    query = build_entity_query(spec, include_mesh=True)

    assert query == '("fish oil"[tiab] OR "fish oil"[MeSH Terms])'


def test_build_entity_query_rejects_empty_phrase() -> None:
    with pytest.raises(ValueError):
        build_entity_query(QuerySpec(text="  "))


def test_build_direct_query() -> None:
    assert build_direct_query('("a"[tiab])', '("c"[tiab])') == '(("a"[tiab])) AND (("c"[tiab]))'


def test_date_bounds() -> None:
    no_cutoff = RetrievalConstraints()
    assert date_bounds(no_cutoff) == (None, None)

    before = RetrievalConstraints(before_year=1986)
    assert date_bounds(before) == ("1800/01/01", "1985/12/31")

    after = RetrievalConstraints(after_year=1980)
    assert date_bounds(after) == ("1980/01/01", "2200/12/31")

    window = RetrievalConstraints(after_year=1980, before_year=1986)
    assert date_bounds(window) == ("1980/01/01", "1985/12/31")


def test_constraints_validate_year_range() -> None:
    with pytest.raises(ValidationError):
        RetrievalConstraints(after_year=1990, before_year=1986)
    with pytest.raises(ValidationError):
        RetrievalConstraints(before_year=1700)
    with pytest.raises(ValidationError):
        RetrievalConstraints(max_search_ids=10_001)
    with pytest.raises(ValidationError):
        RetrievalConstraints(max_papers_per_side=0)
    with pytest.raises(ValidationError):
        RetrievalConstraints(max_direct_overlap_ratio=1.5)


def test_constraints_defaults() -> None:
    constraints = RetrievalConstraints()

    assert constraints.max_papers_per_side == 500
    assert constraints.max_search_ids == 2000
    assert constraints.max_direct_ids == 200
    assert constraints.include_mesh is False
    assert constraints.citation_check_limit == 10
    assert constraints.max_direct_overlap_ratio == pytest.approx(0.01)


def test_corpus_scope_key() -> None:
    assert corpus_scope_key("0123456789abcdef" + "0" * 48) == "corpus:0123456789abcdef"
