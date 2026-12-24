"""Tests for seed-paper identifier normalization and parsing."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from synapse.core.seeds import (
    SeedExpansionConstraints,
    SeedPaper,
    normalize_doi,
    normalize_pmid,
    parse_seed_expansion_directions,
    parse_seed_lines,
)


def test_normalize_pmid() -> None:
    assert normalize_pmid("12345678") == "12345678"
    assert normalize_pmid("PMID: 12345678") == "12345678"
    assert normalize_pmid("00042") == "42"

    with pytest.raises(ValueError):
        normalize_pmid("")
    with pytest.raises(ValueError):
        normalize_pmid("abc")
    with pytest.raises(ValueError):
        normalize_pmid("0")


def test_normalize_doi() -> None:
    assert normalize_doi("10.1000/ABC") == "10.1000/abc"
    assert normalize_doi("doi:10.1000/ABC") == "10.1000/abc"
    assert normalize_doi("https://doi.org/10.1000/ABC") == "10.1000/abc"
    assert normalize_doi("http://dx.doi.org/10.1000/abc") == "10.1000/abc"

    with pytest.raises(ValueError):
        normalize_doi("10.1000/abc def")
    with pytest.raises(ValueError):
        normalize_doi("not-a-doi")
    with pytest.raises(ValueError):
        normalize_doi("10./suffix")


def test_seed_paper_from_text_variants() -> None:
    assert SeedPaper.from_text("12345") == SeedPaper(kind="pmid", value="12345")
    assert SeedPaper.from_text("PMID:12345") == SeedPaper(kind="pmid", value="12345")
    assert SeedPaper.from_text("10.1000/ABC") == SeedPaper(kind="doi", value="10.1000/abc")
    assert SeedPaper.from_text("doi:10.1000/ABC") == SeedPaper(kind="doi", value="10.1000/abc")
    assert SeedPaper.from_text("https://doi.org/10.1000/ABC") == SeedPaper(
        kind="doi", value="10.1000/abc"
    )
    assert SeedPaper(kind="doi", value="DOI:10.2000/XYZ").canonical == "doi:10.2000/xyz"

    with pytest.raises(ValueError):
        SeedPaper.from_text("")
    with pytest.raises(ValueError):
        SeedPaper.from_text("paper title")
    with pytest.raises(ValidationError):
        SeedPaper(kind="pmid", value="not-digits")
    with pytest.raises(ValidationError):
        SeedPaper(kind="pmid", value="1", extra="forbidden")


def test_parse_seed_lines_splits_comments_dedupes_and_sorts() -> None:
    text = """
    PMID:202
    10.1000/Z
    # comment
    202
    https://doi.org/10.1000/z
    """

    seeds = parse_seed_lines(text)

    assert [seed.canonical for seed in seeds] == ["doi:10.1000/z", "pmid:202"]


def test_parse_seed_expansion_directions() -> None:
    assert parse_seed_expansion_directions("both") == frozenset({"references", "citations"})
    assert parse_seed_expansion_directions("references") == frozenset({"references"})
    assert parse_seed_expansion_directions("Citations") == frozenset({"citations"})
    assert parse_seed_expansion_directions("references,citations") == frozenset(
        {"references", "citations"}
    )
    assert parse_seed_expansion_directions("none") == frozenset()

    with pytest.raises(ValueError):
        parse_seed_expansion_directions("invalid")


def test_seed_expansion_constraints_defaults_and_validation() -> None:
    constraints = SeedExpansionConstraints()

    assert constraints.directions == frozenset({"references", "citations"})
    assert constraints.max_hops == 1
    assert constraints.max_results_per_seed == 25
    assert constraints.max_seeds_per_side == 50
    assert constraints.max_nodes_per_hop == 50
    assert constraints.max_nodes_total == 500
    assert constraints.max_edges_total == 5000
    assert constraints.max_paths_per_target == 2
    assert constraints.max_paths_total == 1000
    assert constraints.max_lookups_total == 500
    assert constraints.chase_entity_roots is False
    assert constraints.entity_roots_per_side == 10

    with pytest.raises(ValidationError):
        SeedExpansionConstraints(max_hops=0)
    with pytest.raises(ValidationError):
        SeedExpansionConstraints(max_results_per_seed=0)
    with pytest.raises(ValidationError):
        SeedExpansionConstraints(max_nodes_per_hop=0)
    with pytest.raises(ValidationError):
        SeedExpansionConstraints(directions=frozenset({"unknown"}))  # type: ignore[arg-type]
