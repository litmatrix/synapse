"""Tests for the golden benchmark case registry."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from synapse.eval.cases import CASES, GoldenCase, GoldenConcept, get_case, list_cases, select_cases


def test_registry_contains_required_cases() -> None:
    assert set(CASES) == {
        "fish_oil_raynaud_1986",
        "magnesium_migraine_1988",
        "aspirin_headache_control",
    }
    assert [case.id for case in list_cases()] == sorted(CASES)

    fish = get_case("fish_oil_raynaud_1986")
    assert fish.positive is True
    assert fish.before_year == 1986
    assert fish.entity_a_text == "fish oil"
    assert fish.entity_c_text == "raynaud"
    assert fish.llm_max_calls is not None and fish.llm_max_calls > 0

    magnesium = get_case("magnesium_migraine_1988")
    assert magnesium.positive is True
    assert magnesium.before_year == 1988
    assert magnesium.entity_a_text == "magnesium"
    assert magnesium.entity_c_text == "migraine"

    control = get_case("aspirin_headache_control")
    assert control.positive is False
    assert control.expected_novel is False
    assert control.golden_concepts == []


def test_positive_cases_have_aliases_for_golden_concepts() -> None:
    for case in list_cases():
        if not case.positive:
            continue
        assert case.golden_concepts
        for concept in case.golden_concepts:
            assert concept.canonical_name
            assert any(alias.strip() for alias in [concept.canonical_name, *concept.aliases])


def test_get_case_missing_raises_lookup_error() -> None:
    with pytest.raises(LookupError):
        get_case("missing")


def test_select_cases_sorted_deduplicated_and_unknown_checked() -> None:
    selected = select_cases(
        ["magnesium_migraine_1988", "fish_oil_raynaud_1986", "magnesium_migraine_1988"]
    )
    assert [case.id for case in selected] == [
        "fish_oil_raynaud_1986",
        "magnesium_migraine_1988",
    ]
    assert [case.id for case in select_cases()] == sorted(CASES)
    with pytest.raises(LookupError):
        select_cases(["missing"])


def test_case_validation_rules() -> None:
    with pytest.raises(ValidationError):
        GoldenCase(
            id="positive_without_concepts",
            entity_a_text="a",
            entity_c_text="c",
            positive=True,
            golden_concepts=[],
        )
    with pytest.raises(ValidationError):
        GoldenCase(
            id="control_expecting_novel",
            entity_a_text="a",
            entity_c_text="c",
            positive=False,
            expected_novel=True,
            golden_concepts=[],
        )
    with pytest.raises(ValidationError):
        GoldenConcept(id="", canonical_name="x")
