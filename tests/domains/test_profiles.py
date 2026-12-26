"""Tests for domain profile schemas and the biomedical pack."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from synapse.core.bridges import SCORING_VERSION
from synapse.core.scoring import (
    CONFIDENCE_RUBRIC_VERSION,
    CONFIDENCE_WEIGHTS,
    NOVELTY_RUBRIC_VERSION,
    NOVELTY_WEIGHTS,
)
from synapse.domains.base import ConceptSchema, ConceptTypeSpec, ScoringProfile
from synapse.domains.biomedical import BIOMEDICAL_PROFILE
from synapse.domains.engineering import ENGINEERING_PROFILE
from synapse.domains.registry import (
    available_domain_profiles,
    get_domain_profile,
)


def test_biomedical_profile_matches_existing_biomedical_behavior() -> None:
    profile = get_domain_profile()

    assert profile.name == "biomedical"
    assert BIOMEDICAL_PROFILE is profile
    assert "biomedical" in available_domain_profiles()
    assert profile.sources == ("pubmed", "europepmc")
    assert profile.default_extractor == "pubtator3"
    assert profile.citation_source == "europepmc"
    assert profile.concepts.id == "biomedical-concepts"
    assert set(profile.concepts.default_allowed_types) == {
        "GENE",
        "CHEMICAL",
        "DISEASE",
        "PATHWAY",
    }
    assert {"A_to_B", "B_to_C"} <= set(profile.claims.chain_roles)
    assert {"increases", "decreases", "unknown"} <= profile.claims.relation_names
    assert profile.claims.relation_polarity("increases") == "positive"
    assert profile.claims.relation_polarity("activates") == "positive"
    assert profile.claims.relation_polarity("decreases") == "negative"
    assert profile.claims.relation_polarity("inhibits") == "negative"
    assert profile.claims.relation_polarity("co_occurs") == "neutral"
    assert profile.claims.relation_directed("co_occurs") is False
    assert profile.validation.id == "biomedical-experimental-protocol"
    assert profile.validation.version == "protocol-v1"
    assert profile.validation.schema_name == "ExperimentalProtocol"
    assert "biomedical scientist" in profile.validation.system_prompt
    assert "ExperimentalProtocol" in profile.validation.system_prompt
    assert "in vivo/in vitro" in profile.validation.task_instructions
    section_names = [section.name for section in profile.validation.sections]
    assert section_names == [
        "objective",
        "models",
        "cell_lines",
        "doses",
        "controls",
        "readouts",
        "falsification_criteria",
        "timeline",
        "limitations",
    ]
    assert profile.scoring.confidence_rubric_version == CONFIDENCE_RUBRIC_VERSION
    assert profile.scoring.confidence_weights == CONFIDENCE_WEIGHTS
    assert profile.scoring.novelty_rubric_version == NOVELTY_RUBRIC_VERSION
    assert profile.scoring.novelty_weights == NOVELTY_WEIGHTS
    assert profile.scoring.bridge_scoring_version == SCORING_VERSION


def test_engineering_profile_is_registered() -> None:
    profile = get_domain_profile("engineering")

    assert profile is ENGINEERING_PROFILE
    assert "engineering" in available_domain_profiles()
    assert profile.sources == ("upload",)
    assert profile.default_extractor == "llm"
    assert profile.citation_source is None
    assert {"SYSTEM", "COMPONENT", "MATERIAL", "FAILURE_MODE"} <= profile.concepts.type_names
    assert {"causes", "improves", "requires", "unknown"} <= profile.claims.relation_names
    assert profile.claims.relation_polarity("causes") == "positive"
    assert profile.claims.relation_polarity("improves") == "positive"
    assert profile.claims.relation_polarity("enables") == "positive"
    assert profile.claims.relation_polarity("degrades") == "negative"
    assert profile.claims.relation_polarity("prevents") == "negative"
    assert profile.claims.relation_polarity("correlates_with") == "neutral"
    assert profile.claims.relation_polarity("unknown") == "neutral"
    assert profile.claims.relation_directed("correlates_with") is False
    assert profile.claims.relation_directed("causes") is True
    assert profile.validation.id == "engineering-validation-plan"
    assert profile.validation.version == "engineering-validation-v1"
    assert profile.scoring.confidence_rubric_version == "engineering-confidence-rubric-v1"


def test_unknown_domain_profile_is_rejected() -> None:
    with pytest.raises(LookupError, match="unknown domain profile"):
        get_domain_profile("does-not-exist")


def test_concept_schema_validates_default_types() -> None:
    schema = ConceptSchema(
        id="concepts",
        version="1",
        types=(
            ConceptTypeSpec(name="COMPONENT", label="Component"),
            ConceptTypeSpec(name="METRIC", label="Metric"),
        ),
        default_allowed_types=("COMPONENT",),
    )
    assert schema.type_names == frozenset({"COMPONENT", "METRIC"})
    assert schema.label_for("COMPONENT") == "Component"

    with pytest.raises(ValidationError):
        ConceptSchema(
            id="concepts",
            version="1",
            types=(ConceptTypeSpec(name="COMPONENT", label="Component"),),
            default_allowed_types=("UNKNOWN",),
        )
    with pytest.raises(ValidationError):
        ConceptSchema(
            id="concepts",
            version="1",
            types=(
                ConceptTypeSpec(name="A", label="A"),
                ConceptTypeSpec(name="A", label="Duplicate"),
            ),
            default_allowed_types=("A",),
        )


def test_scoring_profile_rejects_invalid_weights() -> None:
    with pytest.raises(ValidationError):
        ScoringProfile(
            confidence_rubric_version="v1",
            confidence_weights={"a": -0.1},
            novelty_rubric_version="v1",
            novelty_weights={"b": 1.0},
        )
    with pytest.raises(ValidationError):
        ScoringProfile(
            confidence_rubric_version="v1",
            confidence_weights={},
            novelty_rubric_version="v1",
            novelty_weights={"b": 1.0},
        )
