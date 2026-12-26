"""Tests for domain profile schemas and the biomedical pack."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from synapse.core.bridges import SCORING_VERSION
from synapse.core.scoring import (
    CONFIDENCE_RUBRIC_VERSION,
    CONFIDENCE_WEIGHTS,
    NOVELTY_RUBRIC_VERSION,
    NOVELTY_WEIGHTS,
)
from synapse.domains import registry as domain_registry
from synapse.domains.base import (
    ConceptSchema,
    ConceptTypeSpec,
    ConfidenceScoringSpec,
    DomainProfile,
    NoveltyScoringSpec,
    ScoringProfile,
    ScoringThresholds,
    domain_profile_hash,
    scoring_profile_hash,
)
from synapse.domains.biomedical import BIOMEDICAL_PROFILE
from synapse.domains.engineering import ENGINEERING_PROFILE
from synapse.domains.registry import (
    apply_domain_profile_overrides,
    available_domain_profiles,
    get_domain_profile,
    load_domain_profile,
    resolve_domain_profile,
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
    assert profile.scoring.thresholds == ScoringThresholds()
    assert profile.scoring.confidence_spec == ConfidenceScoringSpec()
    assert profile.scoring.novelty_spec == NoveltyScoringSpec()
    assert all(section.min_items == 1 for section in profile.validation.sections)
    assert all(section.requires_evidence is False for section in profile.validation.sections)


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


def test_scoring_profile_declarative_specs_and_thresholds_validate() -> None:
    with pytest.raises(ValidationError):
        ScoringThresholds(novel_threshold=40.0, semi_novel_threshold=70.0)
    with pytest.raises(ValidationError):
        ConfidenceScoringSpec(support_cap=0.0)
    with pytest.raises(ValidationError):
        ConfidenceScoringSpec(
            mechanistic_role_weight=0.0,
            mechanistic_direction_weight=0.0,
            mechanistic_quote_weight=0.0,
        )
    with pytest.raises(ValidationError):
        ConfidenceScoringSpec(critic_verdict_scores={"accept": 1.2})
    with pytest.raises(ValidationError):
        NoveltyScoringSpec(direct_absence_full=1.2)


def test_load_domain_profile_from_json_and_register(tmp_path: Path) -> None:
    profile = ENGINEERING_PROFILE.model_copy(update={"name": "file-profile-test"})
    path = tmp_path / "profile.json"
    path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")

    loaded = load_domain_profile(path)
    assert loaded == profile
    assert load_domain_profile(path, register=True) == profile
    try:
        assert get_domain_profile("file-profile-test") == profile
    finally:
        domain_registry._PROFILES.pop("file-profile-test", None)

    with pytest.raises(FileNotFoundError):
        load_domain_profile(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid domain profile file"):
        load_domain_profile(bad)
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps({"name": "broken"}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid domain profile file"):
        load_domain_profile(invalid)


def test_apply_domain_profile_overrides_deep_merges_and_validates() -> None:
    overridden = apply_domain_profile_overrides(
        ENGINEERING_PROFILE,
        {
            "version": "2",
            "scoring": {
                "thresholds": {
                    "novel_threshold": 85.0,
                    "semi_novel_threshold": 45.0,
                },
                "confidence_spec": {"support_cap": 5.0},
            },
            "validation": {
                "version": "custom-validation-v2",
                "sections": [
                    {
                        "name": "objective",
                        "title": "Objective",
                        "required": True,
                        "min_items": 2,
                        "requires_evidence": True,
                    }
                ],
            },
        },
    )

    assert overridden.version == "2"
    assert overridden.scoring.thresholds.novel_threshold == 85.0
    assert overridden.scoring.thresholds.semi_novel_threshold == 45.0
    assert overridden.scoring.confidence_spec.support_cap == 5.0
    assert overridden.validation.version == "custom-validation-v2"
    assert len(overridden.validation.sections) == 1
    assert overridden.validation.sections[0].min_items == 2
    assert overridden.validation.sections[0].requires_evidence is True
    assert ENGINEERING_PROFILE.scoring.thresholds.novel_threshold == 70.0
    assert len(ENGINEERING_PROFILE.validation.sections) > 1

    with pytest.raises(ValueError, match="invalid domain profile overrides"):
        apply_domain_profile_overrides(
            ENGINEERING_PROFILE,
            {"scoring": {"thresholds": {"novel_threshold": 30.0, "semi_novel_threshold": 60.0}}},
        )
    with pytest.raises(ValueError, match="invalid domain profile overrides"):
        apply_domain_profile_overrides(ENGINEERING_PROFILE, {"unknown_field": True})


def test_get_and_resolve_domain_profile_with_overrides_and_file(tmp_path: Path) -> None:
    overridden = get_domain_profile(
        "engineering",
        overrides={"scoring": {"thresholds": {"novel_threshold": 90.0}}},
    )
    assert overridden.scoring.thresholds.novel_threshold == 90.0
    assert ENGINEERING_PROFILE.scoring.thresholds.novel_threshold == 70.0

    path = tmp_path / "engineering.json"
    path.write_text(ENGINEERING_PROFILE.model_dump_json(), encoding="utf-8")
    resolved = resolve_domain_profile(
        "biomedical",
        path=path,
        overrides={"validation": {"version": "file-override-v2"}},
    )
    assert resolved.name == "engineering"
    assert resolved.validation.version == "file-override-v2"
    assert resolve_domain_profile("engineering") is ENGINEERING_PROFILE


def test_profile_hashes_are_stable_and_change_with_overrides() -> None:
    assert domain_profile_hash(ENGINEERING_PROFILE) == domain_profile_hash(ENGINEERING_PROFILE)
    assert len(domain_profile_hash(ENGINEERING_PROFILE)) == 64
    assert scoring_profile_hash(ENGINEERING_PROFILE.scoring) == scoring_profile_hash(
        ENGINEERING_PROFILE.scoring
    )
    overridden = apply_domain_profile_overrides(
        ENGINEERING_PROFILE,
        {"scoring": {"thresholds": {"novel_threshold": 88.0}}},
    )
    assert domain_profile_hash(overridden) != domain_profile_hash(ENGINEERING_PROFILE)
    assert scoring_profile_hash(overridden.scoring) != scoring_profile_hash(
        ENGINEERING_PROFILE.scoring
    )
    assert isinstance(overridden, DomainProfile)
