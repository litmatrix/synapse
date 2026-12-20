"""Tests for RunConfig fingerprinting and settings overrides."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from synapse.config import LLMSettings
from synapse.core.queries import RetrievalConstraints
from synapse.pipeline.config import RunConfig, code_versions


def test_run_config_defaults_and_normalization() -> None:
    config = RunConfig(
        entity_a_text="  fish oil ",
        entity_c_text=" raynaud ",
        a_synonyms=["fish oils", " Fish Oil ", ""],
        c_synonyms=("Raynaud's",),
    )

    assert config.entity_a_text == "fish oil"
    assert config.entity_c_text == "raynaud"
    assert config.a_synonyms == ("fish oil", "fish oils")
    assert config.c_synonyms == ("raynaud's",)
    assert config.retrieval == RetrievalConstraints()
    assert config.pipeline_version == "0.1.0"

    with pytest.raises(ValidationError):
        RunConfig(entity_a_text=" ", entity_c_text="raynaud")


def test_fingerprint_is_stable_and_sensitive_to_scientific_config() -> None:
    base = RunConfig(entity_a_text="fish oil", entity_c_text="raynaud")
    same_a = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        a_synonyms=["z", "a"],
        output_dir=None,
        llm={"max_calls": 5},
    )
    same_b = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        a_synonyms=["A", "Z"],
        llm={"max_tokens": 999},
    )

    assert len(base.fingerprint()) == 64
    assert base.fingerprint() == base.fingerprint()
    assert same_a.fingerprint() == same_b.fingerprint()
    assert base.fingerprint() != same_a.fingerprint()

    variants = [
        RunConfig(entity_a_text="curcumin", entity_c_text="raynaud"),
        RunConfig(entity_a_text="fish oil", entity_c_text="migraine"),
        RunConfig(
            entity_a_text="fish oil",
            entity_c_text="raynaud",
            a_synonyms=["fish oils"],
        ),
        RunConfig(
            entity_a_text="fish oil",
            entity_c_text="raynaud",
            retrieval=RetrievalConstraints(before_year=1986),
        ),
        RunConfig(
            entity_a_text="fish oil",
            entity_c_text="raynaud",
            llm={"model": "anthropic/claude"},
        ),
        RunConfig(
            entity_a_text="fish oil",
            entity_c_text="raynaud",
            pipeline_version="9.9.9",
        ),
    ]
    hashes = {config.fingerprint() for config in [base, *variants]}
    assert len(hashes) == len(variants) + 1


def test_fingerprint_ignores_output_dir_and_budgets() -> None:
    base = RunConfig(entity_a_text="fish oil", entity_c_text="raynaud")
    with_path = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        output_dir="/tmp/other",
    )
    with_budgets = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        llm={"max_calls": 1, "max_tokens": 10, "max_cost_usd": 0.01},
    )

    assert base.fingerprint() == with_path.fingerprint()
    assert base.fingerprint() == with_budgets.fingerprint()


def test_code_versions_are_in_fingerprint_payload() -> None:
    config = RunConfig(entity_a_text="fish oil", entity_c_text="raynaud")
    payload = config._fingerprint_payload()

    assert payload["code_versions"] == code_versions()
    assert set(code_versions()) == {
        "scoring",
        "synthesis_prompt",
        "critic_prompt",
        "protocol_prompt",
        "confidence_rubric",
        "novelty_rubric",
    }


def test_snapshot_and_effective_llm_settings() -> None:
    base = LLMSettings(model="base-model", max_calls=50, max_tokens=200_000)
    config = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        llm={
            "model": "override-model",
            "critic_model": "critic-model",
            "max_calls": 3,
            "max_cost_usd": 1.5,
        },
    )

    snapshot = config.to_snapshot()
    assert snapshot["config_hash"] == config.fingerprint()
    assert snapshot["config"]["entity_a_text"] == "fish oil"
    assert snapshot["config"]["llm"]["max_calls"] == 3
    assert "api_key" not in str(snapshot).lower()

    effective = config.effective_llm_settings(base)
    assert effective.model == "override-model"
    assert effective.critic_model == "critic-model"
    assert effective.max_calls == 3
    assert effective.max_tokens == 200_000
    assert effective.max_cost_usd == 1.5
    assert base.model == "base-model"
    assert base.max_calls == 50

    unchanged = RunConfig(entity_a_text="a", entity_c_text="c").effective_llm_settings(base)
    assert unchanged == base


def test_fingerprint_survives_snapshot_roundtrip() -> None:
    original = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        retrieval=RetrievalConstraints(before_year=1986),
        llm={"model": "custom-model", "max_calls": 7},
    )
    snapshot = original.to_snapshot()
    reloaded = RunConfig.model_validate(snapshot["config"])

    assert reloaded.fingerprint() == original.fingerprint()
    assert reloaded.fingerprint() == snapshot["config_hash"]
