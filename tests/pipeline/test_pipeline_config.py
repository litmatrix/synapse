"""Tests for RunConfig fingerprinting and settings overrides."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from synapse.config import LLMSettings
from synapse.core.bridge_paths import BRIDGE_PATH_VERSION, BridgePathConstraints
from synapse.core.claims import (
    BIOMEDICAL_CLAIM_PROMPT_VERSION,
    CLAIM_SCHEMA_VERSION,
    ClaimExtractionConstraints,
)
from synapse.core.queries import RetrievalConstraints
from synapse.core.seeds import RetrievalMode, SeedExpansionConstraints, SeedPaper
from synapse.core.similar_work import SimilarWorkConstraints
from synapse.domains import registry as domain_registry
from synapse.domains.biomedical import BIOMEDICAL_PROFILE
from synapse.domains.engineering import ENGINEERING_PROFILE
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


def test_claim_extraction_options_affect_fingerprint_and_snapshot() -> None:
    base = RunConfig(entity_a_text="fish oil", entity_c_text="raynaud")
    enabled = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        claims=ClaimExtractionConstraints(
            enabled=True,
            max_claims_per_document=5,
            max_batches_per_document=2,
        ),
    )

    assert base.claims == ClaimExtractionConstraints()
    assert "claims" not in base._fingerprint_payload()
    assert enabled.fingerprint() != base.fingerprint()
    payload = enabled._fingerprint_payload()
    assert payload["claims"]["constraints"]["enabled"] is True
    assert payload["claims"]["constraints"]["max_claims_per_document"] == 5
    assert payload["claims"]["constraints"]["max_batches_per_document"] == 2
    assert payload["claims"]["prompt_template_version"] == BIOMEDICAL_CLAIM_PROMPT_VERSION
    assert payload["claims"]["schema_version"] == CLAIM_SCHEMA_VERSION
    snapshot = enabled.to_snapshot()
    reloaded = RunConfig.model_validate(snapshot["config"])
    assert reloaded == enabled
    assert reloaded.fingerprint() == enabled.fingerprint()

    limit_only = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        claims=ClaimExtractionConstraints(max_claims_per_document=3),
    )
    assert limit_only.fingerprint() != base.fingerprint()


def test_bridge_path_options_affect_fingerprint_and_snapshot() -> None:
    base = RunConfig(entity_a_text="fish oil", entity_c_text="raynaud")
    assert base.bridge_paths == BridgePathConstraints()
    assert "bridge_paths" not in base._fingerprint_payload()

    tuned = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        bridge_paths=BridgePathConstraints(max_hops=2, max_paths=12),
    )
    assert tuned.fingerprint() != base.fingerprint()
    payload = tuned._fingerprint_payload()
    assert payload["bridge_paths"]["version"] == BRIDGE_PATH_VERSION
    assert payload["bridge_paths"]["constraints"]["max_hops"] == 2
    assert payload["bridge_paths"]["constraints"]["max_paths"] == 12

    snapshot = tuned.to_snapshot()
    assert snapshot["config_hash"] == tuned.fingerprint()
    reloaded = RunConfig.model_validate(snapshot["config"])
    assert reloaded.bridge_paths == tuned.bridge_paths
    assert reloaded.fingerprint() == tuned.fingerprint()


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


def test_domain_profile_config_validation_and_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = RunConfig(entity_a_text="fish oil", entity_c_text="raynaud")
    assert base.domain_profile == "biomedical"

    with pytest.raises(ValidationError, match="unknown domain profile"):
        RunConfig(
            entity_a_text="fish oil",
            entity_c_text="raynaud",
            domain_profile="missing-domain",
        )

    custom_profile = BIOMEDICAL_PROFILE.model_copy(update={"name": "custom-test", "version": "7"})
    monkeypatch.setitem(domain_registry._PROFILES, "custom-test", custom_profile)
    custom = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        domain_profile="custom-test",
    )
    assert custom.fingerprint() != base.fingerprint()
    snapshot = custom.to_snapshot()
    assert snapshot["config"]["domain_profile"] == "custom-test"
    reloaded = RunConfig.model_validate(snapshot["config"])
    assert reloaded.domain_profile == "custom-test"
    assert reloaded.fingerprint() == custom.fingerprint()
    assert custom._fingerprint_payload()["domain_profile"] == {
        "name": "custom-test",
        "version": "7",
    }


def test_citation_chase_options_and_extension_version_affect_fingerprints() -> None:
    base_entity = RunConfig(entity_a_text="fish oil", entity_c_text="raynaud")
    chase_entity = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        seed_expansion=SeedExpansionConstraints(
            chase_entity_roots=True,
            max_hops=2,
            max_nodes_per_hop=10,
            max_nodes_total=50,
            max_edges_total=500,
            max_paths_total=50,
            max_paths_per_target=1,
            max_lookups_total=40,
        ),
    )
    assert chase_entity.fingerprint() != base_entity.fingerprint()
    assert chase_entity._fingerprint_payload()["retrieval_extension_version"] == (
        "entity-citation-chase-v1"
    )
    assert chase_entity._fingerprint_payload()["seed_expansion"]["chase_entity_roots"] is True
    assert chase_entity._fingerprint_payload()["seed_expansion"]["max_nodes_total"] == 50
    snapshot = chase_entity.to_snapshot()
    assert snapshot["config"]["seed_expansion"]["max_lookups_total"] == 40
    assert RunConfig.model_validate(snapshot["config"]) == chase_entity

    seed_base = RunConfig(
        retrieval_mode=RetrievalMode.SEED_PAPERS,
        seed_papers_a=["101"],
        seed_papers_c=["201"],
        seed_expansion=SeedExpansionConstraints(directions=frozenset({"references"})),
    )
    seed_bounded = RunConfig(
        retrieval_mode=RetrievalMode.SEED_PAPERS,
        seed_papers_a=["101"],
        seed_papers_c=["201"],
        seed_expansion=SeedExpansionConstraints(
            directions=frozenset({"references"}),
            max_nodes_per_hop=10,
        ),
    )
    assert seed_base.fingerprint() != seed_bounded.fingerprint()
    payload = seed_bounded._fingerprint_payload()
    assert payload["retrieval_extension_version"] == "seed-hybrid-v3"
    assert payload["seed_expansion"]["max_nodes_per_hop"] == 10
    assert payload["seed_expansion"]["max_paths_per_target"] == 2
    assert payload["similar_work"]["enabled"] is None

    similar_seed = RunConfig(
        retrieval_mode=RetrievalMode.SEED_PAPERS,
        seed_papers_a=["101"],
        seed_papers_c=["201"],
        similar_work=SimilarWorkConstraints(
            enabled=True,
            methods=frozenset({"bibliographic_coupling"}),
            max_anchors_per_side=4,
            max_candidates_per_side=20,
        ),
    )
    assert similar_seed.fingerprint() != seed_bounded.fingerprint()
    similar_payload = similar_seed._fingerprint_payload()
    assert similar_payload["similar_work"]["enabled"] is True
    assert similar_payload["similar_work"]["max_anchors_per_side"] == 4
    assert similar_payload["similar_work"]["max_candidates_per_side"] == 20
    assert RunConfig.model_validate(similar_seed.to_snapshot()["config"]) == similar_seed

    entity_similar = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        similar_work=SimilarWorkConstraints(enabled=True),
    )
    assert entity_similar.fingerprint() != base_entity.fingerprint()
    assert entity_similar._fingerprint_payload()["retrieval_extension_version"] == (
        "entity-similar-work-v1"
    )


def test_entity_pair_fingerprint_is_unchanged_by_seed_fields() -> None:
    config = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        a_synonyms=["fish oils"],
        c_synonyms=["raynaud's disease"],
        retrieval=RetrievalConstraints(before_year=1986),
    )

    assert config.retrieval_mode is RetrievalMode.ENTITY_PAIR
    assert config.seed_papers_a == ()
    assert config.seed_papers_c == ()
    assert config.seed_expansion == SeedExpansionConstraints()
    assert (
        config.fingerprint() == "88da7fd9276e593d6b9db804f273a8af632f146b2cb9025ced8b2ea5b0ffcbbe"
    )


def test_seed_and_hybrid_mode_validation() -> None:
    seed_a = SeedPaper(kind="pmid", value="101")
    seed_c = SeedPaper(kind="doi", value="10.1000/c")

    with pytest.raises(ValidationError):
        RunConfig(entity_a_text="fish oil", entity_c_text="raynaud", seed_papers_a=[seed_a])
    with pytest.raises(ValidationError):
        RunConfig(
            retrieval_mode=RetrievalMode.SEED_PAPERS,
            seed_papers_a=[seed_a],
        )
    with pytest.raises(ValidationError):
        RunConfig(
            entity_a_text="fish oil",
            entity_c_text="raynaud",
            retrieval_mode=RetrievalMode.SEED_PAPERS,
        )
    with pytest.raises(ValidationError):
        RunConfig(
            entity_a_text="fish oil",
            entity_c_text="raynaud",
            retrieval_mode=RetrievalMode.HYBRID,
        )
    with pytest.raises(ValidationError):
        RunConfig(
            entity_a_text=" ",
            retrieval_mode=RetrievalMode.HYBRID,
            seed_papers_a=[seed_a],
        )
    with pytest.raises(ValidationError):
        RunConfig(
            retrieval_mode=RetrievalMode.SEED_PAPERS,
            seed_papers_a=[seed_a],
            seed_papers_c=[seed_a],
        )

    seed_only = RunConfig(
        retrieval_mode=RetrievalMode.SEED_PAPERS,
        seed_papers_a=["101"],
        seed_papers_c=["10.1000/C"],
    )
    assert seed_only.entity_a_text == "Seed literature A"
    assert seed_only.entity_c_text == "Seed literature C"
    assert seed_only.seed_papers_a == (seed_a,)
    assert seed_only.seed_papers_c == (seed_c,)

    hybrid = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        retrieval_mode=RetrievalMode.HYBRID,
        seed_papers_a=["101"],
    )
    assert hybrid.seed_papers_a == (seed_a,)
    assert hybrid.seed_papers_c == ()


def test_seed_mode_fingerprints_and_snapshot_roundtrip() -> None:
    base = RunConfig(entity_a_text="fish oil", entity_c_text="raynaud")
    seed_only = RunConfig(
        retrieval_mode=RetrievalMode.SEED_PAPERS,
        seed_papers_a=[SeedPaper(kind="pmid", value="101")],
        seed_papers_c=[SeedPaper(kind="pmid", value="201")],
    )
    seed_only_reordered = RunConfig(
        retrieval_mode=RetrievalMode.SEED_PAPERS,
        seed_papers_a=["PMID:101", "101"],
        seed_papers_c=["201"],
    )
    hybrid = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        retrieval_mode=RetrievalMode.HYBRID,
        seed_papers_a=["101"],
        seed_papers_c=["201"],
    )
    hybrid_no_expansion = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        retrieval_mode=RetrievalMode.HYBRID,
        seed_papers_a=["101"],
        seed_papers_c=["201"],
        seed_expansion=SeedExpansionConstraints(directions=frozenset()),
    )

    assert seed_only.fingerprint() == seed_only_reordered.fingerprint()
    assert len({base.fingerprint(), seed_only.fingerprint(), hybrid.fingerprint()}) == 3
    assert hybrid_no_expansion.fingerprint() != hybrid.fingerprint()

    snapshot = hybrid.to_snapshot()
    reloaded = RunConfig.model_validate(snapshot["config"])

    assert reloaded == hybrid
    assert reloaded.fingerprint() == hybrid.fingerprint()
    payload = hybrid._fingerprint_payload()
    assert payload["seed_expansion"]["directions"] == ["citations", "references"]
    assert payload["similar_work"]["methods"] == ["bibliographic_coupling", "co_citation"]

    # JSON snapshot round-trips serialize frozensets as lists in arbitrary order.
    # Fingerprints must remain stable regardless of that list order.
    reordered_config = dict(snapshot["config"])
    reordered_config["seed_expansion"] = {
        **reordered_config["seed_expansion"],
        "directions": list(reversed(reordered_config["seed_expansion"]["directions"])),
    }
    reordered_config["similar_work"] = {
        **reordered_config["similar_work"],
        "methods": list(reversed(reordered_config["similar_work"]["methods"])),
    }
    reordered = RunConfig.model_validate(reordered_config)
    assert reordered == hybrid
    assert reordered.fingerprint() == hybrid.fingerprint()
    assert snapshot["config"]["retrieval_mode"] == "hybrid"
    assert snapshot["config"]["seed_papers_a"] == [{"kind": "pmid", "value": "101"}]


def test_domain_profile_overrides_and_file_affect_fingerprint_and_snapshot(
    tmp_path: Path,
) -> None:
    base = RunConfig(entity_a_text="fish oil", entity_c_text="raynaud")
    assert base.domain_profile_file is None
    assert base.domain_profile_overrides == {}
    assert "domain_profile" not in base._fingerprint_payload()

    overridden = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        domain_profile_overrides={
            "scoring": {
                "thresholds": {
                    "novel_threshold": 85.0,
                    "semi_novel_threshold": 45.0,
                }
            },
            "validation": {"version": "custom-validation-v2"},
        },
    )
    assert overridden.fingerprint() != base.fingerprint()
    payload = overridden._fingerprint_payload()
    assert payload["domain_profile"]["name"] == "biomedical"
    assert payload["domain_profile"]["version"] == "1"
    assert payload["domain_profile"]["overrides"]["validation"]["version"] == (
        "custom-validation-v2"
    )
    assert len(payload["domain_profile"]["profile_hash"]) == 64
    resolved = overridden.resolve_domain_profile()
    assert resolved.scoring.thresholds.novel_threshold == 85.0
    assert resolved.validation.version == "custom-validation-v2"
    snapshot = overridden.to_snapshot()
    assert snapshot["config_hash"] == overridden.fingerprint()
    reloaded = RunConfig.model_validate(snapshot["config"])
    assert reloaded == overridden
    assert reloaded.fingerprint() == overridden.fingerprint()
    assert reloaded.resolve_domain_profile().scoring.thresholds.novel_threshold == 85.0

    profile_path = tmp_path / "engineering.json"
    profile_path.write_text(
        json.dumps(ENGINEERING_PROFILE.model_dump(mode="json")),
        encoding="utf-8",
    )
    from_file = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        domain_profile="engineering",
        domain_profile_file=profile_path,
    )
    assert from_file.fingerprint() != base.fingerprint()
    assert from_file.resolve_domain_profile().name == "engineering"
    file_payload = from_file._fingerprint_payload()
    assert file_payload["domain_profile"]["name"] == "engineering"
    assert len(file_payload["domain_profile"]["profile_hash"]) == 64
    file_snapshot = from_file.to_snapshot()
    file_reloaded = RunConfig.model_validate(file_snapshot["config"])
    assert file_reloaded.fingerprint() == from_file.fingerprint()
    assert file_reloaded.resolve_domain_profile().name == "engineering"

    with pytest.raises(ValidationError, match="domain profile file not found"):
        RunConfig(
            entity_a_text="fish oil",
            entity_c_text="raynaud",
            domain_profile_file=tmp_path / "missing.json",
        )
    with pytest.raises(ValidationError, match="invalid domain profile overrides"):
        RunConfig(
            entity_a_text="fish oil",
            entity_c_text="raynaud",
            domain_profile_overrides={
                "scoring": {
                    "thresholds": {
                        "novel_threshold": 30.0,
                        "semi_novel_threshold": 60.0,
                    }
                }
            },
        )
