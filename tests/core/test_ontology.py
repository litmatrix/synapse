"""Fixture tests for deterministic ontology normalization, aliases, ambiguity, and overrides."""

from __future__ import annotations

from pathlib import Path

import pytest

from synapse.core.ontology import (
    OntologyMappingError,
    build_ontology_catalog,
    normalize_ontology_alias,
    resolve_ontology_surface,
    validate_ontology_spec,
)
from synapse.domains.base import (
    DomainProfile,
    OntologyAliasSpec,
    OntologyMappingSpec,
    OntologyOverrideSpec,
    OntologyTermSpec,
)
from synapse.domains.biomedical import BIOMEDICAL_PROFILE
from synapse.domains.engineering import ENGINEERING_PROFILE


def _profile_with_spec(spec: OntologyMappingSpec) -> DomainProfile:
    return BIOMEDICAL_PROFILE.model_copy(update={"ontology_mapping": spec})


def _ambiguous_spec(
    *,
    overrides: tuple[OntologyOverrideSpec, ...] = (),
    policy: str = "mark_ambiguous",
    follow_replacement: bool = False,
    allow_archived: bool = False,
) -> OntologyMappingSpec:
    return OntologyMappingSpec(
        enabled=True,
        ontologies=("mesh", "chebi", "hpo", "custom"),
        terms=(
            OntologyTermSpec(
                canonical_id="CUSTOM:ALPHA",
                ontology="custom",
                preferred_label="Shared Term",
                aliases=(OntologyAliasSpec(alias="shared alias", confidence=0.9),),
            ),
            OntologyTermSpec(
                canonical_id="CUSTOM:BETA",
                ontology="custom",
                preferred_label="Other Term",
                aliases=(OntologyAliasSpec(alias="shared alias", confidence=0.9),),
            ),
            OntologyTermSpec(
                canonical_id="CUSTOM:OLD",
                ontology="custom",
                preferred_label="Old Term",
                status="deprecated",
                replaced_by_canonical_id="CUSTOM:NEW",
            ),
            OntologyTermSpec(
                canonical_id="CUSTOM:NEW",
                ontology="custom",
                preferred_label="New Term",
            ),
            OntologyTermSpec(
                canonical_id="CUSTOM:ARCHIVED",
                ontology="custom",
                preferred_label="Archived Term",
                status="archived",
            ),
            OntologyTermSpec(
                canonical_id="CUSTOM:REMOVED",
                ontology="custom",
                preferred_label="Removed Term",
                status="removed",
            ),
        ),
        manual_overrides=overrides,
        ambiguity_margin=0.05,
        ambiguity_policy=policy,  # type: ignore[arg-type]
        follow_replacement=follow_replacement,
        allow_archived_mapping=allow_archived,
    )


def test_builtin_biomedical_and_engineering_alias_resolution() -> None:
    catalog = build_ontology_catalog(BIOMEDICAL_PROFILE)
    exact = resolve_ontology_surface("Fish Oil", catalog=catalog)
    assert exact.status == "mapped_exact"
    assert exact.canonical_id == "MESH:D005395"
    assert exact.ontology == "mesh"
    assert exact.confidence == 1.0
    assert exact.ambiguity is False
    assert exact.provenance["mapping_profile_hash"] == catalog.mapping_profile_hash

    synonym = resolve_ontology_surface("omega-3 fatty acids", catalog=catalog)
    assert synonym.status == "mapped_synonym"
    assert synonym.canonical_id == "MESH:D005395"
    assert synonym.confidence == pytest.approx(0.9)
    assert synonym.candidates[0].matched_alias == "omega-3 fatty acids"

    dha = resolve_ontology_surface("  dha  ", catalog=catalog)
    assert dha.canonical_id == "CHEBI:28125"
    assert dha.status == "mapped_synonym"
    assert dha.confidence == pytest.approx(0.95)
    assert normalize_ontology_alias("  DHA  ") == "dha"

    already_id = resolve_ontology_surface("MESH:D005395", catalog=catalog)
    assert already_id.status == "mapped_exact"
    assert already_id.canonical_id == "MESH:D005395"
    assert already_id.provenance["matched_rule"] == "canonical_id"

    unmapped = resolve_ontology_surface("unknown molecule", catalog=catalog)
    assert unmapped.status == "unmapped"
    assert unmapped.canonical_id is None
    assert unmapped.confidence == 0.0
    assert unmapped.candidates == []

    unknown_curie = resolve_ontology_surface("MESH:D999999", catalog=catalog)
    assert unknown_curie.status == "unmapped"
    assert "unknown_canonical_id" in unknown_curie.provenance["warnings"]

    engineering_catalog = build_ontology_catalog(ENGINEERING_PROFILE)
    engineering = resolve_ontology_surface("coolant circulation", catalog=engineering_catalog)
    assert engineering.canonical_id == "CUSTOM:COOLANT_FLOW"
    assert engineering.status == "mapped_synonym"


def test_ambiguity_margin_policy_and_manual_overrides() -> None:
    profile = _profile_with_spec(_ambiguous_spec())
    catalog = build_ontology_catalog(profile)
    ambiguous = resolve_ontology_surface("shared alias", catalog=catalog)
    assert ambiguous.status == "ambiguous"
    assert ambiguous.canonical_id is None
    assert ambiguous.ambiguity is True
    assert [item.canonical_id for item in ambiguous.candidates] == [
        "CUSTOM:ALPHA",
        "CUSTOM:BETA",
    ]
    assert ambiguous.candidates[0].confidence == ambiguous.candidates[1].confidence
    assert "ambiguous_candidates" in ambiguous.provenance["warnings"]

    highest_policy = _profile_with_spec(_ambiguous_spec(policy="highest_confidence"))
    mapped = resolve_ontology_surface(
        "shared alias", catalog=build_ontology_catalog(highest_policy)
    )
    assert mapped.status == "mapped_synonym"
    assert mapped.canonical_id == "CUSTOM:ALPHA"
    assert "highest_confidence_policy" in mapped.provenance["warnings"]

    override_profile = _profile_with_spec(
        _ambiguous_spec(
            overrides=(
                OntologyOverrideSpec(
                    surface="shared alias",
                    canonical_id="CUSTOM:BETA",
                    reason="curator chose beta",
                ),
            )
        )
    )
    overridden = resolve_ontology_surface(
        "SHARED ALIAS", catalog=build_ontology_catalog(override_profile)
    )
    assert overridden.status == "manual_override"
    assert overridden.canonical_id == "CUSTOM:BETA"
    assert overridden.confidence == 1.0
    assert overridden.provenance["override"]["reason"] == "curator chose beta"
    assert overridden.provenance["conflicting_auto_candidates"] == ["CUSTOM:ALPHA"]


def test_deprecated_archived_and_removed_terms_are_deterministic() -> None:
    profile = _profile_with_spec(_ambiguous_spec())
    catalog = build_ontology_catalog(profile)
    deprecated = resolve_ontology_surface("Old Term", catalog=catalog)
    assert deprecated.status == "deprecated"
    assert deprecated.canonical_id is None
    assert deprecated.provenance["original_canonical_id"] == "CUSTOM:OLD"
    assert deprecated.provenance["replaced_by_canonical_id"] == "CUSTOM:NEW"

    follow_profile = _profile_with_spec(_ambiguous_spec(follow_replacement=True))
    replaced = resolve_ontology_surface("Old Term", catalog=build_ontology_catalog(follow_profile))
    assert replaced.status == "deprecated"
    assert replaced.canonical_id == "CUSTOM:NEW"
    assert replaced.preferred_label == "New Term"
    assert replaced.provenance["original_canonical_id"] == "CUSTOM:OLD"
    assert replaced.provenance["replaced_by_canonical_id"] == "CUSTOM:NEW"

    archived = resolve_ontology_surface("Archived Term", catalog=catalog)
    assert archived.status == "archived"
    assert archived.canonical_id is None
    allow_archived_profile = _profile_with_spec(_ambiguous_spec(allow_archived=True))
    archived_allowed = resolve_ontology_surface(
        "Archived Term", catalog=build_ontology_catalog(allow_archived_profile)
    )
    assert archived_allowed.status == "archived"
    assert archived_allowed.canonical_id == "CUSTOM:ARCHIVED"
    assert "archived_term_mapped_explicitly" in archived_allowed.provenance["warnings"]

    removed = resolve_ontology_surface("Removed Term", catalog=catalog)
    assert removed.status == "removed"
    assert removed.canonical_id is None

    disabled_profile = _profile_with_spec(OntologyMappingSpec(enabled=False))
    disabled = resolve_ontology_surface(
        "fish oil", catalog=build_ontology_catalog(disabled_profile)
    )
    assert disabled.status == "unmapped"
    assert disabled.canonical_id is None
    assert "ontology_mapping_disabled" in disabled.provenance["warnings"]


def test_mapping_validation_rejects_bad_prefixes_replacements_cycles_and_overrides() -> None:
    profile = _profile_with_spec(
        OntologyMappingSpec(
            enabled=True,
            ontologies=("mesh",),
            terms=(
                OntologyTermSpec(
                    canonical_id="CHEBI:1",
                    ontology="mesh",
                    preferred_label="Wrong Prefix",
                    replaced_by_canonical_id="MESH:MISSING",
                ),
                OntologyTermSpec(
                    canonical_id="MESH:A",
                    ontology="mesh",
                    preferred_label="Cycle A",
                    replaced_by_canonical_id="MESH:B",
                ),
                OntologyTermSpec(
                    canonical_id="MESH:B",
                    ontology="mesh",
                    preferred_label="Cycle B",
                    replaced_by_canonical_id="MESH:A",
                ),
            ),
            manual_overrides=(
                OntologyOverrideSpec(surface="x", canonical_id="MESH:UNKNOWN"),
                OntologyOverrideSpec(surface="y", canonical_id="MESH:A"),
                OntologyOverrideSpec(surface="Y", canonical_id="MESH:B"),
            ),
        )
    )
    errors = validate_ontology_spec(profile)
    assert any("invalid_canonical_prefix" in error for error in errors)
    assert any("missing_replacement" in error for error in errors)
    assert any("replacement_cycle" in error for error in errors)
    assert any("override_missing_term" in error for error in errors)
    assert any("conflicting_override" in error for error in errors)
    with pytest.raises(OntologyMappingError) as invalid:
        build_ontology_catalog(profile)
    assert invalid.value.code == "ontology_mapping_invalid"

    # Profile override adds a valid term and changes mapping hash.
    base = build_ontology_catalog(BIOMEDICAL_PROFILE)
    extra = OntologyMappingSpec.model_validate(
        {
            **BIOMEDICAL_PROFILE.ontology_mapping.model_dump(mode="json"),
            "terms": [
                *BIOMEDICAL_PROFILE.ontology_mapping.model_dump(mode="json")["terms"],
                {
                    "canonical_id": "MESH:D000001",
                    "ontology": "mesh",
                    "preferred_label": "Test Term",
                },
            ],
        }
    )
    overridden = build_ontology_catalog(_profile_with_spec(extra))
    assert overridden.mapping_profile_hash != base.mapping_profile_hash
    resolved = resolve_ontology_surface("Test Term", catalog=overridden)
    assert resolved.canonical_id == "MESH:D000001"


def test_mapping_fixture_file_roundtrip_bytes() -> None:
    fixture = (
        Path(__file__).resolve().parents[1] / "fixtures" / "ontology" / "biomedical_mapping.json"
    )
    assert fixture.is_file()
    assert "MESH:D005395" in fixture.read_text(encoding="utf-8")
