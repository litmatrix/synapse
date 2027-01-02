"""Deterministic profile-driven ontology normalization, alias resolution, and ambiguity handling."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from synapse.core.audit import sha256_json
from synapse.domains.base import (
    DomainProfile,
    OntologyOverrideSpec,
    OntologyTermSpec,
)

ONTOLOGY_SCHEMA_VERSION = "ontology-mapping-v1"
ResolutionStatus = Literal[
    "mapped_exact",
    "mapped_synonym",
    "mapped_normalized",
    "manual_override",
    "ambiguous",
    "unmapped",
    "deprecated",
    "archived",
    "removed",
    "conflict",
]
TermStatus = Literal["active", "deprecated", "archived", "removed"]

_PUNCTUATION_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WHITESPACE_RE = re.compile(r"[\s_]+")
_CURIE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*:\S+$")


class OntologyMappingError(Exception):
    """Structured ontology mapping error with a stable code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "ontology_mapping_failed",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OntologyCandidate(_StrictModel):
    canonical_id: str
    ontology: str
    preferred_label: str
    matched_alias: str
    normalized_alias: str
    source: str
    confidence: float = Field(ge=0.0, le=1.0)
    status: Literal["active", "deprecated", "archived", "removed"]
    matched_rule: str
    replaced_by_canonical_id: str | None = None


class OntologyResolution(_StrictModel):
    surface_form: str
    normalized_surface: str
    canonical_id: str | None = None
    ontology: str | None = None
    preferred_label: str | None = None
    status: ResolutionStatus
    confidence: float = Field(ge=0.0, le=1.0)
    ambiguity: bool = False
    candidates: list[OntologyCandidate] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    mapping_key: str


class OntologyCatalog:
    """Immutable deterministic index for one profile ontology mapping spec."""

    def __init__(self, profile: DomainProfile) -> None:
        self.profile = profile
        self.profile_name = profile.name
        self.profile_version = profile.version
        self.spec = profile.ontology_mapping
        self.mapping_profile_hash = sha256_json(
            {
                "schema_version": ONTOLOGY_SCHEMA_VERSION,
                "profile_name": profile.name,
                "profile_version": profile.version,
                "spec": self.spec.model_dump(mode="json"),
            }
        )
        self.terms: dict[str, OntologyTermSpec] = {
            term.canonical_id: term for term in self.spec.terms
        }
        self.label_index: dict[str, list[OntologyCandidate]] = defaultdict(list)
        self.override_index: dict[str, OntologyOverrideSpec] = {}
        for term in self.spec.terms:
            normalized_label = normalize_ontology_alias(term.preferred_label)
            if normalized_label:
                self.label_index[normalized_label].append(
                    OntologyCandidate(
                        canonical_id=term.canonical_id,
                        ontology=term.ontology,
                        preferred_label=term.preferred_label,
                        matched_alias=term.preferred_label,
                        normalized_alias=normalized_label,
                        source="preferred_label",
                        confidence=1.0,
                        status=term.status,
                        matched_rule="preferred_label",
                        replaced_by_canonical_id=term.replaced_by_canonical_id,
                    )
                )
            for alias in term.aliases:
                normalized_alias = normalize_ontology_alias(alias.alias)
                if not normalized_alias:
                    continue
                candidate_status: Literal["active", "deprecated", "archived", "removed"]
                if term.status != "active":
                    candidate_status = term.status
                elif alias.status != "active":
                    candidate_status = alias.status
                else:
                    candidate_status = "active"
                self.label_index[normalized_alias].append(
                    OntologyCandidate(
                        canonical_id=term.canonical_id,
                        ontology=term.ontology,
                        preferred_label=term.preferred_label,
                        matched_alias=alias.alias,
                        normalized_alias=normalized_alias,
                        source=alias.source,
                        confidence=alias.confidence,
                        status=candidate_status,
                        matched_rule="alias",
                        replaced_by_canonical_id=term.replaced_by_canonical_id,
                    )
                )
        for override in self.spec.manual_overrides:
            normalized = normalize_ontology_alias(override.surface)
            if normalized:
                self.override_index[normalized] = override

    def candidate_list(self, normalized_surface: str) -> list[OntologyCandidate]:
        raw = self.label_index.get(normalized_surface, [])
        best_by_id: dict[str, OntologyCandidate] = {}
        for candidate in raw:
            existing = best_by_id.get(candidate.canonical_id)
            if existing is None or (
                -candidate.confidence,
                candidate.matched_alias.casefold(),
                candidate.source,
            ) < (
                -existing.confidence,
                existing.matched_alias.casefold(),
                existing.source,
            ):
                best_by_id[candidate.canonical_id] = candidate
        return sorted(
            best_by_id.values(),
            key=lambda item: (
                -item.confidence,
                item.canonical_id,
                item.ontology,
                item.matched_alias,
            ),
        )


def normalize_ontology_alias(text: str) -> str:
    """Normalize ontology labels/aliases deterministically for lookup."""
    normalized = unicodedata.normalize("NFKC", str(text)).casefold()
    normalized = _PUNCTUATION_RE.sub(" ", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def _allowed_prefixes(ontology: str, allowed_ontologies: Sequence[str]) -> set[str]:
    name = ontology.strip().casefold()
    prefixes = {name}
    if name == "mesh":
        prefixes.add("mesh")
    elif name == "chebi":
        prefixes.add("chebi")
    elif name == "hpo":
        prefixes.update({"hp", "hpo"})
    elif name == "umls":
        prefixes.add("umls")
    return prefixes


def validate_ontology_spec(profile: DomainProfile) -> list[str]:
    """Validate profile ontology catalog structure, prefixes, replacements, and overrides."""
    spec = profile.ontology_mapping
    if not spec.enabled:
        return []
    errors: list[str] = []
    allowed_ontologies = {item.strip().casefold() for item in spec.ontologies if item.strip()}
    term_ids = {term.canonical_id for term in spec.terms}
    seen_term_ids: set[str] = set()
    for term in spec.terms:
        if term.canonical_id in seen_term_ids:
            errors.append(f"duplicate_canonical_id:{term.canonical_id}")
        seen_term_ids.add(term.canonical_id)
        ontology = term.ontology.strip().casefold()
        if allowed_ontologies and ontology not in allowed_ontologies:
            errors.append(f"unsupported_ontology:{term.canonical_id}:{term.ontology}")
        stripped_id = term.canonical_id.strip()
        if not stripped_id or not _CURIE_RE.match(stripped_id):
            errors.append(f"invalid_canonical_id:{term.canonical_id}")
        else:
            prefix = stripped_id.split(":", 1)[0].casefold()
            if ontology != "custom":
                prefixes = _allowed_prefixes(ontology, spec.ontologies)
                if prefix not in prefixes:
                    errors.append(f"invalid_canonical_prefix:{term.canonical_id}:{ontology}")
        if term.replaced_by_canonical_id is not None:
            if term.replaced_by_canonical_id == term.canonical_id:
                errors.append(f"replacement_cycle:{term.canonical_id}")
            elif term.replaced_by_canonical_id not in term_ids:
                errors.append(
                    f"missing_replacement:{term.canonical_id}->{term.replaced_by_canonical_id}"
                )
        seen_aliases: set[tuple[str, str]] = set()
        for alias in term.aliases:
            normalized = normalize_ontology_alias(alias.alias)
            if not normalized:
                errors.append(f"empty_alias:{term.canonical_id}")
                continue
            key = (normalized, alias.source.casefold())
            if key in seen_aliases:
                errors.append(f"duplicate_alias:{term.canonical_id}:{normalized}")
            seen_aliases.add(key)
        seen_label = normalize_ontology_alias(term.preferred_label)
        if not seen_label:
            errors.append(f"empty_preferred_label:{term.canonical_id}")
    # replacement cycle detection across chains
    for term in spec.terms:
        visited: list[str] = [term.canonical_id]
        current = term.replaced_by_canonical_id
        while current is not None and current in term_ids:
            if current in visited:
                errors.append(f"replacement_cycle:{term.canonical_id}")
                break
            visited.append(current)
            replacement = next(item for item in spec.terms if item.canonical_id == current)
            current = replacement.replaced_by_canonical_id
    seen_overrides: dict[str, str] = {}
    for override in spec.manual_overrides:
        normalized = normalize_ontology_alias(override.surface)
        if not normalized:
            errors.append("empty_override_surface")
            continue
        if override.canonical_id not in term_ids:
            errors.append(f"override_missing_term:{override.surface}->{override.canonical_id}")
        existing = seen_overrides.get(normalized)
        if existing is not None and existing != override.canonical_id:
            errors.append(f"conflicting_override:{override.surface}")
        seen_overrides[normalized] = override.canonical_id
    return sorted(set(errors))


def build_ontology_catalog(profile: DomainProfile) -> OntologyCatalog:
    errors = validate_ontology_spec(profile)
    if errors:
        raise OntologyMappingError(
            "invalid ontology mapping specification: " + ", ".join(errors),
            code="ontology_mapping_invalid",
            details={"errors": errors},
        )
    return OntologyCatalog(profile)


def _candidate_dict(candidate: OntologyCandidate) -> dict[str, Any]:
    return candidate.model_dump(mode="json")


def _resolution(
    *,
    surface_form: str,
    normalized_surface: str,
    catalog: OntologyCatalog,
    status: ResolutionStatus,
    canonical_id: str | None,
    ontology: str | None,
    preferred_label: str | None,
    confidence: float,
    ambiguity: bool,
    candidates: list[OntologyCandidate],
    provenance: dict[str, Any],
) -> OntologyResolution:
    mapping_key = sha256_json(
        {
            "surface_form": surface_form,
            "normalized_surface": normalized_surface,
            "canonical_id": canonical_id,
            "ontology": ontology,
            "status": status,
            "confidence": round(float(confidence), 6),
            "candidates": [
                {
                    "canonical_id": item.canonical_id,
                    "confidence": round(item.confidence, 6),
                    "status": item.status,
                    "matched_rule": item.matched_rule,
                }
                for item in candidates
            ],
            "mapping_profile_hash": catalog.mapping_profile_hash,
        }
    )
    base_provenance = {
        "schema_version": ONTOLOGY_SCHEMA_VERSION,
        "profile_name": catalog.profile_name,
        "profile_version": catalog.profile_version,
        "mapping_profile_hash": catalog.mapping_profile_hash,
        "enabled": catalog.spec.enabled,
        "ambiguity_policy": catalog.spec.ambiguity_policy,
        "ambiguity_margin": catalog.spec.ambiguity_margin,
        "min_confidence": catalog.spec.min_confidence,
        "follow_replacement": catalog.spec.follow_replacement,
    }
    base_provenance.update(provenance)
    return OntologyResolution(
        surface_form=surface_form,
        normalized_surface=normalized_surface,
        canonical_id=canonical_id,
        ontology=ontology,
        preferred_label=preferred_label,
        status=status,
        confidence=round(min(1.0, max(0.0, float(confidence))), 6),
        ambiguity=ambiguity,
        candidates=candidates,
        provenance=base_provenance,
        mapping_key=mapping_key,
    )


def resolve_ontology_surface(
    surface_form: str,
    *,
    catalog: OntologyCatalog,
) -> OntologyResolution:
    """Resolve a surface term to a canonical ontology ID with deterministic ambiguity handling."""
    raw_surface = str(surface_form)
    normalized = normalize_ontology_alias(raw_surface)
    if not catalog.spec.enabled:
        return _resolution(
            surface_form=raw_surface,
            normalized_surface=normalized,
            catalog=catalog,
            status="unmapped",
            canonical_id=None,
            ontology=None,
            preferred_label=None,
            confidence=0.0,
            ambiguity=False,
            candidates=[],
            provenance={"warnings": ["ontology_mapping_disabled"]},
        )
    if not normalized:
        return _resolution(
            surface_form=raw_surface,
            normalized_surface=normalized,
            catalog=catalog,
            status="unmapped",
            canonical_id=None,
            ontology=None,
            preferred_label=None,
            confidence=0.0,
            ambiguity=False,
            candidates=[],
            provenance={"warnings": ["empty_surface_form"]},
        )
    # Exact canonical-ID input.
    stripped_id = raw_surface.strip()
    if stripped_id in catalog.terms:
        term = catalog.terms[stripped_id]
        candidate = OntologyCandidate(
            canonical_id=term.canonical_id,
            ontology=term.ontology,
            preferred_label=term.preferred_label,
            matched_alias=term.canonical_id,
            normalized_alias=normalized,
            source="canonical_id",
            confidence=1.0,
            status=term.status,
            matched_rule="canonical_id",
            replaced_by_canonical_id=term.replaced_by_canonical_id,
        )
        return _resolve_non_active_or_active(
            raw_surface=raw_surface,
            normalized=normalized,
            catalog=catalog,
            candidates=[candidate],
            provenance={"matched_rule": "canonical_id"},
        )
    candidates = catalog.candidate_list(normalized)
    override = catalog.override_index.get(normalized)
    if override is not None:
        override_term = catalog.terms.get(override.canonical_id)
        if override_term is not None:
            override_candidate = OntologyCandidate(
                canonical_id=override_term.canonical_id,
                ontology=override_term.ontology,
                preferred_label=override_term.preferred_label,
                matched_alias=override.surface,
                normalized_alias=normalized,
                source=override.source,
                confidence=override.confidence,
                status=override_term.status,
                matched_rule="manual_override",
                replaced_by_canonical_id=override_term.replaced_by_canonical_id,
            )
            merged = [
                override_candidate,
                *(item for item in candidates if item.canonical_id != override_term.canonical_id),
            ]
            merged.sort(key=lambda item: (-item.confidence, item.canonical_id, item.ontology))
            status: ResolutionStatus = "manual_override"
            if override_term.status != "active":
                status = override_term.status
            return _resolution(
                surface_form=raw_surface,
                normalized_surface=normalized,
                catalog=catalog,
                status=status,
                canonical_id=override_term.canonical_id
                if override_term.status == "active"
                else None,
                ontology=override_term.ontology if override_term.status == "active" else None,
                preferred_label=override_term.preferred_label
                if override_term.status == "active"
                else None,
                confidence=override.confidence,
                ambiguity=False,
                candidates=merged,
                provenance={
                    "matched_rule": "manual_override",
                    "override": {
                        "surface": override.surface,
                        "canonical_id": override.canonical_id,
                        "source": override.source,
                        "reason": override.reason,
                        "confidence": override.confidence,
                    },
                    "conflicting_auto_candidates": [
                        item.canonical_id
                        for item in candidates
                        if item.canonical_id != override_term.canonical_id
                        and item.status == "active"
                    ],
                },
            )
    return _resolve_non_active_or_active(
        raw_surface=raw_surface,
        normalized=normalized,
        catalog=catalog,
        candidates=candidates,
        provenance={},
    )


def _resolve_non_active_or_active(
    *,
    raw_surface: str,
    normalized: str,
    catalog: OntologyCatalog,
    candidates: list[OntologyCandidate],
    provenance: dict[str, Any],
) -> OntologyResolution:
    if not candidates:
        warnings: list[str] = []
        if _CURIE_RE.match(raw_surface.strip()):
            warnings.append("unknown_canonical_id")
        return _resolution(
            surface_form=raw_surface,
            normalized_surface=normalized,
            catalog=catalog,
            status="unmapped",
            canonical_id=None,
            ontology=None,
            preferred_label=None,
            confidence=0.0,
            ambiguity=False,
            candidates=[],
            provenance={**provenance, "warnings": warnings},
        )
    active = [item for item in candidates if item.status == "active"]
    if active:
        top = active[0]
        runner_up = active[1] if len(active) > 1 else None
        margin = top.confidence - runner_up.confidence if runner_up is not None else top.confidence
        if top.confidence < catalog.spec.min_confidence:
            status: ResolutionStatus = "ambiguous" if len(active) > 1 else "unmapped"
            return _resolution(
                surface_form=raw_surface,
                normalized_surface=normalized,
                catalog=catalog,
                status=status,
                canonical_id=None,
                ontology=None,
                preferred_label=None,
                confidence=top.confidence,
                ambiguity=len(active) > 1,
                candidates=candidates,
                provenance={
                    **provenance,
                    "warnings": ["below_min_confidence"],
                    "candidate_margin": round(margin, 6),
                },
            )
        if (
            runner_up is not None
            and margin < catalog.spec.ambiguity_margin
            and catalog.spec.ambiguity_policy != "highest_confidence"
        ):
            return _resolution(
                surface_form=raw_surface,
                normalized_surface=normalized,
                catalog=catalog,
                status="ambiguous",
                canonical_id=None,
                ontology=None,
                preferred_label=None,
                confidence=top.confidence,
                ambiguity=True,
                candidates=candidates,
                provenance={
                    **provenance,
                    "warnings": ["ambiguous_candidates"],
                    "candidate_margin": round(margin, 6),
                },
            )
        mapped_status: ResolutionStatus
        if top.matched_rule in {"preferred_label", "canonical_id"} or top.source in {
            "preferred_label",
            "canonical_id",
        }:
            mapped_status = "mapped_exact"
        elif top.matched_rule == "manual_override":
            mapped_status = "manual_override"
        else:
            mapped_status = "mapped_synonym"
        return _resolution(
            surface_form=raw_surface,
            normalized_surface=normalized,
            catalog=catalog,
            status=mapped_status,
            canonical_id=top.canonical_id,
            ontology=top.ontology,
            preferred_label=top.preferred_label,
            confidence=top.confidence,
            ambiguity=False,
            candidates=candidates,
            provenance={
                **provenance,
                "matched_rule": top.matched_rule,
                "matched_alias": top.matched_alias,
                "matched_source": top.source,
                "candidate_margin": round(margin, 6),
                **(
                    {"warnings": ["highest_confidence_policy"]}
                    if runner_up is not None and margin < catalog.spec.ambiguity_margin
                    else {}
                ),
            },
        )
    # Only deprecated/archived/removed candidates matched.
    priority = {"deprecated": 0, "archived": 1, "removed": 2}
    ordered_non_active = sorted(
        candidates,
        key=lambda item: (
            priority.get(item.status, 3),
            -item.confidence,
            item.canonical_id,
        ),
    )
    top = ordered_non_active[0]
    if top.status == "deprecated":
        if catalog.spec.follow_replacement and top.replaced_by_canonical_id:
            replacement = catalog.terms.get(top.replaced_by_canonical_id)
            if replacement is not None and replacement.status == "active":
                replacement_candidate = OntologyCandidate(
                    canonical_id=replacement.canonical_id,
                    ontology=replacement.ontology,
                    preferred_label=replacement.preferred_label,
                    matched_alias=replacement.preferred_label,
                    normalized_alias=normalize_ontology_alias(replacement.preferred_label),
                    source="replacement",
                    confidence=top.confidence,
                    status="active",
                    matched_rule="replacement",
                    replaced_by_canonical_id=None,
                )
                return _resolution(
                    surface_form=raw_surface,
                    normalized_surface=normalized,
                    catalog=catalog,
                    status="deprecated",
                    canonical_id=replacement.canonical_id,
                    ontology=replacement.ontology,
                    preferred_label=replacement.preferred_label,
                    confidence=top.confidence,
                    ambiguity=False,
                    candidates=[*candidates, replacement_candidate],
                    provenance={
                        **provenance,
                        "matched_rule": "replacement",
                        "original_canonical_id": top.canonical_id,
                        "replaced_by_canonical_id": replacement.canonical_id,
                        "follow_replacement": True,
                    },
                )
        return _resolution(
            surface_form=raw_surface,
            normalized_surface=normalized,
            catalog=catalog,
            status="deprecated",
            canonical_id=None,
            ontology=None,
            preferred_label=None,
            confidence=top.confidence,
            ambiguity=False,
            candidates=candidates,
            provenance={
                **provenance,
                "matched_rule": "deprecated_term",
                "original_canonical_id": top.canonical_id,
                "replaced_by_canonical_id": top.replaced_by_canonical_id,
                "follow_replacement": catalog.spec.follow_replacement,
                "warnings": ["deprecated_term_not_mapped"],
            },
        )
    if top.status == "archived":
        allowed = catalog.spec.allow_archived_mapping
        return _resolution(
            surface_form=raw_surface,
            normalized_surface=normalized,
            catalog=catalog,
            status="archived",
            canonical_id=top.canonical_id if allowed else None,
            ontology=top.ontology if allowed else None,
            preferred_label=top.preferred_label if allowed else None,
            confidence=top.confidence if allowed else 0.0,
            ambiguity=False,
            candidates=candidates,
            provenance={
                **provenance,
                "matched_rule": "archived_term",
                "original_canonical_id": top.canonical_id,
                "replaced_by_canonical_id": top.replaced_by_canonical_id,
                "allow_archived_mapping": allowed,
                "warnings": [
                    "archived_term_mapped_explicitly" if allowed else "archived_term_not_mapped"
                ],
            },
        )
    return _resolution(
        surface_form=raw_surface,
        normalized_surface=normalized,
        catalog=catalog,
        status="removed",
        canonical_id=None,
        ontology=None,
        preferred_label=None,
        confidence=0.0,
        ambiguity=False,
        candidates=candidates,
        provenance={
            **provenance,
            "matched_rule": "removed_term",
            "original_canonical_id": top.canonical_id,
            "replaced_by_canonical_id": top.replaced_by_canonical_id,
            "warnings": ["removed_term_not_mapped"],
        },
    )


def resolve_ontology_many(
    surfaces: Sequence[str],
    *,
    profile: DomainProfile,
    catalog: OntologyCatalog | None = None,
) -> list[OntologyResolution]:
    resolved_catalog = catalog or build_ontology_catalog(profile)
    return [resolve_ontology_surface(surface, catalog=resolved_catalog) for surface in surfaces]


def ontology_mapping_payload(resolution: OntologyResolution) -> dict[str, Any]:
    """Return a deterministic JSON-compatible payload for persistence/provenance."""
    return {
        "surface_form": resolution.surface_form,
        "normalized_surface": resolution.normalized_surface,
        "canonical_id": resolution.canonical_id,
        "ontology": resolution.ontology,
        "status": resolution.status,
        "confidence": resolution.confidence,
        "candidates": [_candidate_dict(item) for item in resolution.candidates],
        "provenance": resolution.provenance,
        "mapping_key": resolution.mapping_key,
    }


__all__ = [
    "ONTOLOGY_SCHEMA_VERSION",
    "OntologyCandidate",
    "OntologyCatalog",
    "OntologyMappingError",
    "OntologyResolution",
    "ResolutionStatus",
    "build_ontology_catalog",
    "normalize_ontology_alias",
    "ontology_mapping_payload",
    "resolve_ontology_many",
    "resolve_ontology_surface",
    "validate_ontology_spec",
]
