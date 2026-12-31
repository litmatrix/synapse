"""Deterministic evidence quality, conflict severity, and falsification calibration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from synapse.core.audit import canonical_json, sha256_json
from synapse.domains.base import (
    ConflictSeveritySpec,
    DomainProfile,
    EvidenceCalibrationSpec,
    FalsificationSpec,
    scoring_profile_hash,
)

CALIBRATION_SCHEMA_VERSION: Literal["evidence-calibration-v1"] = "evidence-calibration-v1"
ReliabilityLevel = Literal["high", "moderate", "low", "unknown"]
ConflictSeverity = Literal["none", "low", "moderate", "high", "critical"]
RetractionStatus = Literal["none", "erratum", "retracted", "unknown"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CalibrationComponent(_StrictModel):
    name: str
    value: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0, le=1.0)
    contribution: float
    inputs: dict[str, Any] = Field(default_factory=dict)
    explanation: str = ""


class EvidenceQualityAssessment(_StrictModel):
    schema_version: Literal["evidence-calibration-v1"] = CALIBRATION_SCHEMA_VERSION
    paper_id: int | None = None
    profile_name: str
    profile_version: str
    scoring_profile_hash: str
    inputs_hash: str
    score: float = Field(ge=0.0, le=100.0)
    reliability_level: ReliabilityLevel
    components: list[CalibrationComponent] = Field(default_factory=list)
    inputs: dict[str, Any] = Field(default_factory=dict)
    missing_inputs: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ConflictSideAssessment(_StrictModel):
    side: Literal["supporting", "opposing"]
    count: int = 0
    quality_score: float = Field(default=0.0, ge=0.0, le=1.0)
    weighted_score: float = Field(default=0.0, ge=0.0, le=1.0)
    references: list[dict[str, Any]] = Field(default_factory=list)
    strongest_reference: dict[str, Any] | None = None
    retracted_count: int = 0


class ConflictSeverityAssessment(_StrictModel):
    schema_version: Literal["evidence-calibration-v1"] = CALIBRATION_SCHEMA_VERSION
    target_kind: Literal["pattern", "pair", "hypothesis"]
    target_id: str
    subject_key: str | None = None
    scope_key: str | None = None
    profile_name: str
    profile_version: str
    scoring_profile_hash: str
    inputs_hash: str
    severity: ConflictSeverity
    severity_score: float = Field(ge=0.0, le=100.0)
    support_score: float = Field(ge=0.0, le=1.0)
    oppose_score: float = Field(ge=0.0, le=1.0)
    components: list[CalibrationComponent] = Field(default_factory=list)
    disagreement_summary: dict[str, Any] = Field(default_factory=dict)
    side_assessments: list[ConflictSideAssessment] = Field(default_factory=list)
    inputs: dict[str, Any] = Field(default_factory=dict)
    missing_inputs: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class FalsificationSignal(_StrictModel):
    code: str
    statement: str
    trigger: str
    estimated_impact: str
    references: list[dict[str, Any]] = Field(default_factory=list)
    uncertainty: str | None = None


class FalsificationSummary(_StrictModel):
    schema_version: Literal["evidence-calibration-v1"] = CALIBRATION_SCHEMA_VERSION
    subject_kind: Literal["hypothesis", "pattern", "conflict", "paper"]
    subject_id: str
    scope_key: str | None = None
    profile_name: str
    profile_version: str
    scoring_profile_hash: str
    inputs_hash: str
    conclusion: str
    signals: list[FalsificationSignal] = Field(default_factory=list)
    anchors: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def _profile_hash(profile: DomainProfile) -> str:
    return scoring_profile_hash(profile.scoring)


def _study_states(study_metadata: Any) -> dict[str, str]:
    if study_metadata is None:
        return {}
    if isinstance(study_metadata, Mapping):
        raw_fields = study_metadata.get("fields")
        if isinstance(raw_fields, Sequence) and not isinstance(raw_fields, (str, bytes)):
            study_metadata = raw_fields
        else:
            return {
                str(key): str(value)
                for key, value in study_metadata.items()
                if isinstance(value, str)
            }
    if hasattr(study_metadata, "fields"):
        study_metadata = study_metadata.fields
    if isinstance(study_metadata, (str, bytes)) or not isinstance(study_metadata, Sequence):
        return {}
    states: dict[str, str] = {}
    for item in study_metadata:
        if isinstance(item, Mapping):
            name = item.get("field_name")
            state = item.get("state")
        else:
            name = getattr(item, "field_name", None)
            state = getattr(item, "state", None)
        if isinstance(name, str) and isinstance(state, str):
            states[name] = state
    return states


def _study_value(study_metadata: Any, field_name: str | None = None) -> str | None:
    if study_metadata is None:
        return None
    if isinstance(study_metadata, Mapping):
        raw_fields = study_metadata.get("fields")
        if isinstance(raw_fields, Sequence) and not isinstance(raw_fields, (str, bytes)):
            study_metadata = raw_fields
        else:
            value = study_metadata.get(field_name or "")
            return str(value) if value is not None else None
    if hasattr(study_metadata, "fields"):
        study_metadata = study_metadata.fields
    if isinstance(study_metadata, (str, bytes)) or not isinstance(study_metadata, Sequence):
        return None
    for item in study_metadata:
        name = (
            item.get("field_name")
            if isinstance(item, Mapping)
            else getattr(item, "field_name", None)
        )
        if name != field_name:
            continue
        value = (
            item.get("value_text")
            if isinstance(item, Mapping)
            else getattr(item, "value_text", None)
        )
        return str(value) if value is not None else None
    return None


def normalize_retraction_status(
    metadata: Mapping[str, Any] | None,
) -> tuple[RetractionStatus, list[str]]:
    """Normalize stored source metadata into an explicit retraction/erratum status."""
    if metadata is None:
        return "unknown", ["retraction_status_missing"]
    if not isinstance(metadata, Mapping):
        return "unknown", ["retraction_status_invalid"]
    reason_codes: list[str] = []
    retracted_values = [
        metadata.get("retracted"),
        metadata.get("is_retracted"),
        metadata.get("retraction_status"),
        metadata.get("retracted_status"),
    ]

    def _truthy(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().casefold() in {
                "1",
                "true",
                "yes",
                "retracted",
                "withdrawn",
                "retraction",
            }
        return False

    if any(_truthy(value) for value in retracted_values):
        reason = metadata.get("retraction_reason") or metadata.get("retraction_notice")
        if reason:
            reason_codes.append(f"retracted:{reason}")
        return "retracted", reason_codes
    erratum_values = [
        metadata.get("erratum"),
        metadata.get("is_erratum"),
        metadata.get("erratum_status"),
        metadata.get("errata"),
    ]
    if any(_truthy(value) for value in erratum_values):
        reason = metadata.get("erratum_reason") or metadata.get("erratum_notice")
        if reason:
            reason_codes.append(f"erratum:{reason}")
        return "erratum", reason_codes
    known_keys = {
        "retracted",
        "is_retracted",
        "retraction_status",
        "erratum",
        "is_erratum",
        "erratum_status",
    }
    if any(key in metadata for key in known_keys):
        return "none", reason_codes
    return "unknown", ["retraction_status_missing"]


def _citation_count(citation_context: Any) -> int | None:
    if citation_context is None:
        return None
    if isinstance(citation_context, bool):
        return None
    if isinstance(citation_context, int):
        return max(0, citation_context)
    if isinstance(citation_context, Mapping):
        for key in ("citation_count", "count", "total", "citations"):
            value = citation_context.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return max(0, value)
            if isinstance(value, list):
                return len(value)
    return None


def _weighted_components(
    raw: Sequence[tuple[str, float, float, dict[str, Any], str]],
) -> tuple[list[CalibrationComponent], float]:
    total_weight = sum(item[2] for item in raw)
    components: list[CalibrationComponent] = []
    score = 0.0
    for name, value, weight, inputs, explanation in raw:
        normalized_weight = weight / total_weight if total_weight > 0 else 0.0
        normalized_value = _clamp01(value)
        contribution = normalized_weight * normalized_value * 100.0
        score += contribution
        components.append(
            CalibrationComponent(
                name=name,
                value=round(normalized_value, 6),
                weight=round(normalized_weight, 6),
                contribution=round(contribution, 6),
                inputs=inputs,
                explanation=explanation,
            )
        )
    return components, round(min(100.0, max(0.0, score)), 1)


def assess_evidence_quality(
    *,
    paper_id: int | None,
    source_type: str | None,
    publication_type: str | None,
    pub_year: int | None,
    study_metadata: Any = None,
    retraction_status: RetractionStatus = "unknown",
    citation_context: Any = None,
    profile: DomainProfile,
    warnings: Sequence[str] = (),
) -> EvidenceQualityAssessment:
    """Compute a deterministic, profile-driven evidence quality breakdown."""
    spec: EvidenceCalibrationSpec = profile.scoring.evidence_calibration
    scoring_hash = _profile_hash(profile)
    missing_inputs: list[str] = []
    assessment_warnings = list(warnings)

    states = _study_states(study_metadata)
    required_fields = list(profile.scoring.study_quality.required_fields)
    if not states or not study_metadata:
        missing_inputs.append("study_metadata")
        study_component = _clamp01(1.0 - spec.missing_study_metadata_penalty)
        study_inputs: dict[str, Any] = {
            "present": False,
            "required_fields": required_fields,
            "penalty": spec.missing_study_metadata_penalty,
        }
        study_explanation = "Study metadata is missing; explicit missing-study penalty applied."
    else:
        field_scores: dict[str, float] = {}
        for field in required_fields:
            state = states.get(field, "not_reported")
            if state == "reported":
                field_scores[field] = 1.0
            else:
                penalty = profile.scoring.study_quality.penalties.get(state, spec.unknown_penalty)
                field_scores[field] = _clamp01(1.0 - penalty)
        coverage = sum(field_scores.values()) / len(field_scores) if field_scores else 0.0
        study_type_value = _study_value(study_metadata, "study_type")
        study_type_weight = None
        if study_type_value:
            study_type_weight = spec.study_types_weight.get(
                study_type_value, _clamp01(1.0 - spec.unknown_penalty)
            )
        if study_type_weight is not None:
            study_component = 0.6 * coverage + 0.4 * study_type_weight
        else:
            study_component = coverage
        if "conflict" in states.values():
            conflict_penalty = profile.scoring.study_quality.penalties.get(
                "conflict", spec.unknown_penalty
            )
            study_component = _clamp01(study_component * (1.0 - conflict_penalty))
            study_inputs_conflict = True
        else:
            study_inputs_conflict = False
        study_inputs = {
            "present": True,
            "required_fields": required_fields,
            "field_states": {field: states.get(field, "not_reported") for field in required_fields},
            "field_scores": field_scores,
            "study_type": study_type_value,
            "study_type_weight": study_type_weight,
            "conflict_penalty_applied": study_inputs_conflict,
            "penalties": dict(profile.scoring.study_quality.penalties),
        }
        study_explanation = (
            "Required study-field state coverage combined with profile study-type quality weight."
        )
    if "conflict" in states.values():
        assessment_warnings.append("study_metadata_conflict")

    source_component = 0.0
    source_inputs: dict[str, Any] = {
        "source_type": source_type,
        "publication_type": publication_type,
    }
    source_known = False
    if source_type:
        source_weight = spec.source_type_weights.get(
            source_type.casefold(), _clamp01(1.0 - spec.missing_source_penalty)
        )
        source_component += 0.5 * source_weight
        source_inputs["source_weight"] = source_weight
        source_known = True
    else:
        missing_inputs.append("source_type")
        source_inputs["source_penalty"] = spec.missing_source_penalty
        source_component += 0.5 * _clamp01(1.0 - spec.missing_source_penalty)
    if publication_type:
        pub_weight = spec.publication_type_weights.get(
            publication_type.casefold(), _clamp01(1.0 - spec.unknown_penalty)
        )
        source_component += 0.5 * pub_weight
        source_inputs["publication_type_weight"] = pub_weight
        source_known = True
    else:
        missing_inputs.append("publication_type")
        source_inputs["publication_penalty"] = spec.unknown_penalty
        source_component += 0.5 * _clamp01(1.0 - spec.unknown_penalty)
    if not source_known:
        source_component = _clamp01(source_component)
    source_explanation = (
        "Mean of profile source-type and publication-type quality weights with explicit "
        "unknown/missing penalties."
    )

    if pub_year is None:
        missing_inputs.append("pub_year")
        recency_component = _clamp01(1.0 - spec.unknown_year_penalty)
        recency_inputs: dict[str, Any] = {"pub_year": None, "penalty": spec.unknown_year_penalty}
    elif spec.reference_year is None:
        missing_inputs.append("reference_year")
        recency_component = _clamp01(1.0 - spec.unknown_year_penalty)
        recency_inputs = {
            "pub_year": pub_year,
            "reference_year": None,
            "penalty": spec.unknown_year_penalty,
        }
    else:
        age = max(0, spec.reference_year - int(pub_year))
        recency_component = _clamp01(0.5 ** (age / spec.recency_half_life_years))
        recency_inputs = {
            "pub_year": pub_year,
            "reference_year": spec.reference_year,
            "age_years": age,
            "half_life_years": spec.recency_half_life_years,
        }
    recency_explanation = (
        "Exponential recency half-life score against profile reference year; missing year or "
        "reference year applies explicit unknown penalty."
    )

    if retraction_status == "retracted":
        retraction_component = _clamp01(1.0 - spec.retracted_penalty)
    elif retraction_status == "erratum":
        retraction_component = _clamp01(1.0 - spec.erratum_penalty)
    elif retraction_status == "none":
        retraction_component = 1.0
    else:
        missing_inputs.append("retraction_status")
        retraction_component = _clamp01(1.0 - spec.unknown_retraction_penalty)
    retraction_explanation = (
        "Source retraction/erratum status score; retracted sources receive the profile "
        "retraction penalty and unknown status lowers quality."
    )

    count = _citation_count(citation_context)
    if count is None:
        missing_inputs.append("citation_context")
        citation_component = _clamp01(1.0 - spec.missing_citation_context_penalty)
        citation_inputs: dict[str, Any] = {
            "citation_count": None,
            "penalty": spec.missing_citation_context_penalty,
        }
    else:
        citation_component = min(1.0, count / spec.citation_context_scale)
        citation_inputs = {
            "citation_count": count,
            "scale": spec.citation_context_scale,
        }
    citation_explanation = (
        "Citation-context support normalized by profile scale; unavailable context applies "
        "explicit missing-context penalty."
    )

    components, score = _weighted_components(
        [
            (
                "study_metadata",
                study_component,
                spec.study_metadata_weight,
                study_inputs,
                study_explanation,
            ),
            (
                "source_type",
                source_component,
                spec.source_type_weight,
                source_inputs,
                source_explanation,
            ),
            (
                "recency",
                recency_component,
                spec.recency_weight,
                recency_inputs,
                recency_explanation,
            ),
            (
                "retraction_status",
                retraction_component,
                spec.retraction_weight,
                {"status": retraction_status},
                retraction_explanation,
            ),
            (
                "citation_context",
                citation_component,
                spec.citation_context_weight,
                citation_inputs,
                citation_explanation,
            ),
        ]
    )
    normalized = score / 100.0
    if normalized >= spec.high_threshold:
        level: ReliabilityLevel = "high"
    elif normalized >= spec.moderate_threshold:
        level = "moderate"
    elif normalized >= spec.low_threshold:
        level = "low"
    else:
        level = "unknown"
    inputs_payload = {
        "paper_id": paper_id,
        "source_type": source_type,
        "publication_type": publication_type,
        "pub_year": pub_year,
        "study_metadata": study_inputs,
        "retraction_status": retraction_status,
        "citation_context": citation_inputs,
        "profile": spec.model_dump(mode="json"),
    }
    inputs_hash = sha256_json(
        {
            "paper_id": paper_id,
            "scoring_profile_hash": scoring_hash,
            "inputs": inputs_payload,
            "missing_inputs": sorted(set(missing_inputs)),
        }
    )
    return EvidenceQualityAssessment(
        paper_id=paper_id,
        profile_name=profile.name,
        profile_version=profile.version,
        scoring_profile_hash=scoring_hash,
        inputs_hash=inputs_hash,
        score=score,
        reliability_level=level,
        components=components,
        inputs=inputs_payload,
        missing_inputs=sorted(set(missing_inputs)),
        warnings=sorted(set(assessment_warnings)),
    )


def _side_item(item: Any) -> dict[str, Any]:
    if isinstance(item, Mapping):
        payload = dict(item)
        quality = payload.get("quality_score", payload.get("score", payload.get("quality", 0.0)))
        if isinstance(quality, (int, float)) and quality > 1.0:
            quality = float(quality) / 100.0
        if not isinstance(quality, (int, float)):
            quality = 0.0
        weight = payload.get("weight", 1.0)
        if not isinstance(weight, (int, float)) or weight <= 0:
            weight = 1.0
        return {
            "quality": _clamp01(float(quality)),
            "weight": float(weight),
            "reference": {
                key: payload[key]
                for key in (
                    "paper_id",
                    "pmid",
                    "document_id",
                    "quote_hash",
                    "claim_key",
                    "reference",
                )
                if payload.get(key) is not None
            },
            "retracted": bool(payload.get("retracted", False)),
            "metadata_conflict": bool(payload.get("metadata_conflict", False)),
        }
    if hasattr(item, "score"):
        quality = float(item.score) / 100.0
        return {
            "quality": _clamp01(quality),
            "weight": 1.0,
            "reference": {
                key: getattr(item, key)
                for key in ("paper_id",)
                if getattr(item, key, None) is not None
            },
            "retracted": False,
            "metadata_conflict": False,
        }
    return {
        "quality": 0.0,
        "weight": 1.0,
        "reference": {},
        "retracted": False,
        "metadata_conflict": False,
    }


def _assess_side(
    side: Literal["supporting", "opposing"], items: Sequence[Any]
) -> ConflictSideAssessment:
    normalized = [_side_item(item) for item in items]
    if not normalized:
        return ConflictSideAssessment(side=side)
    total_weight = sum(item["weight"] for item in normalized)
    weighted_score = (
        sum(item["quality"] * item["weight"] for item in normalized) / total_weight
        if total_weight > 0
        else 0.0
    )
    ordered = sorted(
        normalized,
        key=lambda item: (
            -item["quality"],
            canonical_json(item["reference"]),
        ),
    )
    references = sorted(
        (item["reference"] for item in normalized),
        key=canonical_json,
    )
    return ConflictSideAssessment(
        side=side,
        count=len(normalized),
        quality_score=round(weighted_score, 6),
        weighted_score=round(weighted_score, 6),
        references=references,
        strongest_reference=ordered[0]["reference"] if ordered else None,
        retracted_count=sum(1 for item in normalized if item["retracted"]),
    )


def assess_conflict_severity(
    *,
    target_kind: Literal["pattern", "pair", "hypothesis"],
    target_id: str,
    subject_key: str | None = None,
    scope_key: str | None = None,
    supporting: Sequence[Any] = (),
    opposing: Sequence[Any] = (),
    profile: DomainProfile,
    missing_inputs: Sequence[str] = (),
    metadata_conflict: bool = False,
    warnings: Sequence[str] = (),
) -> ConflictSeverityAssessment:
    """Compute profile-driven conflict severity and deterministic disagreement summary."""
    spec: ConflictSeveritySpec = profile.scoring.conflict_severity
    scoring_hash = _profile_hash(profile)
    support_side = _assess_side("supporting", supporting)
    oppose_side = _assess_side("opposing", opposing)
    missing = sorted(set(str(item) for item in missing_inputs if str(item)))
    support_score = support_side.quality_score
    oppose_score = oppose_side.quality_score
    if support_side.count == 0 or oppose_side.count == 0:
        quality_component = 0.0
        balance_component = 0.0
        breadth_component = 0.0
    else:
        quality_component = min(support_score, oppose_score)
        total_strength = support_score + oppose_score
        balance_component = (
            1.0 - abs(support_score - oppose_score) / total_strength if total_strength > 0 else 0.0
        )
        breadth_component = min(
            1.0,
            min(support_side.count, oppose_side.count) / max(1, spec.breadth_cap),
        )
    metadata_component = 1.0 if metadata_conflict else 0.0
    raw_weight = (
        spec.quality_weight * quality_component
        + spec.balance_weight * balance_component
        + spec.breadth_weight * breadth_component
        + spec.metadata_conflict_weight * metadata_component
    )
    total_weight = (
        spec.quality_weight
        + spec.balance_weight
        + spec.breadth_weight
        + spec.metadata_conflict_weight
    )
    normalized = raw_weight / total_weight if total_weight > 0 else 0.0
    retraction_fraction = 0.0
    total_items = support_side.count + oppose_side.count
    if total_items:
        retraction_fraction = (
            support_side.retracted_count + oppose_side.retracted_count
        ) / total_items
    retraction_penalty = spec.retraction_penalty * retraction_fraction
    unknown_penalty = spec.unknown_penalty if missing else 0.0
    normalized = _clamp01(normalized - retraction_penalty - unknown_penalty)
    if support_side.count == 0 or oppose_side.count == 0:
        normalized = 0.0
    score = round(normalized * 100.0, 1)
    if normalized < spec.low_threshold:
        severity: ConflictSeverity = "none"
    elif normalized < spec.moderate_threshold:
        severity = "low"
    elif normalized < spec.high_threshold:
        severity = "moderate"
    elif normalized < spec.critical_threshold:
        severity = "high"
    else:
        severity = "critical"
    if support_side.count == 0 or oppose_side.count == 0:
        severity = "none"
        score = 0.0

    def _component(
        name: str,
        value: float,
        weight: float,
        inputs: dict[str, Any],
        explanation: str,
    ) -> CalibrationComponent:
        normalized_weight = weight / total_weight if total_weight > 0 else 0.0
        contribution = normalized_weight * _clamp01(value) * 100.0
        return CalibrationComponent(
            name=name,
            value=round(_clamp01(value), 6),
            weight=round(normalized_weight, 6),
            contribution=round(contribution, 6),
            inputs=inputs,
            explanation=explanation,
        )

    components = [
        _component(
            "quality",
            quality_component,
            spec.quality_weight,
            {"support_score": support_score, "oppose_score": oppose_score},
            "Quality of the weaker conflict side; strong balanced sides raise severity.",
        ),
        _component(
            "balance",
            balance_component,
            spec.balance_weight,
            {"support_score": support_score, "oppose_score": oppose_score},
            "Balance between weighted supporting and opposing evidence quality.",
        ),
        _component(
            "breadth",
            breadth_component,
            spec.breadth_weight,
            {
                "support_count": support_side.count,
                "oppose_count": oppose_side.count,
                "breadth_cap": spec.breadth_cap,
            },
            "Minimum document breadth on both conflict sides normalized by profile cap.",
        ),
        _component(
            "metadata_conflict",
            metadata_component,
            spec.metadata_conflict_weight,
            {"metadata_conflict": metadata_conflict},
            "Whether source study metadata is internally conflicting.",
        ),
        _component(
            "retraction_penalty",
            1.0 - retraction_fraction,
            spec.retraction_penalty,
            {"retracted_fraction": retraction_fraction},
            "Penalty for retracted conflict evidence (applied after weighted sum).",
        ),
        _component(
            "unknown_penalty",
            0.0 if missing else 1.0,
            spec.unknown_penalty,
            {"missing_inputs": missing},
            "Penalty when required quality inputs are unknown/missing.",
        ),
    ]
    # The retraction/unknown components are informational penalties; compute final score
    # explicitly from the profile-driven base minus penalties above.
    disagreement_summary: dict[str, Any] = {
        "supporting_count": support_side.count,
        "opposing_count": oppose_side.count,
        "supporting_quality": support_score,
        "opposing_quality": oppose_score,
        "supporting_refs": support_side.references,
        "opposing_refs": oppose_side.references,
        "strongest_supporting": support_side.strongest_reference,
        "strongest_opposing": oppose_side.strongest_reference,
        "balance": round(balance_component, 6),
        "retracted_count": support_side.retracted_count + oppose_side.retracted_count,
        "unresolved_missing_inputs": missing,
    }
    inputs_payload = {
        "target_kind": target_kind,
        "target_id": target_id,
        "subject_key": subject_key,
        "scope_key": scope_key,
        "supporting": [
            {
                "quality_score": item["quality"],
                "weight": item["weight"],
                "reference": item["reference"],
                "retracted": item["retracted"],
                "metadata_conflict": item["metadata_conflict"],
            }
            for item in (_side_item(raw) for raw in supporting)
        ],
        "opposing": [
            {
                "quality_score": item["quality"],
                "weight": item["weight"],
                "reference": item["reference"],
                "retracted": item["retracted"],
                "metadata_conflict": item["metadata_conflict"],
            }
            for item in (_side_item(raw) for raw in opposing)
        ],
        "missing_inputs": missing,
        "metadata_conflict": metadata_conflict,
        "profile": spec.model_dump(mode="json"),
    }
    inputs_hash = sha256_json(
        {
            "scoring_profile_hash": scoring_hash,
            "inputs": inputs_payload,
        }
    )
    return ConflictSeverityAssessment(
        target_kind=target_kind,
        target_id=target_id,
        subject_key=subject_key,
        scope_key=scope_key,
        profile_name=profile.name,
        profile_version=profile.version,
        scoring_profile_hash=scoring_hash,
        inputs_hash=inputs_hash,
        severity=severity,
        severity_score=score,
        support_score=round(support_score, 6),
        oppose_score=round(oppose_score, 6),
        components=components,
        disagreement_summary=disagreement_summary,
        side_assessments=[support_side, oppose_side],
        inputs=inputs_payload,
        missing_inputs=missing,
        warnings=sorted(set(warnings)),
    )


def build_falsification_summary(
    *,
    subject_kind: Literal["hypothesis", "pattern", "conflict", "paper"],
    subject_id: str,
    conclusion: str,
    profile: DomainProfile,
    scope_key: str | None = None,
    confidence_score: float | None = None,
    quality_assessments: Sequence[EvidenceQualityAssessment] = (),
    conflict_assessment: ConflictSeverityAssessment | None = None,
    unknown_fields: Sequence[str] = (),
    falsification_criteria: Sequence[str] = (),
) -> FalsificationSummary:
    """Generate deterministic 'what would change this conclusion' signals from anchors."""
    spec: FalsificationSpec = profile.scoring.falsification
    scoring_hash = _profile_hash(profile)
    signals: list[FalsificationSignal] = []
    references: list[dict[str, Any]] = []

    for assessment in sorted(
        quality_assessments,
        key=lambda item: (item.paper_id if item.paper_id is not None else -1, item.inputs_hash),
    ):
        if assessment.paper_id is not None:
            references.append(
                {
                    "kind": "paper",
                    "paper_id": assessment.paper_id,
                    "quality_score": assessment.score,
                    "reliability_level": assessment.reliability_level,
                }
            )
        if "retracted" in {assessment.inputs.get("retraction_status")}:
            signals.append(
                FalsificationSignal(
                    code="retracted_source_impact",
                    statement=(
                        f"Paper {assessment.paper_id} is retracted; removing it would reduce "
                        "supporting evidence reliability."
                    ),
                    trigger="retracted_source_present",
                    estimated_impact=(
                        f"paper quality score {assessment.score:.1f} contributes to current "
                        "support."
                    ),
                    references=[
                        {
                            "kind": "paper",
                            "paper_id": assessment.paper_id,
                            "retraction_status": "retracted",
                        }
                    ],
                    uncertainty="Retraction effect increases if the source is load-bearing.",
                )
            )
        if assessment.missing_inputs:
            signals.append(
                FalsificationSignal(
                    code="resolve_missing_quality_inputs",
                    statement=(
                        f"Resolving missing evidence-quality inputs for paper "
                        f"{assessment.paper_id} ({', '.join(assessment.missing_inputs)}) "
                        "could change reliability."
                    ),
                    trigger="missing_or_unknown_inputs",
                    estimated_impact=(
                        f"current quality {assessment.score:.1f} with explicit penalties for "
                        "unknown/missing inputs."
                    ),
                    references=[
                        {
                            "kind": "paper",
                            "paper_id": assessment.paper_id,
                            "missing_inputs": list(assessment.missing_inputs),
                        }
                    ],
                    uncertainty="Direction depends on the resolved values.",
                )
            )
        if assessment.score < spec.high_quality_threshold * 100.0:
            signals.append(
                FalsificationSignal(
                    code="higher_quality_replication_needed",
                    statement=(
                        f"Higher-quality replication for paper {assessment.paper_id} would "
                        "raise evidence reliability."
                    ),
                    trigger=f"quality_below_{spec.high_quality_threshold:g}",
                    estimated_impact=(
                        f"quality {assessment.score:.1f} is below threshold "
                        f"{spec.high_quality_threshold * 100.0:.1f}."
                    ),
                    references=[
                        {
                            "kind": "paper",
                            "paper_id": assessment.paper_id,
                            "quality_score": assessment.score,
                            "reliability_level": assessment.reliability_level,
                        }
                    ],
                )
            )

    if conflict_assessment is not None:
        subject_label = conflict_assessment.subject_key or conflict_assessment.target_id
        if conflict_assessment.severity in {"high", "critical"}:
            signals.append(
                FalsificationSignal(
                    code="resolve_high_severity_conflict",
                    statement=(
                        f"Resolving the high-severity disagreement on {subject_label} could "
                        "change the conclusion."
                    ),
                    trigger=f"conflict_severity_{conflict_assessment.severity}",
                    estimated_impact=(
                        f"current severity score {conflict_assessment.severity_score:.1f}; "
                        "resolving or removing one side material changes confidence."
                    ),
                    references=conflict_assessment.side_assessments[0].references
                    + conflict_assessment.side_assessments[1].references,
                    uncertainty="Unresolved missing inputs: "
                    + (", ".join(conflict_assessment.missing_inputs) or "none"),
                )
            )
        else:
            threshold = profile.scoring.conflict_severity.high_threshold
            signals.append(
                FalsificationSignal(
                    code="additional_high_quality_opposing_evidence",
                    statement=(
                        f"New high-quality opposing evidence on {subject_label} could raise "
                        "conflict severity and lower confidence."
                    ),
                    trigger=f"severity_above_{threshold:g}",
                    estimated_impact=(
                        f"current severity score {conflict_assessment.severity_score:.1f} "
                        f"({conflict_assessment.severity})."
                    ),
                    references=conflict_assessment.disagreement_summary.get("opposing_refs", [])
                    or conflict_assessment.side_assessments[1].references,
                )
            )

    if confidence_score is not None:
        target = max(0.0, round(confidence_score - spec.confidence_drop_threshold, 1))
        signals.append(
            FalsificationSignal(
                code="confidence_drop_threshold",
                statement=(
                    f"A confidence drop of {spec.confidence_drop_threshold:g} points would move "
                    f"the conclusion from {confidence_score:.1f} to {target:.1f}."
                ),
                trigger=f"confidence_delta_{spec.confidence_drop_threshold:g}",
                estimated_impact=f"threshold target confidence {target:.1f}.",
                references=[],
                uncertainty="Derived from profile confidence-drop threshold.",
            )
        )

    if unknown_fields:
        signals.append(
            FalsificationSignal(
                code="resolve_unknown_study_fields",
                statement=(
                    "Resolving unknown/conflicting study metadata fields "
                    f"({', '.join(sorted(set(unknown_fields)))}) could change evidence quality."
                ),
                trigger="unknown_study_metadata",
                estimated_impact="study metadata component is penalized conservatively.",
                references=[{"kind": "study_metadata", "fields": sorted(set(unknown_fields))}],
                uncertainty="Explicit unknown fields lower confidence until resolved.",
            )
        )

    for criterion in sorted(
        {str(item).strip() for item in falsification_criteria if str(item).strip()}
    ):
        signals.append(
            FalsificationSignal(
                code="validation_falsification_criterion",
                statement=criterion,
                trigger="profile_or_validation_plan_criterion",
                estimated_impact="If observed, this criterion would refute the current conclusion.",
                references=[],
            )
        )

    signals.sort(key=lambda item: (item.code, item.statement, item.trigger))
    truncated = False
    if len(signals) > spec.max_signals:
        signals = signals[: spec.max_signals]
        truncated = True
    warnings = ["falsification_signals_truncated"] if truncated else []
    anchors = {
        "confidence_score": confidence_score,
        "conflict_severity": (
            conflict_assessment.severity if conflict_assessment is not None else None
        ),
        "conflict_severity_score": (
            conflict_assessment.severity_score if conflict_assessment is not None else None
        ),
        "quality_scores": [
            {
                "paper_id": item.paper_id,
                "score": item.score,
                "reliability_level": item.reliability_level,
            }
            for item in sorted(
                quality_assessments,
                key=lambda q: (
                    q.paper_id if q.paper_id is not None else -1,
                    q.inputs_hash,
                ),
            )
        ],
        "profile": spec.model_dump(mode="json"),
    }
    inputs_payload = {
        "subject_kind": subject_kind,
        "subject_id": subject_id,
        "scope_key": scope_key,
        "confidence_score": confidence_score,
        "quality_assessment_hashes": sorted(item.inputs_hash for item in quality_assessments),
        "conflict_inputs_hash": (
            conflict_assessment.inputs_hash if conflict_assessment is not None else None
        ),
        "unknown_fields": sorted(set(unknown_fields)),
        "falsification_criteria": sorted(
            {str(item).strip() for item in falsification_criteria if str(item).strip()}
        ),
        "profile": spec.model_dump(mode="json"),
    }
    inputs_hash = sha256_json(
        {
            "scoring_profile_hash": scoring_hash,
            "inputs": inputs_payload,
        }
    )
    return FalsificationSummary(
        subject_kind=subject_kind,
        subject_id=subject_id,
        scope_key=scope_key,
        profile_name=profile.name,
        profile_version=profile.version,
        scoring_profile_hash=scoring_hash,
        inputs_hash=inputs_hash,
        conclusion=conclusion,
        signals=signals,
        anchors=anchors,
        inputs=inputs_payload,
        warnings=warnings,
    )


__all__ = [
    "CALIBRATION_SCHEMA_VERSION",
    "CalibrationComponent",
    "ConflictSeverity",
    "ConflictSeverityAssessment",
    "ConflictSideAssessment",
    "EvidenceQualityAssessment",
    "FalsificationSignal",
    "FalsificationSummary",
    "ReliabilityLevel",
    "RetractionStatus",
    "assess_conflict_severity",
    "assess_evidence_quality",
    "build_falsification_summary",
    "normalize_retraction_status",
]
