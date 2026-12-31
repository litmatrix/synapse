"""Deterministic confidence and novelty scoring rubrics for Stage 5."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from synapse.core.synthesis import ChainStep, CritiqueOutput
from synapse.db.base import NoveltyStatus
from synapse.domains.base import (
    ConfidenceScoringSpec,
    EvidenceCalibrationSpec,
    NoveltyScoringSpec,
    ScoringProfile,
    ScoringThresholds,
    StudyQualityScoringSpec,
)

CONFIDENCE_RUBRIC_VERSION: Literal["confidence-rubric-v1"] = "confidence-rubric-v1"
NOVELTY_RUBRIC_VERSION: Literal["novelty-rubric-v1"] = "novelty-rubric-v1"
CONFIDENCE_WEIGHTS: dict[str, float] = {
    "evidence_support": 0.30,
    "chain_citation": 0.20,
    "verification": 0.15,
    "mechanistic_completeness": 0.15,
    "critic_assessment": 0.20,
}
NOVELTY_WEIGHTS: dict[str, float] = {
    "direct_absence": 0.50,
    "citation_absence": 0.30,
    "bridge_specificity": 0.20,
}
_CRITIC_BASE: dict[str, float] = {"accept": 1.0, "revise": 0.5, "reject": 0.0}
_ISSUE_PENALTIES: dict[str, float] = {"high": 0.25, "medium": 0.10, "low": 0.02}
DEFAULT_CONFIDENCE_SPEC = ConfidenceScoringSpec()
DEFAULT_NOVELTY_SPEC = NoveltyScoringSpec()
DEFAULT_SCORING_THRESHOLDS = ScoringThresholds()


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScoreComponent(_StrictModel):
    name: str
    value: float = Field(ge=0.0, le=1.0)
    weight: float = Field(ge=0.0, le=1.0)
    contribution: float
    inputs: dict[str, Any]
    explanation: str


class ConfidenceBreakdown(_StrictModel):
    score: float = Field(ge=0.0, le=100.0)
    rubric_version: str = CONFIDENCE_RUBRIC_VERSION
    components: list[ScoreComponent]


class NoveltyBreakdown(_StrictModel):
    score: float = Field(ge=0.0, le=100.0)
    status: NoveltyStatus
    rubric_version: str = NOVELTY_RUBRIC_VERSION
    components: list[ScoreComponent]
    thresholds: dict[str, float]


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))


def _finalize(
    raw_components: list[tuple[str, float, dict[str, Any], str]],
    weights: dict[str, float],
) -> tuple[list[ScoreComponent], float]:
    components: list[ScoreComponent] = []
    total = 0.0
    for name, raw_value, inputs, explanation in raw_components:
        value = _clamp01(raw_value)
        weight = weights.get(name, 0.0)
        contribution = weight * value * 100.0
        total += contribution
        components.append(
            ScoreComponent(
                name=name,
                value=value,
                weight=weight,
                contribution=contribution,
                inputs=inputs,
                explanation=explanation,
            )
        )
    return components, round(min(100.0, max(0.0, total)), 1)


def resolve_novelty_thresholds(
    scoring_profile: ScoringProfile | None,
    *,
    novel_threshold: float | None = None,
    semi_novel_threshold: float | None = None,
) -> tuple[float, float]:
    """Resolve explicit novelty thresholds with profile/default fallbacks."""
    profile_thresholds = (
        scoring_profile.thresholds if scoring_profile is not None else DEFAULT_SCORING_THRESHOLDS
    )
    resolved_novel = (
        novel_threshold if novel_threshold is not None else profile_thresholds.novel_threshold
    )
    resolved_semi = (
        semi_novel_threshold
        if semi_novel_threshold is not None
        else profile_thresholds.semi_novel_threshold
    )
    if resolved_semi > resolved_novel:
        raise ValueError("semi_novel_threshold must not exceed novel_threshold")
    return resolved_novel, resolved_semi


def _study_field_states(study_metadata: Any) -> dict[str, str]:
    if study_metadata is None:
        return {}
    if isinstance(study_metadata, dict):
        if isinstance(study_metadata.get("fields"), list):
            study_metadata = study_metadata["fields"]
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
        if isinstance(item, dict):
            name = item.get("field_name")
            state = item.get("state")
        else:
            name = getattr(item, "field_name", None)
            state = getattr(item, "state", None)
        if isinstance(name, str) and isinstance(state, str):
            states[name] = state
    return states


def _study_quality_component(
    study_metadata: Any,
    spec: StudyQualityScoringSpec,
) -> tuple[float, dict[str, Any], str]:
    states = _study_field_states(study_metadata)
    required = list(spec.required_fields) if spec.required_fields else sorted(states)
    if not required:
        required = ["study_type", "model_population", "sample_size", "endpoints"]
    field_scores: dict[str, float] = {}
    resolved_states: dict[str, str] = {}
    for field_name in required:
        state = states.get(field_name, "not_reported")
        resolved_states[field_name] = state
        if state == "reported":
            field_scores[field_name] = 1.0
        else:
            penalty = spec.penalties.get(state, spec.penalties.get("not_reported", 0.0))
            field_scores[field_name] = max(0.0, 1.0 - penalty)
    value = sum(field_scores.values()) / len(field_scores) if field_scores else 0.0
    conflict_count = sum(1 for state in states.values() if state == "conflict")
    unknown_count = sum(1 for state in states.values() if state in {"unknown", "not_reported"})
    inputs: dict[str, Any] = {
        "required_fields": required,
        "field_states": resolved_states,
        "field_scores": field_scores,
        "penalties": dict(spec.penalties),
        "reported_field_count": sum(1 for state in states.values() if state == "reported"),
        "conflict_count": conflict_count,
        "unknown_count": unknown_count,
    }
    explanation = (
        "Mean of required study-metadata field scores: reported=1.0, unknown/conflict/"
        "not_reported penalized per profile study_quality penalties."
    )
    return value, inputs, explanation


def _evidence_calibration_component(
    evidence_quality: Any,
    spec: EvidenceCalibrationSpec,
) -> tuple[float, dict[str, Any], str]:
    assessments: list[Any]
    if evidence_quality is None:
        assessments = []
    elif isinstance(evidence_quality, (str, bytes, dict)) or hasattr(evidence_quality, "score"):
        assessments = [evidence_quality]
    elif isinstance(evidence_quality, Sequence):
        assessments = list(evidence_quality)
    else:
        assessments = [evidence_quality]
    scores: list[float] = []
    levels: list[str] = []
    missing_inputs: list[str] = []
    hashes: list[str] = []
    for item in assessments:
        if isinstance(item, dict):
            raw_score = item.get("score", item.get("quality_score"))
            raw_level = item.get("reliability_level")
            raw_missing = item.get("missing_inputs") or []
            raw_hash = item.get("inputs_hash")
        else:
            raw_score = getattr(item, "score", None)
            raw_level = getattr(item, "reliability_level", None)
            raw_missing = getattr(item, "missing_inputs", None) or []
            raw_hash = getattr(item, "inputs_hash", None)
        if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
            normalized = float(raw_score) / 100.0 if raw_score > 1.0 else float(raw_score)
            scores.append(min(1.0, max(0.0, normalized)))
        if isinstance(raw_level, str):
            levels.append(raw_level)
        if isinstance(raw_missing, Sequence) and not isinstance(raw_missing, (str, bytes)):
            missing_inputs.extend(str(value) for value in raw_missing if str(value))
        if isinstance(raw_hash, str):
            hashes.append(raw_hash)
    value = sum(scores) / len(scores) if scores else 0.0
    inputs: dict[str, Any] = {
        "assessment_count": len(assessments),
        "quality_scores": [round(score * 100.0, 1) for score in scores],
        "reliability_levels": sorted(levels),
        "missing_inputs": sorted(set(missing_inputs)),
        "assessment_hashes": sorted(hashes),
        "component_weights": {
            "study_metadata": spec.study_metadata_weight,
            "source_type": spec.source_type_weight,
            "recency": spec.recency_weight,
            "retraction": spec.retraction_weight,
            "citation_context": spec.citation_context_weight,
        },
    }
    explanation = (
        "Mean profile-calibrated evidence quality across cited assessments; missing/unknown "
        "inputs are penalized inside each assessment and listed explicitly."
    )
    return value, inputs, explanation


def compute_confidence_score(
    *,
    paper_count_a: int,
    paper_count_c: int,
    chain: Sequence[ChainStep],
    verification_passed: bool,
    critic: CritiqueOutput,
    verified_pmids: Collection[str] | None = None,
    scoring_profile: ScoringProfile | None = None,
    study_metadata: Any | None = None,
    evidence_quality: Any | None = None,
) -> ConfidenceBreakdown:
    """Compute the confidence breakdown from verified synthesis inputs."""
    weights = (
        scoring_profile.confidence_weights if scoring_profile is not None else CONFIDENCE_WEIGHTS
    )
    study_quality_spec = (
        scoring_profile.study_quality if scoring_profile is not None else StudyQualityScoringSpec()
    )
    calibration_spec = (
        scoring_profile.evidence_calibration
        if scoring_profile is not None
        else EvidenceCalibrationSpec()
    )
    study_quality_enabled = study_quality_spec.enabled and study_quality_spec.weight > 0.0
    evidence_calibration_enabled = calibration_spec.enabled and calibration_spec.weight > 0.0
    component_weights: dict[str, float] = {}
    if study_quality_enabled:
        component_weights["study_quality"] = study_quality_spec.weight
    if evidence_calibration_enabled:
        component_weights["evidence_calibration"] = calibration_spec.weight
    component_total = sum(component_weights.values())
    if component_total > 1.0:
        component_weights = {
            name: weight / component_total for name, weight in component_weights.items()
        }
        component_total = 1.0
    base_scale = 1.0 - component_total
    effective_weights = {name: weight * base_scale for name, weight in weights.items()}
    effective_weights.update(component_weights)
    penalties = (
        scoring_profile.critic_issue_penalties if scoring_profile is not None else _ISSUE_PENALTIES
    )
    rubric_version = (
        scoring_profile.confidence_rubric_version
        if scoring_profile is not None
        else CONFIDENCE_RUBRIC_VERSION
    )
    spec = (
        scoring_profile.confidence_spec if scoring_profile is not None else DEFAULT_CONFIDENCE_SPEC
    )
    allowed_pmids: set[str] | None = set(verified_pmids) if verified_pmids is not None else None

    def _allowed(pmid: str) -> bool:
        return allowed_pmids is None or pmid in allowed_pmids

    support_a = min(1.0, max(0, paper_count_a) / spec.support_cap)
    support_c = min(1.0, max(0, paper_count_c) / spec.support_cap)
    evidence_support = (support_a + support_c) / 2.0

    cited_pmids = {pmid for step in chain for pmid in step.pmids if _allowed(pmid)}
    citation_breadth = min(1.0, len(cited_pmids) / spec.citation_breadth_cap)
    if chain:
        steps_with_valid_pmid = sum(
            1 for step in chain if any(_allowed(pmid) for pmid in step.pmids)
        ) / len(chain)
    else:
        steps_with_valid_pmid = 0.0
    chain_citation = 0.5 * citation_breadth + 0.5 * steps_with_valid_pmid

    verification = 1.0 if verification_passed else 0.0

    if chain:
        roles = {step.role for step in chain}
        role_coverage = 1.0 if set(spec.required_roles) <= roles else 0.0
        direction_coverage = sum(1 for step in chain if step.direction != "unknown") / len(chain)
        quote_coverage = sum(1 for step in chain if step.evidence_quotes) / len(chain)
    else:
        role_coverage = 0.0
        direction_coverage = 0.0
        quote_coverage = 0.0
    mechanistic_total = (
        spec.mechanistic_role_weight
        + spec.mechanistic_direction_weight
        + spec.mechanistic_quote_weight
    )
    mechanistic_completeness = (
        spec.mechanistic_role_weight * role_coverage
        + spec.mechanistic_direction_weight * direction_coverage
        + spec.mechanistic_quote_weight * quote_coverage
    ) / mechanistic_total

    base = spec.critic_verdict_scores.get(critic.verdict, 0.0)
    issue_counts = {
        "high": sum(1 for issue in critic.issues if issue.severity == "high"),
        "medium": sum(1 for issue in critic.issues if issue.severity == "medium"),
        "low": sum(1 for issue in critic.issues if issue.severity == "low"),
    }
    penalty = sum(count * penalties[severity] for severity, count in issue_counts.items())
    critic_assessment = max(0.0, base - penalty)

    raw_components: list[tuple[str, float, dict[str, Any], str]] = [
        (
            "evidence_support",
            evidence_support,
            {
                "paper_count_a": paper_count_a,
                "paper_count_c": paper_count_c,
                "support_a": support_a,
                "support_c": support_c,
            },
            f"Mean of min(1, a/{spec.support_cap:g}) and min(1, c/{spec.support_cap:g}) "
            "for the primary bridge.",
        ),
        (
            "chain_citation",
            chain_citation,
            {
                "distinct_verified_pmids": len(cited_pmids),
                "steps_with_valid_pmid": steps_with_valid_pmid,
                "step_count": len(chain),
            },
            f"Half citation breadth (distinct PMIDs/{spec.citation_breadth_cap:g}) "
            "plus half valid-step coverage.",
        ),
        (
            "verification",
            verification,
            {"verification_passed": verification_passed},
            "Binary credit for passed synthesis and critic citation verification.",
        ),
        (
            "mechanistic_completeness",
            mechanistic_completeness,
            {
                "role_coverage": role_coverage,
                "direction_coverage": direction_coverage,
                "quote_coverage": quote_coverage,
            },
            "Role, explicit-direction, and evidence-quote coverage across chain steps.",
        ),
        (
            "critic_assessment",
            critic_assessment,
            {
                "verdict": critic.verdict,
                "critic_reported_confidence": critic.confidence,
                "issue_counts": issue_counts,
                "penalty": penalty,
            },
            "Critic verdict base minus severity-weighted issue penalties.",
        ),
    ]
    if study_quality_enabled:
        study_value, study_inputs, study_explanation = _study_quality_component(
            study_metadata, study_quality_spec
        )
        raw_components.append(("study_quality", study_value, study_inputs, study_explanation))
    if evidence_calibration_enabled:
        calibration_value, calibration_inputs, calibration_explanation = (
            _evidence_calibration_component(evidence_quality, calibration_spec)
        )
        raw_components.append(
            (
                "evidence_calibration",
                calibration_value,
                calibration_inputs,
                calibration_explanation,
            )
        )
    components, score = _finalize(raw_components, effective_weights)
    return ConfidenceBreakdown(
        score=score,
        rubric_version=rubric_version,
        components=components,
    )


def compute_novelty_score(
    *,
    direct_cooccurrence_count: int,
    direct_ratio: float,
    overlap_count: int,
    max_direct_overlap_ratio: float,
    citation_cross_link_count: int,
    citation_checked_count: int,
    citation_error: str | None,
    specificity_penalty: float,
    novel_threshold: float | None = None,
    semi_novel_threshold: float | None = None,
    direct_cooccurrence_checked: bool = True,
    scoring_profile: ScoringProfile | None = None,
) -> NoveltyBreakdown:
    """Compute the novelty breakdown and status from Stage 1/3 evidence."""
    weights = scoring_profile.novelty_weights if scoring_profile is not None else NOVELTY_WEIGHTS
    rubric_version = (
        scoring_profile.novelty_rubric_version
        if scoring_profile is not None
        else NOVELTY_RUBRIC_VERSION
    )
    spec = scoring_profile.novelty_spec if scoring_profile is not None else DEFAULT_NOVELTY_SPEC
    resolved_novel, resolved_semi = resolve_novelty_thresholds(
        scoring_profile,
        novel_threshold=novel_threshold,
        semi_novel_threshold=semi_novel_threshold,
    )
    if not direct_cooccurrence_checked:
        direct_absence = 0.0
    elif direct_cooccurrence_count == 0:
        direct_absence = (
            spec.direct_absence_full if overlap_count == 0 else spec.direct_absence_overlap_penalty
        )
    elif max_direct_overlap_ratio > 0 and direct_ratio <= max_direct_overlap_ratio:
        direct_absence = max(
            0.0,
            spec.direct_absence_tolerance_scale * (1.0 - direct_ratio / max_direct_overlap_ratio),
        )
    else:
        direct_absence = 0.0

    if citation_error is not None:
        citation_absence = 0.0
    elif citation_cross_link_count == 0:
        citation_absence = spec.citation_absence_full
    else:
        citation_absence = max(
            0.0,
            spec.citation_absence_full
            - spec.citation_absence_scale
            * min(1.0, citation_cross_link_count / max(1, citation_checked_count)),
        )
    bridge_specificity = _clamp01(specificity_penalty)

    raw_components: list[tuple[str, float, dict[str, Any], str]] = [
        (
            "direct_absence",
            direct_absence,
            {
                "direct_cooccurrence_count": direct_cooccurrence_count,
                "direct_ratio": direct_ratio,
                "overlap_count": overlap_count,
                "max_direct_overlap_ratio": max_direct_overlap_ratio,
                "direct_cooccurrence_checked": direct_cooccurrence_checked,
            },
            "Absence of direct A-C co-mentions; zero when not checked or outside tolerance.",
        ),
        (
            "citation_absence",
            citation_absence,
            {
                "citation_cross_link_count": citation_cross_link_count,
                "citation_checked_count": citation_checked_count,
                "citation_error": citation_error,
            },
            "Absence of observed A-C citation links (zero when citation check failed).",
        ),
        (
            "bridge_specificity",
            bridge_specificity,
            {"specificity_penalty": specificity_penalty},
            "T5 specificity penalty for the primary bridge entity.",
        ),
    ]
    components, score = _finalize(raw_components, weights)

    if (
        score >= resolved_novel
        and direct_cooccurrence_checked
        and direct_cooccurrence_count == 0
        and citation_cross_link_count == 0
        and citation_error is None
    ):
        status = NoveltyStatus.NOVEL
    elif score >= resolved_semi:
        status = NoveltyStatus.SEMI_NOVEL
    else:
        status = NoveltyStatus.KNOWN

    return NoveltyBreakdown(
        score=score,
        status=status,
        rubric_version=rubric_version,
        components=components,
        thresholds={
            "novel": resolved_novel,
            "semi_novel": resolved_semi,
        },
    )
