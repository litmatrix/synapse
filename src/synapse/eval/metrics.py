"""Evaluation metrics, report schemas, and reproducibility hashing."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from synapse.core.dossier import Dossier
from synapse.db.base import NoveltyStatus
from synapse.db.repositories.entities import normalize_alias
from synapse.eval.cases import GoldenCase, GoldenConcept

EVAL_SCHEMA_VERSION: Literal["eval-v1"] = "eval-v1"
EVAL_METHODOLOGY_VERSION: Literal["eval-v1"] = "eval-v1"

METRIC_DEFINITIONS: dict[str, str] = {
    "recovery_at_k": (
        "Mean over completed positive cases of 1 if any golden bridge concept matches "
        "a top-k ranked bridge entity (name, alias, or CURIE), else 0."
    ),
    "concept_recall_at_k": (
        "Mean over completed positive cases of matched golden concepts in top-k "
        "divided by total golden concepts for the case."
    ),
    "citation_validity": (
        "Micro-average fraction of emitted PMIDs (chain steps, quoted evidence, "
        "protocol items, critic references) that exist in papers and belong to the "
        "run corpus A/C papers."
    ),
    "traceability_rate": (
        "Micro-average fraction of emitted PMIDs present in the Dossier citation provenance table."
    ),
    "novelty_false_positive_rate": (
        "Fraction of completed negative-control cases whose final hypothesis "
        "novelty_status is NOVEL."
    ),
    "cost_usd": (
        "Sum of recorded LLM call cost_usd per case; mean is over completed cases. "
        "evaluation_incremental_cost_usd measures new LLM spend during this evaluation."
    ),
}


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class BridgeEntry:
    rank: int
    entity_id: str
    name: str
    score: float
    paper_count_a: int
    paper_count_c: int
    aliases: tuple[str, ...] = ()


class TopBridgeResult(_StrictModel):
    rank: int
    entity_id: str
    name: str
    score: float
    paper_count_a: int
    paper_count_c: int
    matched_concepts: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class BridgeMatchSummary:
    top_bridges: list[TopBridgeResult]
    recovery_at_k: bool | None
    first_hit_rank: int | None
    concept_recall_at_k: float | None
    matched_golden_concepts: list[str]


@dataclass(frozen=True)
class CitationEvaluation:
    checked_pmids: int
    valid_pmids: int
    invalid_pmids: list[str]
    citation_validity: float | None
    traceability_rate: float
    traceable_count: int
    citations_traceable: bool


class EvalCaseResult(_StrictModel):
    case_id: str
    entity_a: str
    entity_c: str
    before_year: int | None
    positive: bool
    expected_novel: bool | None
    status: Literal["completed", "failed"]
    error: str | None = None
    run_id: str | None = None
    config_hash: str | None = None
    cached: bool = False
    resumed: bool = False
    recovery_at_k: bool | None = None
    first_hit_rank: int | None = None
    concept_recall_at_k: float | None = None
    golden_concepts_in_corpus: list[str] = Field(default_factory=list)
    unmatched_golden_concepts: list[str] = Field(default_factory=list)
    top_bridges: list[TopBridgeResult] = Field(default_factory=list)
    novelty_status: str | None = None
    novelty_score: float | None = None
    confidence_score: float | None = None
    novelty_false_positive: bool | None = None
    disjointness: dict[str, Any] = Field(default_factory=dict)
    citations_checked: int = 0
    citation_valid_count: int = 0
    citation_validity: float | None = None
    citations_traceable: bool | None = None
    traceability_rate: float | None = None
    traceable_count: int = 0
    invalid_pmids: list[str] = Field(default_factory=list)
    verification: dict[str, Any] = Field(default_factory=dict)
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    run_cost_usd: float = 0.0
    incremental_cost_usd: float = 0.0
    wall_time_seconds: float | None = None
    hypothesis: str | None = None
    dossier_json_path: str | None = None
    dossier_markdown_path: str | None = None


class EvaluationMetrics(_StrictModel):
    k: int
    total_cases: int
    completed_cases: int
    failed_cases: int
    case_success_rate: float
    positive_cases: int
    positive_completed: int
    negative_cases: int
    negative_completed: int
    recovery_at_k: float | None = None
    per_case_recovery_at_k: dict[str, bool] = Field(default_factory=dict)
    mean_concept_recall_at_k: float | None = None
    mean_first_hit_rank: float | None = None
    citations_checked: int
    citation_valid_count: int
    citation_validity: float | None = None
    traceability_rate: float | None = None
    novelty_false_positive_rate: float | None = None
    novelty_false_positive_cases: list[str] = Field(default_factory=list)
    total_cost_usd: float
    mean_cost_per_completed_case_usd: float | None = None
    evaluation_incremental_cost_usd: float
    total_llm_calls: int
    total_input_tokens: int
    total_output_tokens: int


class EvaluationReport(_StrictModel):
    schema_version: Literal["eval-v1"] = "eval-v1"
    generated_at: str
    package_version: str
    git_commit: str | None = None
    methodology_version: Literal["eval-v1"] = "eval-v1"
    k: int
    metrics: EvaluationMetrics
    cases: list[EvalCaseResult]
    case_definitions: dict[str, GoldenCase]
    provenance: dict[str, Any]
    reproducibility_hash: str
    definitions: dict[str, str] = Field(default_factory=lambda: dict(METRIC_DEFINITIONS))


def _contains_token_sequence(haystack: list[str], needle: list[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    width = len(needle)
    return any(haystack[i : i + width] == needle for i in range(len(haystack) - width + 1))


def _terms_match(candidate_terms: Sequence[str], golden_terms: Sequence[str]) -> bool:
    candidates = {normalize_alias(term) for term in candidate_terms}
    goldens = {normalize_alias(term) for term in golden_terms}
    candidates.discard("")
    goldens.discard("")
    if candidates & goldens:
        return True
    for golden in goldens:
        golden_tokens = golden.split()
        if len(golden_tokens) < 2:
            continue
        for candidate in candidates:
            candidate_tokens = candidate.split()
            if len(candidate_tokens) < 2:
                continue
            if _contains_token_sequence(
                candidate_tokens, golden_tokens
            ) or _contains_token_sequence(golden_tokens, candidate_tokens):
                return True
    return False


def bridge_matches_concept(
    *,
    entity_id: str,
    entity_name: str,
    aliases: Sequence[str],
    concept: GoldenConcept,
) -> bool:
    if entity_id in concept.curies:
        return True
    golden_terms = [concept.canonical_name, *concept.aliases]
    return _terms_match([entity_name, *aliases], golden_terms)


def match_golden_concepts(
    bridges: Sequence[BridgeEntry],
    case: GoldenCase,
    *,
    k: int,
) -> BridgeMatchSummary:
    ordered = sorted(bridges, key=lambda bridge: (bridge.rank, bridge.entity_id))[:k]
    top_results: list[TopBridgeResult] = []
    matched: set[str] = set()
    first_hit_rank: int | None = None

    for bridge in ordered:
        matched_here = sorted(
            concept.id
            for concept in case.golden_concepts
            if bridge_matches_concept(
                entity_id=bridge.entity_id,
                entity_name=bridge.name,
                aliases=bridge.aliases,
                concept=concept,
            )
        )
        if matched_here and first_hit_rank is None:
            first_hit_rank = bridge.rank
        matched.update(matched_here)
        top_results.append(
            TopBridgeResult(
                rank=bridge.rank,
                entity_id=bridge.entity_id,
                name=bridge.name,
                score=bridge.score,
                paper_count_a=bridge.paper_count_a,
                paper_count_c=bridge.paper_count_c,
                matched_concepts=matched_here,
            )
        )

    if not case.positive or not case.golden_concepts:
        return BridgeMatchSummary(
            top_bridges=top_results,
            recovery_at_k=None,
            first_hit_rank=None,
            concept_recall_at_k=None,
            matched_golden_concepts=sorted(matched),
        )
    return BridgeMatchSummary(
        top_bridges=top_results,
        recovery_at_k=bool(matched),
        first_hit_rank=first_hit_rank,
        concept_recall_at_k=len(matched) / len(case.golden_concepts),
        matched_golden_concepts=sorted(matched),
    )


def covered_golden_concepts(
    vocabulary: Sequence[tuple[str, str, Sequence[str]]],
    concepts: Sequence[GoldenConcept],
) -> list[str]:
    covered: set[str] = set()
    for entity_id, name, aliases in vocabulary:
        for concept in concepts:
            if bridge_matches_concept(
                entity_id=entity_id,
                entity_name=name,
                aliases=aliases,
                concept=concept,
            ):
                covered.add(concept.id)
    return sorted(covered)


def collect_emitted_pmids(dossier: Dossier) -> list[str]:
    pmids: list[str] = []
    for step in dossier.hypothesis.chain:
        pmids.extend(step.pmids)
        pmids.extend(quote.pmid for quote in step.evidence_quotes)
    protocol = dossier.experimental_protocol
    protocol_items: list[Any] = [
        *protocol.models,
        *protocol.cell_lines,
        *protocol.doses,
        *protocol.controls,
        *protocol.readouts,
        *protocol.falsification_criteria,
    ]
    for item in protocol_items:
        pmids.extend(item.pmids)
    pmids.extend(dossier.provenance.critic.referenced_pmids)
    return sorted(set(pmids))


def evaluate_citations(
    *,
    emitted_pmids: Sequence[str],
    corpus_pmids: Collection[str],
    known_pmids: Collection[str],
    dossier_citation_pmids: Collection[str],
) -> CitationEvaluation:
    unique = sorted(set(emitted_pmids))
    if not unique:
        return CitationEvaluation(
            checked_pmids=0,
            valid_pmids=0,
            invalid_pmids=[],
            citation_validity=None,
            traceability_rate=1.0,
            traceable_count=0,
            citations_traceable=True,
        )
    corpus_set = set(corpus_pmids)
    known_set = set(known_pmids)
    dossier_set = set(dossier_citation_pmids)
    valid = [pmid for pmid in unique if pmid in corpus_set and pmid in known_set]
    invalid = [pmid for pmid in unique if pmid not in corpus_set or pmid not in known_set]
    traceable = [pmid for pmid in unique if pmid in dossier_set]
    return CitationEvaluation(
        checked_pmids=len(unique),
        valid_pmids=len(valid),
        invalid_pmids=invalid,
        citation_validity=len(valid) / len(unique),
        traceability_rate=len(traceable) / len(unique),
        traceable_count=len(traceable),
        citations_traceable=len(traceable) == len(unique),
    )


def is_novelty_false_positive(case: GoldenCase, novelty_status: str | None) -> bool | None:
    if case.positive:
        return None
    return (novelty_status or "").lower() == NoveltyStatus.NOVEL.value


def aggregate_metrics(results: Sequence[EvalCaseResult], *, k: int) -> EvaluationMetrics:
    ordered = sorted(results, key=lambda result: result.case_id)
    completed = [result for result in ordered if result.status == "completed"]
    failed = [result for result in ordered if result.status == "failed"]
    positives = [result for result in completed if result.positive]
    negatives = [result for result in completed if not result.positive]

    per_case_recovery = {
        result.case_id: bool(result.recovery_at_k)
        for result in positives
        if result.recovery_at_k is not None
    }
    recovery_at_k = (
        sum(1 for hit in per_case_recovery.values() if hit) / len(per_case_recovery)
        if per_case_recovery
        else None
    )
    recall_values = [
        result.concept_recall_at_k for result in positives if result.concept_recall_at_k is not None
    ]
    mean_concept_recall = sum(recall_values) / len(recall_values) if recall_values else None
    hit_ranks = [result.first_hit_rank for result in positives if result.first_hit_rank is not None]
    mean_first_hit_rank = sum(hit_ranks) / len(hit_ranks) if hit_ranks else None

    citations_checked = sum(result.citations_checked for result in completed)
    citation_valid_count = sum(result.citation_valid_count for result in completed)
    citation_validity = citation_valid_count / citations_checked if citations_checked > 0 else None
    traceable_count = sum(result.traceable_count for result in completed)
    traceability_rate = traceable_count / citations_checked if citations_checked > 0 else None

    false_positive_cases = [
        result.case_id for result in negatives if result.novelty_false_positive is True
    ]
    novelty_fp_rate = len(false_positive_cases) / len(negatives) if negatives else None

    total_cost = float(sum(result.run_cost_usd for result in ordered))
    completed_cost = float(sum(result.run_cost_usd for result in completed))
    mean_cost = completed_cost / len(completed) if completed else None

    return EvaluationMetrics(
        k=k,
        total_cases=len(ordered),
        completed_cases=len(completed),
        failed_cases=len(failed),
        case_success_rate=len(completed) / len(ordered) if ordered else 0.0,
        positive_cases=sum(1 for result in ordered if result.positive),
        positive_completed=len(positives),
        negative_cases=sum(1 for result in ordered if not result.positive),
        negative_completed=len(negatives),
        recovery_at_k=recovery_at_k,
        per_case_recovery_at_k=per_case_recovery,
        mean_concept_recall_at_k=mean_concept_recall,
        mean_first_hit_rank=mean_first_hit_rank,
        citations_checked=citations_checked,
        citation_valid_count=citation_valid_count,
        citation_validity=citation_validity,
        traceability_rate=traceability_rate,
        novelty_false_positive_rate=novelty_fp_rate,
        novelty_false_positive_cases=false_positive_cases,
        total_cost_usd=total_cost,
        mean_cost_per_completed_case_usd=mean_cost,
        evaluation_incremental_cost_usd=float(
            sum(result.incremental_cost_usd for result in ordered)
        ),
        total_llm_calls=sum(result.llm_calls for result in ordered),
        total_input_tokens=sum(result.input_tokens for result in ordered),
        total_output_tokens=sum(result.output_tokens for result in ordered),
    )


_VOLATILE_CASE_FIELDS = frozenset(
    {
        "run_id",
        "cached",
        "resumed",
        "incremental_cost_usd",
        "wall_time_seconds",
        "dossier_json_path",
        "dossier_markdown_path",
    }
)
_VOLATILE_METRIC_FIELDS = frozenset({"evaluation_incremental_cost_usd"})


def compute_reproducibility_hash(
    *,
    cases: Sequence[EvalCaseResult],
    metrics: EvaluationMetrics,
    case_definitions: Mapping[str, GoldenCase],
    k: int,
    provenance: Mapping[str, Any] | None = None,
) -> str:
    stable_cases: list[dict[str, Any]] = []
    for case in sorted(cases, key=lambda item: item.case_id):
        payload = case.model_dump(mode="json")
        for field_name in _VOLATILE_CASE_FIELDS:
            payload.pop(field_name, None)
        stable_cases.append(payload)
    stable_metrics = metrics.model_dump(mode="json")
    for field_name in _VOLATILE_METRIC_FIELDS:
        stable_metrics.pop(field_name, None)
    payload = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "methodology_version": EVAL_METHODOLOGY_VERSION,
        "k": k,
        "cases": stable_cases,
        "metrics": stable_metrics,
        "case_definitions": {
            case_id: definition.model_dump(mode="json")
            for case_id, definition in sorted(case_definitions.items())
        },
        "provenance": dict(provenance or {}),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
