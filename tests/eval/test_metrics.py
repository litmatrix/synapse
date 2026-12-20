"""Unit tests for evaluation metrics and report hashing."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from synapse.eval.cases import GoldenCase, GoldenConcept
from synapse.eval.metrics import (
    BridgeEntry,
    EvalCaseResult,
    aggregate_metrics,
    bridge_matches_concept,
    compute_reproducibility_hash,
    covered_golden_concepts,
    evaluate_citations,
    is_novelty_false_positive,
    match_golden_concepts,
)


def _case(positive: bool = True, concepts: list[GoldenConcept] | None = None) -> GoldenCase:
    if positive:
        return GoldenCase(
            id="case",
            entity_a_text="a",
            entity_c_text="c",
            positive=True,
            golden_concepts=concepts
            or [
                GoldenConcept(
                    id="blood_viscosity",
                    canonical_name="Blood Viscosity",
                    aliases=["blood viscosity", "plasma viscosity"],
                ),
                GoldenConcept(
                    id="thromboxane",
                    canonical_name="Thromboxane",
                    aliases=["thromboxane", "thromboxane a2"],
                ),
            ],
        )
    return GoldenCase(
        id="control",
        entity_a_text="a",
        entity_c_text="c",
        positive=False,
        expected_novel=False,
        golden_concepts=[],
    )


def _bridge(
    rank: int,
    entity_id: str,
    name: str,
    *,
    aliases: tuple[str, ...] = (),
    score: float = 0.5,
) -> BridgeEntry:
    return BridgeEntry(
        rank=rank,
        entity_id=entity_id,
        name=name,
        score=score,
        paper_count_a=2,
        paper_count_c=2,
        aliases=aliases,
    )


def _result(
    case_id: str,
    *,
    positive: bool = True,
    status: str = "completed",
    recovery: bool | None = None,
    first_hit_rank: int | None = None,
    concept_recall: float | None = None,
    novelty_fp: bool | None = None,
    checked: int = 2,
    valid: int = 2,
    traceable: int = 2,
    cost: float = 0.01,
    incremental: float = 0.01,
    cached: bool = False,
    run_id: str = "run-1",
    error: str | None = None,
) -> EvalCaseResult:
    return EvalCaseResult(
        case_id=case_id,
        entity_a="a",
        entity_c="c",
        before_year=1986,
        positive=positive,
        expected_novel=not positive or None,
        status=status,  # type: ignore[arg-type]
        error=error,
        run_id=run_id,
        config_hash="hash",
        cached=cached,
        recovery_at_k=recovery,
        first_hit_rank=first_hit_rank,
        concept_recall_at_k=concept_recall,
        novelty_false_positive=novelty_fp,
        citations_checked=checked,
        citation_valid_count=valid,
        citation_validity=(valid / checked if checked else None),
        traceability_rate=(traceable / checked if checked else None),
        traceable_count=traceable,
        llm_calls=3,
        input_tokens=20,
        output_tokens=10,
        run_cost_usd=cost,
        incremental_cost_usd=incremental,
        wall_time_seconds=1.0,
    )


def test_bridge_matching_handles_aliases_case_and_curies() -> None:
    concept = GoldenConcept(
        id="concept",
        canonical_name="Blood Viscosity",
        aliases=["plasma viscosity", "whole blood viscosity"],
        curies=["MESH:D014783"],
    )
    assert bridge_matches_concept(
        entity_id="MESH:X",
        entity_name="blood viscosity",
        aliases=[],
        concept=concept,
    )
    assert bridge_matches_concept(
        entity_id="MESH:X",
        entity_name="Plasma  Viscosity",
        aliases=[],
        concept=concept,
    )
    assert bridge_matches_concept(
        entity_id="MESH:X",
        entity_name="Whole Blood Viscosity Measurement",
        aliases=[],
        concept=concept,
    )
    assert bridge_matches_concept(
        entity_id="MESH:D014783",
        entity_name="Unrelated",
        aliases=[],
        concept=concept,
    )
    assert not bridge_matches_concept(
        entity_id="MESH:X",
        entity_name="viscosity of urine",
        aliases=[],
        concept=concept,
    )
    assert not bridge_matches_concept(
        entity_id="MESH:X",
        entity_name="blood",
        aliases=[],
        concept=GoldenConcept(
            id="p",
            canonical_name="blood pressure",
            aliases=["blood pressure"],
        ),
    )


def test_match_golden_concepts_recovery_and_rank() -> None:
    case = _case()
    bridges = [
        _bridge(1, "MESH:X1", "Inflammation"),
        _bridge(2, "MESH:X2", "Other"),
        _bridge(3, "MESH:X3", "Plasma Viscosity"),
        _bridge(4, "MESH:X4", "Thromboxane A2"),
    ]

    summary = match_golden_concepts(bridges, case, k=3)

    assert summary.recovery_at_k is True
    assert summary.first_hit_rank == 3
    assert summary.concept_recall_at_k == pytest.approx(0.5)
    assert summary.matched_golden_concepts == ["blood_viscosity"]
    assert [row.rank for row in summary.top_bridges] == [1, 2, 3]
    assert summary.top_bridges[2].matched_concepts == ["blood_viscosity"]


def test_match_golden_concepts_no_hit_and_negative_case() -> None:
    case = _case()
    bridges = [_bridge(1, "MESH:X1", "Inflammation"), _bridge(2, "MESH:X2", "Other")]

    summary = match_golden_concepts(bridges, case, k=5)
    assert summary.recovery_at_k is False
    assert summary.first_hit_rank is None
    assert summary.concept_recall_at_k == 0.0

    control = _case(positive=False)
    control_summary = match_golden_concepts(bridges, control, k=5)
    assert control_summary.recovery_at_k is None
    assert control_summary.concept_recall_at_k is None
    assert len(control_summary.top_bridges) == 2


def test_covered_golden_concepts_uses_corpus_vocabulary() -> None:
    concepts = [
        GoldenConcept(id="a", canonical_name="Blood Viscosity", aliases=["plasma viscosity"]),
        GoldenConcept(id="b", canonical_name="Thromboxane", aliases=["thromboxane a2"]),
    ]
    vocabulary = [
        ("MESH:1", "Plasma Viscosity", ()),
        ("MESH:2", "Inflammation", ("inflammation",)),
    ]
    assert covered_golden_concepts(vocabulary, concepts) == ["a"]


def test_evaluate_citations_valid_invalid_and_traceability() -> None:
    evaluation = evaluate_citations(
        emitted_pmids=["101", "101", "201", "999", "888"],
        corpus_pmids={"101", "201"},
        known_pmids={"101", "201", "999"},
        dossier_citation_pmids={"101", "201", "999"},
    )
    assert evaluation.checked_pmids == 4
    assert evaluation.valid_pmids == 2
    assert evaluation.invalid_pmids == ["888", "999"]
    assert evaluation.citation_validity == pytest.approx(0.5)
    assert evaluation.traceable_count == 3
    assert evaluation.traceability_rate == pytest.approx(0.75)
    assert evaluation.citations_traceable is False

    empty = evaluate_citations(
        emitted_pmids=[],
        corpus_pmids=set(),
        known_pmids=set(),
        dossier_citation_pmids=set(),
    )
    assert empty.citation_validity is None
    assert empty.citations_traceable is True


def test_novelty_false_positive_helper() -> None:
    positive = _case()
    control = _case(positive=False)
    assert is_novelty_false_positive(positive, "novel") is None
    assert is_novelty_false_positive(control, "novel") is True
    assert is_novelty_false_positive(control, "NOVEL") is True
    assert is_novelty_false_positive(control, "semi_novel") is False
    assert is_novelty_false_positive(control, None) is False


def test_aggregate_metrics() -> None:
    results = [
        _result(
            "positive_hit",
            positive=True,
            recovery=True,
            first_hit_rank=2,
            concept_recall=0.5,
            cost=0.02,
        ),
        _result(
            "positive_miss",
            positive=True,
            recovery=False,
            first_hit_rank=None,
            concept_recall=0.0,
            cost=0.01,
        ),
        _result(
            "positive_failed",
            positive=True,
            status="failed",
            error="boom",
            checked=0,
            valid=0,
            traceable=0,
            cost=0.03,
            incremental=0.03,
        ),
        _result(
            "negative_fp",
            positive=False,
            novelty_fp=True,
            cost=0.01,
            checked=1,
            valid=1,
            traceable=1,
        ),
        _result(
            "negative_ok",
            positive=False,
            novelty_fp=False,
            cost=0.01,
            checked=1,
            valid=0,
            traceable=1,
        ),
    ]

    metrics = aggregate_metrics(results, k=5)

    assert metrics.total_cases == 5
    assert metrics.completed_cases == 4
    assert metrics.failed_cases == 1
    assert metrics.case_success_rate == pytest.approx(0.8)
    assert metrics.positive_cases == 3
    assert metrics.positive_completed == 2
    assert metrics.negative_cases == 2
    assert metrics.negative_completed == 2
    assert metrics.recovery_at_k == pytest.approx(0.5)
    assert metrics.per_case_recovery_at_k == {
        "positive_hit": True,
        "positive_miss": False,
    }
    assert metrics.mean_concept_recall_at_k == pytest.approx(0.25)
    assert metrics.mean_first_hit_rank == pytest.approx(2.0)
    assert metrics.citations_checked == 6
    assert metrics.citation_valid_count == 5
    assert metrics.citation_validity == pytest.approx(5 / 6)
    assert metrics.traceability_rate == pytest.approx(1.0)
    assert metrics.novelty_false_positive_rate == pytest.approx(0.5)
    assert metrics.novelty_false_positive_cases == ["negative_fp"]
    assert metrics.total_cost_usd == pytest.approx(0.08)
    assert metrics.mean_cost_per_completed_case_usd == pytest.approx(0.05 / 4)
    assert metrics.evaluation_incremental_cost_usd == pytest.approx(0.07)
    assert metrics.total_llm_calls == 15
    assert metrics.total_input_tokens == 100
    assert metrics.total_output_tokens == 50


def test_aggregate_metrics_empty_denominators() -> None:
    failed = _result("p", status="failed", checked=0, valid=0, traceable=0)
    metrics = aggregate_metrics([failed], k=5)
    assert metrics.recovery_at_k is None
    assert metrics.citation_validity is None
    assert metrics.novelty_false_positive_rate is None
    assert metrics.mean_cost_per_completed_case_usd is None


def test_reproducibility_hash_ignores_volatile_fields() -> None:
    cases = [_result("p", positive=True, recovery=True, first_hit_rank=1, concept_recall=1.0)]
    case_def = _case()
    metrics = aggregate_metrics(cases, k=5)
    first_hash = compute_reproducibility_hash(
        cases=cases,
        metrics=metrics,
        case_definitions={"p": case_def},
        k=5,
        provenance={"pipeline_version": "0.1.0"},
    )

    volatile = [
        _result(
            "p",
            positive=True,
            recovery=True,
            first_hit_rank=1,
            concept_recall=1.0,
            cached=True,
            run_id="run-2",
            incremental=0.0,
        )
    ]
    second_hash = compute_reproducibility_hash(
        cases=volatile,
        metrics=aggregate_metrics(volatile, k=5),
        case_definitions={"p": case_def},
        k=5,
        provenance={"pipeline_version": "0.1.0"},
    )
    assert first_hash == second_hash

    changed = [_result("p", positive=True, recovery=False, first_hit_rank=None, concept_recall=0.0)]
    changed_hash = compute_reproducibility_hash(
        cases=changed,
        metrics=aggregate_metrics(changed, k=5),
        case_definitions={"p": case_def},
        k=5,
        provenance={"pipeline_version": "0.1.0"},
    )
    assert changed_hash != first_hash


def test_report_schema_rejects_extra_fields() -> None:
    from synapse.eval.metrics import EvaluationReport

    payload = {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "package_version": "0.1.0",
        "k": 5,
        "metrics": aggregate_metrics([], k=5).model_dump(mode="json"),
        "cases": [],
        "case_definitions": {},
        "provenance": {},
        "reproducibility_hash": "abc",
    }
    report = EvaluationReport.model_validate(payload)
    assert report.schema_version == "eval-v1"
    payload["extra"] = "nope"
    with pytest.raises(ValidationError):
        EvaluationReport.model_validate(payload)
