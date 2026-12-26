"""Optional offline benchmark cases for local discovery pattern detectors."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from synapse import __version__
from synapse.core.evidence import compute_claim_key
from synapse.core.patterns import DiscoveryPattern, PatternKind, detect_patterns
from synapse.db.base import utcnow
from synapse.domains.base import ClaimPolarity, StoredClaim, StoredConcept
from synapse.domains.registry import get_domain_profile

PATTERN_EVAL_SCHEMA_VERSION: Literal["pattern-eval-v1"] = "pattern-eval-v1"
PATTERN_EVAL_METHODOLOGY_VERSION: Literal["pattern-eval-v1"] = "pattern-eval-v1"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExpectedPattern(_StrictModel):
    """One expected evidence-backed pattern in a benchmark case."""

    kind: PatternKind
    subject: str = Field(min_length=1)
    object: str = Field(min_length=1)
    required_document_ids: list[int] = Field(default_factory=list)
    min_evidence: int = Field(default=1, ge=1)


class PatternBenchmarkCase(_StrictModel):
    """Self-contained local corpus fixture and expected pattern records."""

    id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    domain_profile: str = "engineering"
    concepts: list[StoredConcept] = Field(min_length=1)
    claims: list[StoredClaim] = Field(default_factory=list)
    community_by_node: dict[str, str] = Field(default_factory=dict)
    relevant_concepts: list[str] = Field(default_factory=list)
    expected_patterns: list[ExpectedPattern] = Field(min_length=1)


class PatternCaseResult(_StrictModel):
    case_id: str
    description: str
    status: Literal["completed", "failed"] = "completed"
    error: str | None = None
    expected_patterns: list[ExpectedPattern] = Field(default_factory=list)
    matched_patterns: list[str] = Field(default_factory=list)
    missing_patterns: list[str] = Field(default_factory=list)
    unexpected_patterns: list[str] = Field(default_factory=list)
    pattern_count: int = 0
    evidence_count: int = 0
    patterns: list[DiscoveryPattern] = Field(default_factory=list)


class PatternBenchmarkMetrics(_StrictModel):
    total_cases: int
    completed_cases: int
    failed_cases: int
    passed_cases: int
    expected_total: int
    matched_total: int
    actual_total: int
    unexpected_total: int
    recall: float | None = None
    precision: float | None = None
    evidence_coverage: float | None = None


class PatternBenchmarkReport(_StrictModel):
    schema_version: Literal["pattern-eval-v1"] = PATTERN_EVAL_SCHEMA_VERSION
    methodology_version: Literal["pattern-eval-v1"] = PATTERN_EVAL_METHODOLOGY_VERSION
    generated_at: str
    package_version: str
    metrics: PatternBenchmarkMetrics
    cases: list[PatternCaseResult]
    case_definitions: dict[str, PatternBenchmarkCase]
    reproducibility_hash: str


def _normalize(value: str) -> str:
    return " ".join(value.split()).strip().casefold()


def _concept(
    document_id: int,
    name: str,
    concept_type: str,
    quote: str,
    *,
    chunk_index: int = 0,
    confidence: float = 0.9,
) -> StoredConcept:
    return StoredConcept(
        document_id=document_id,
        normalized_name=_normalize(name),
        name=name,
        concept_type=concept_type,
        mention_count=1,
        confidence=confidence,
        evidence_quotes=[{"chunk_index": chunk_index, "quote": quote}],
    )


def _claim(
    document_id: int,
    subject: str,
    predicate: str,
    obj: str,
    quote: str,
    *,
    chunk_index: int = 0,
    confidence: float = 0.9,
    polarity: ClaimPolarity = "positive",
) -> StoredClaim:
    subject_norm = _normalize(subject)
    object_norm = _normalize(obj)
    return StoredClaim(
        document_id=document_id,
        subject=subject,
        predicate=predicate,
        object=obj,
        subject_normalized=subject_norm,
        object_normalized=object_norm,
        confidence=confidence,
        chunk_index=chunk_index,
        evidence_quote=quote,
        claim_key=compute_claim_key(
            subject=subject_norm,
            predicate=predicate,
            object=object_norm,
            polarity=polarity,
        ),
        polarity=polarity,
    )


_CONTRADICTION_CASE = PatternBenchmarkCase(
    id="contradiction_coolant_stability",
    description="Opposing improves/degrades claims for the same concept pair.",
    concepts=[
        _concept(
            1,
            "Coolant Flow",
            "PROCESS",
            "Coolant flow improves thermal stability in lithium-ion packs.",
        ),
        _concept(1, "Thermal Stability", "METRIC", "thermal stability in lithium-ion packs"),
        _concept(
            2,
            "Coolant Flow",
            "PROCESS",
            "Coolant flow degrades thermal stability under high ambient temperature.",
        ),
        _concept(
            2, "Thermal Stability", "METRIC", "thermal stability under high ambient temperature"
        ),
    ],
    claims=[
        _claim(
            1,
            "Coolant Flow",
            "improves",
            "Thermal Stability",
            "Coolant flow improves thermal stability in lithium-ion packs.",
        ),
        _claim(
            2,
            "Coolant Flow",
            "degrades",
            "Thermal Stability",
            "Coolant flow degrades thermal stability under high ambient temperature.",
        ),
    ],
    expected_patterns=[
        ExpectedPattern(
            kind="contradiction",
            subject="Coolant Flow",
            object="Thermal Stability",
            required_document_ids=[1, 2],
            min_evidence=2,
        )
    ],
)

_GAP_CASE = PatternBenchmarkCase(
    id="gap_pump_thermal_runaway",
    description="Co-occurring concepts with no direct extracted claim between them.",
    concepts=[
        _concept(1, "Pump", "COMPONENT", "Pump forces coolant flow."),
        _concept(1, "Coolant Flow", "PROCESS", "coolant flow through the cold plate"),
        _concept(
            1,
            "Thermal Runaway",
            "FAILURE_MODE",
            "Pump and thermal runaway are both monitored during pack testing.",
        ),
    ],
    claims=[
        _claim(1, "Pump", "causes", "Coolant Flow", "Pump forces coolant flow."),
        _claim(
            1,
            "Coolant Flow",
            "prevents",
            "Thermal Runaway",
            "Coolant flow prevents thermal runaway in lithium-ion packs.",
        ),
    ],
    relevant_concepts=["Pump", "Thermal Runaway"],
    expected_patterns=[
        ExpectedPattern(
            kind="gap",
            subject="Pump",
            object="Thermal Runaway",
            required_document_ids=[1],
            min_evidence=2,
        )
    ],
)

_TRANSFER_CASE = PatternBenchmarkCase(
    id="transfer_pump_thermal_runaway",
    description="Two-claim mechanism chain crossing document communities via a bridge concept.",
    concepts=[
        _concept(1, "Pump", "COMPONENT", "Pump forces coolant flow."),
        _concept(1, "Coolant Flow", "PROCESS", "coolant flow through the cold plate"),
        _concept(2, "Coolant Flow", "PROCESS", "Coolant flow prevents thermal runaway."),
        _concept(2, "Thermal Runaway", "FAILURE_MODE", "thermal runaway in lithium-ion packs"),
    ],
    claims=[
        _claim(1, "Pump", "causes", "Coolant Flow", "Pump forces coolant flow."),
        _claim(
            2,
            "Coolant Flow",
            "prevents",
            "Thermal Runaway",
            "Coolant flow prevents thermal runaway in lithium-ion packs.",
        ),
    ],
    community_by_node={
        "concept:pump": "C01",
        "concept:coolant flow": "C01",
        "concept:thermal runaway": "C02",
    },
    expected_patterns=[
        ExpectedPattern(
            kind="cross_domain_transfer",
            subject="Pump",
            object="Thermal Runaway",
            required_document_ids=[1, 2],
            min_evidence=2,
        )
    ],
)

PATTERN_CASES: dict[str, PatternBenchmarkCase] = {
    case.id: case
    for case in (
        _CONTRADICTION_CASE,
        _GAP_CASE,
        _TRANSFER_CASE,
    )
}


def list_pattern_cases() -> list[PatternBenchmarkCase]:
    return [PATTERN_CASES[case_id] for case_id in sorted(PATTERN_CASES)]


def get_pattern_case(case_id: str) -> PatternBenchmarkCase:
    try:
        return PATTERN_CASES[case_id]
    except KeyError as exc:
        raise LookupError(f"unknown pattern benchmark case: {case_id}") from exc


def select_pattern_cases(
    case_ids: list[str] | tuple[str, ...] | None = None,
) -> list[PatternBenchmarkCase]:
    if case_ids is None:
        return list_pattern_cases()
    selected: list[PatternBenchmarkCase] = []
    seen: set[str] = set()
    for case_id in case_ids:
        if case_id in seen:
            continue
        seen.add(case_id)
        selected.append(get_pattern_case(case_id))
    return sorted(selected, key=lambda case: case.id)


def _pattern_key(kind: PatternKind, subject: str, obj: str) -> tuple[str, str, str]:
    if kind == "gap":
        left, right = sorted((_normalize(subject), _normalize(obj)))
        return (kind, left, right)
    return (kind, _normalize(subject), _normalize(obj))


def _pattern_label(kind: PatternKind, subject: str, obj: str) -> str:
    return f"{kind}:{subject}->{obj}"


def _evaluate_case(
    case: PatternBenchmarkCase,
    *,
    max_patterns: int,
) -> PatternCaseResult:
    profile = get_domain_profile(case.domain_profile)
    patterns = detect_patterns(
        case.concepts,
        case.claims,
        profile=profile,
        relevant_concepts=case.relevant_concepts,
        community_by_node=case.community_by_node,
        max_patterns=max_patterns,
    )
    expected_by_key = {
        _pattern_key(expected.kind, expected.subject, expected.object): expected
        for expected in case.expected_patterns
    }
    matched_keys: set[tuple[str, str, str]] = set()
    unexpected: list[str] = []
    for pattern in patterns:
        key = _pattern_key(pattern.kind, pattern.subject, pattern.object)
        expected = expected_by_key.get(key)
        if expected is None:
            unexpected.append(_pattern_label(pattern.kind, pattern.subject, pattern.object))
            continue
        evidence_ok = len(pattern.evidence) >= expected.min_evidence
        documents_ok = set(expected.required_document_ids) <= set(pattern.document_ids)
        if evidence_ok and documents_ok:
            matched_keys.add(key)
        else:
            unexpected.append(_pattern_label(pattern.kind, pattern.subject, pattern.object))
    matched = [
        _pattern_label(expected.kind, expected.subject, expected.object)
        for key, expected in expected_by_key.items()
        if key in matched_keys
    ]
    missing = [
        _pattern_label(expected.kind, expected.subject, expected.object)
        for key, expected in expected_by_key.items()
        if key not in matched_keys
    ]
    return PatternCaseResult(
        case_id=case.id,
        description=case.description,
        status="completed",
        expected_patterns=list(case.expected_patterns),
        matched_patterns=sorted(matched),
        missing_patterns=sorted(missing),
        unexpected_patterns=sorted(unexpected),
        pattern_count=len(patterns),
        evidence_count=sum(len(pattern.evidence) for pattern in patterns),
        patterns=patterns,
    )


def _aggregate_metrics(results: Sequence[PatternCaseResult]) -> PatternBenchmarkMetrics:
    ordered = sorted(results, key=lambda result: result.case_id)
    completed = [result for result in ordered if result.status == "completed"]
    failed = [result for result in ordered if result.status == "failed"]
    expected_total = sum(len(result.expected_patterns) for result in ordered)
    matched_total = sum(len(result.matched_patterns) for result in ordered)
    actual_total = sum(result.pattern_count for result in ordered)
    unexpected_total = sum(len(result.unexpected_patterns) for result in ordered)
    passed_cases = sum(
        1 for result in completed if not result.missing_patterns and not result.unexpected_patterns
    )
    patterns_with_evidence = sum(
        1 for result in ordered for pattern in result.patterns if pattern.evidence
    )
    recall = matched_total / expected_total if expected_total else None
    precision = (
        matched_total / actual_total if actual_total else (1.0 if expected_total == 0 else 0.0)
    )
    evidence_coverage = patterns_with_evidence / actual_total if actual_total else None
    return PatternBenchmarkMetrics(
        total_cases=len(ordered),
        completed_cases=len(completed),
        failed_cases=len(failed),
        passed_cases=passed_cases,
        expected_total=expected_total,
        matched_total=matched_total,
        actual_total=actual_total,
        unexpected_total=unexpected_total,
        recall=recall,
        precision=precision,
        evidence_coverage=evidence_coverage,
    )


def _reproducibility_hash(
    *,
    results: Sequence[PatternCaseResult],
    metrics: PatternBenchmarkMetrics,
    case_definitions: dict[str, PatternBenchmarkCase],
) -> str:
    payload = {
        "schema_version": PATTERN_EVAL_SCHEMA_VERSION,
        "methodology_version": PATTERN_EVAL_METHODOLOGY_VERSION,
        "metrics": metrics.model_dump(mode="json"),
        "cases": [
            result.model_dump(mode="json")
            for result in sorted(results, key=lambda item: item.case_id)
        ],
        "case_definitions": {
            case_id: definition.model_dump(mode="json")
            for case_id, definition in sorted(case_definitions.items())
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_pattern_benchmark(
    *,
    case_ids: list[str] | tuple[str, ...] | None = None,
    max_patterns: int = 50,
) -> PatternBenchmarkReport:
    """Run optional offline pattern-detector benchmark cases."""
    cases = select_pattern_cases(case_ids)
    results: list[PatternCaseResult] = []
    for case in cases:
        try:
            results.append(_evaluate_case(case, max_patterns=max_patterns))
        except Exception as exc:
            results.append(
                PatternCaseResult(
                    case_id=case.id,
                    description=case.description,
                    status="failed",
                    error=str(exc),
                    expected_patterns=list(case.expected_patterns),
                    missing_patterns=[
                        _pattern_label(expected.kind, expected.subject, expected.object)
                        for expected in case.expected_patterns
                    ],
                )
            )
    ordered_results = sorted(results, key=lambda item: item.case_id)
    metrics = _aggregate_metrics(ordered_results)
    case_definitions = {case.id: case for case in cases}
    reproducibility_hash = _reproducibility_hash(
        results=ordered_results,
        metrics=metrics,
        case_definitions=case_definitions,
    )
    return PatternBenchmarkReport(
        generated_at=utcnow().isoformat(),
        package_version=__version__,
        metrics=metrics,
        cases=ordered_results,
        case_definitions=case_definitions,
        reproducibility_hash=reproducibility_hash,
    )


def _md_cell(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_pattern_benchmark_markdown(report: PatternBenchmarkReport) -> str:
    metrics = report.metrics
    lines: list[str] = [
        "# Synapse Pattern Detector Benchmark Report",
        "",
        f"- Schema: `{report.schema_version}`",
        f"- Methodology: `{report.methodology_version}`",
        f"- Generated at: {report.generated_at}",
        f"- Package version: `{report.package_version}`",
        f"- Reproducibility hash: `{report.reproducibility_hash}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Cases passed / completed / total | {metrics.passed_cases} / "
        f"{metrics.completed_cases} / {metrics.total_cases} |",
        f"| Expected / matched / actual patterns | {metrics.expected_total} / "
        f"{metrics.matched_total} / {metrics.actual_total} |",
        f"| Unexpected patterns | {metrics.unexpected_total} |",
        f"| Recall | {_fmt(metrics.recall)} |",
        f"| Precision | {_fmt(metrics.precision)} |",
        f"| Evidence coverage | {_fmt(metrics.evidence_coverage)} |",
        "",
        "## Per-Case Results",
        "",
        "| Case | Status | Expected | Matched | Missing | Unexpected | Evidence |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for case in report.cases:
        lines.append(
            f"| {_md_cell(case.case_id)} | {case.status} | "
            f"{len(case.expected_patterns)} | {len(case.matched_patterns)} | "
            f"{_md_cell(', '.join(case.missing_patterns)) or '-'} | "
            f"{len(case.unexpected_patterns)} | {case.evidence_count} |"
        )
    lines.extend(["", "## Case Details", ""])
    for case in report.cases:
        lines.extend(
            [
                f"### {case.case_id}",
                "",
                case.description,
                "",
                f"- Status: {case.status}",
                f"- Error: {case.error}",
                f"- Matched: {', '.join(case.matched_patterns) or 'none'}",
                f"- Missing: {', '.join(case.missing_patterns) or 'none'}",
                f"- Unexpected: {', '.join(case.unexpected_patterns) or 'none'}",
                "",
                "| Kind | Score | Title | Documents | Evidence |",
                "|---|---:|---|---|---:|",
            ]
        )
        for pattern in case.patterns:
            lines.append(
                f"| {pattern.kind} | {pattern.score:.4f} | "
                f"{_md_cell(pattern.title)} | "
                f"{', '.join(str(doc_id) for doc_id in pattern.document_ids)} | "
                f"{len(pattern.evidence)} |"
            )
        lines.append("")
    lines.extend(["## Case Definitions", ""])
    for case_id, definition in sorted(report.case_definitions.items()):
        lines.append(f"- **{case_id}**: {definition.description}")
    lines.append("")
    return "\n".join(lines)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    try:
        temp_path.write_text(text, encoding="utf-8")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def write_pattern_benchmark_report(
    report: PatternBenchmarkReport,
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    json_path = output_dir / "pattern_evaluation_report.json"
    markdown_path = output_dir / "pattern_evaluation_report.md"
    json_text = (
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False)
        + "\n"
    )
    markdown = render_pattern_benchmark_markdown(report)
    _atomic_write_text(json_path, json_text)
    _atomic_write_text(markdown_path, markdown)
    return json_path, markdown_path
