"""Deterministic JSON and Markdown renderers for evaluation reports."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from synapse.eval.metrics import EvaluationReport


def _md_cell(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_evaluation_markdown(report: EvaluationReport) -> str:
    metrics = report.metrics
    lines: list[str] = [
        "# Synapse Evaluation Report",
        "",
        f"- Schema: `{report.schema_version}`",
        f"- Methodology: `{report.methodology_version}`",
        f"- Generated at: {report.generated_at}",
        f"- Package version: `{report.package_version}`",
        f"- Git commit: `{report.git_commit or 'unknown'}`",
        f"- Top-K: {report.k}",
        f"- Reproducibility hash: `{report.reproducibility_hash}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Cases completed / total | {metrics.completed_cases} / {metrics.total_cases} |",
        f"| Case success rate | {_fmt(metrics.case_success_rate)} |",
        f"| Recovery@{report.k} | {_fmt(metrics.recovery_at_k)} |",
        f"| Mean concept recall@{report.k} | {_fmt(metrics.mean_concept_recall_at_k)} |",
        f"| Mean first hit rank | {_fmt(metrics.mean_first_hit_rank)} |",
        f"| Citation validity | {_fmt(metrics.citation_validity)} "
        f"({metrics.citation_valid_count}/{metrics.citations_checked}) |",
        f"| Citation traceability rate | {_fmt(metrics.traceability_rate)} |",
        f"| Novelty false-positive rate | {_fmt(metrics.novelty_false_positive_rate)} |",
        f"| Total cost (USD) | {metrics.total_cost_usd:.6f} |",
        f"| Mean cost per completed case (USD) | "
        f"{_fmt(metrics.mean_cost_per_completed_case_usd, 6)} |",
        f"| Evaluation incremental cost (USD) | {metrics.evaluation_incremental_cost_usd:.6f} |",
        f"| Total LLM calls | {metrics.total_llm_calls} |",
        f"| Total tokens (input / output) | "
        f"{metrics.total_input_tokens} / {metrics.total_output_tokens} |",
        "",
        "## Per-Case Results",
        "",
        "| Case | Positive | Status | Cached | Recovery@K | First hit | Concept recall | "
        "Novelty status | Novelty FP | Citation validity | Cost USD | Hypothesis |",
        "|---|---|---|---|---|---:|---:|---|---:|---:|---:|---|",
    ]
    for case in report.cases:
        lines.append(
            f"| {_md_cell(case.case_id)} | {case.positive} | {case.status} | "
            f"{case.cached} | {case.recovery_at_k} | {case.first_hit_rank} | "
            f"{_fmt(case.concept_recall_at_k)} | {_md_cell(case.novelty_status)} | "
            f"{case.novelty_false_positive} | {_fmt(case.citation_validity)} | "
            f"{case.run_cost_usd:.6f} | {_md_cell(case.hypothesis)} |"
        )
    lines.extend(["", "## Case Details", ""])
    for case in report.cases:
        lines.extend(
            [
                f"### {case.case_id}",
                "",
                f"- Entity A: {case.entity_a}",
                f"- Entity C: {case.entity_c}",
                f"- Before year: {case.before_year}",
                f"- Status: {case.status}",
                f"- Run ID: `{case.run_id}`",
                f"- Config hash: `{case.config_hash}`",
                f"- Cached / resumed: {case.cached} / {case.resumed}",
                f"- Error: {case.error}",
                f"- Recovery@{report.k}: {case.recovery_at_k}; first hit rank: "
                f"{case.first_hit_rank}; concept recall: {_fmt(case.concept_recall_at_k)}",
                f"- Golden concepts in corpus: "
                f"{', '.join(case.golden_concepts_in_corpus) or 'none'}",
                f"- Unmatched golden concepts: "
                f"{', '.join(case.unmatched_golden_concepts) or 'none'}",
                f"- Novelty status/score: {case.novelty_status} / "
                f"{_fmt(case.novelty_score)}; confidence score: "
                f"{_fmt(case.confidence_score)}; novelty false positive: "
                f"{case.novelty_false_positive}",
                f"- Direct co-occurrence: {case.disjointness.get('direct_cooccurrence_count')}; "
                f"direct ratio: {_fmt(case.disjointness.get('direct_ratio'))}; "
                f"disjointness status: {case.disjointness.get('status')}",
                f"- Citations: {case.citation_valid_count}/{case.citations_checked} valid; "
                f"traceable: {case.citations_traceable}; invalid PMIDs: "
                f"{', '.join(case.invalid_pmids) or 'none'}",
                f"- Verification: {case.verification}",
                f"- Cost USD (run / incremental): {case.run_cost_usd:.6f} / "
                f"{case.incremental_cost_usd:.6f}; LLM calls: {case.llm_calls}; "
                f"tokens: {case.input_tokens}/{case.output_tokens}",
                f"- Dossier JSON: {case.dossier_json_path}",
                f"- Dossier Markdown: {case.dossier_markdown_path}",
                "",
                "Top bridges:",
                "",
                "| Rank | Entity ID | Name | Score | Matched golden concepts |",
                "|---:|---|---|---:|---|",
            ]
        )
        for bridge in case.top_bridges:
            lines.append(
                f"| {bridge.rank} | `{_md_cell(bridge.entity_id)}` | "
                f"{_md_cell(bridge.name)} | {bridge.score:.4g} | "
                f"{_md_cell(', '.join(bridge.matched_concepts))} |"
            )
        lines.append("")
    lines.extend(["## Metric Definitions", ""])
    for name, definition in sorted(report.definitions.items()):
        lines.append(f"- **{name}**: {definition}")
    lines.extend(["", "## Provenance", ""])
    lines.append("```json")
    lines.append(json.dumps(report.provenance, indent=2, sort_keys=True))
    lines.append("```")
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


def write_evaluation_report(report: EvaluationReport, output_dir: Path) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    json_path = output_dir / "evaluation_report.json"
    markdown_path = output_dir / "evaluation_report.md"
    json_text = (
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False)
        + "\n"
    )
    markdown = render_evaluation_markdown(report)
    _atomic_write_text(json_path, json_text)
    _atomic_write_text(markdown_path, markdown)
    return json_path, markdown_path
