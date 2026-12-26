"""Tests for optional local pattern-detector benchmark cases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from synapse.cli import app
from synapse.eval.pattern_cases import (
    PATTERN_CASES,
    get_pattern_case,
    list_pattern_cases,
    render_pattern_benchmark_markdown,
    run_pattern_benchmark,
    select_pattern_cases,
    write_pattern_benchmark_report,
)

cli_runner = CliRunner()


def test_pattern_case_registry_covers_all_pattern_kinds() -> None:
    assert set(PATTERN_CASES) == {
        "contradiction_coolant_stability",
        "gap_pump_thermal_runaway",
        "transfer_pump_thermal_runaway",
    }
    assert [case.id for case in list_pattern_cases()] == sorted(PATTERN_CASES)
    kinds = {expected.kind for case in list_pattern_cases() for expected in case.expected_patterns}
    assert kinds == {"contradiction", "gap", "cross_domain_transfer"}
    assert get_pattern_case("gap_pump_thermal_runaway").expected_patterns[0].kind == "gap"
    with pytest.raises(LookupError):
        get_pattern_case("missing")
    selected = select_pattern_cases(
        ["transfer_pump_thermal_runaway", "contradiction_coolant_stability"]
    )
    assert [case.id for case in selected] == [
        "contradiction_coolant_stability",
        "transfer_pump_thermal_runaway",
    ]
    with pytest.raises(LookupError):
        select_pattern_cases(["missing"])


def test_run_pattern_benchmark_matches_expected_patterns_with_evidence() -> None:
    report = run_pattern_benchmark()

    assert report.schema_version == "pattern-eval-v1"
    assert report.methodology_version == "pattern-eval-v1"
    assert len(report.reproducibility_hash) == 64
    metrics = report.metrics
    assert metrics.total_cases == 3
    assert metrics.completed_cases == 3
    assert metrics.failed_cases == 0
    assert metrics.passed_cases == 3
    assert metrics.expected_total == 3
    assert metrics.matched_total == 3
    assert metrics.actual_total == 3
    assert metrics.unexpected_total == 0
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.evidence_coverage == pytest.approx(1.0)

    by_id = {case.case_id: case for case in report.cases}
    contradiction = by_id["contradiction_coolant_stability"]
    assert contradiction.matched_patterns == ["contradiction:Coolant Flow->Thermal Stability"]
    assert contradiction.missing_patterns == []
    assert contradiction.unexpected_patterns == []
    assert contradiction.patterns[0].document_ids == [1, 2]
    assert len(contradiction.patterns[0].evidence) >= 2

    gap = by_id["gap_pump_thermal_runaway"]
    assert gap.matched_patterns == ["gap:Pump->Thermal Runaway"]
    assert gap.patterns[0].document_ids == [1]
    assert len(gap.patterns[0].evidence) >= 2

    transfer = by_id["transfer_pump_thermal_runaway"]
    assert transfer.matched_patterns == ["cross_domain_transfer:Pump->Thermal Runaway"]
    assert transfer.patterns[0].document_ids == [1, 2]
    assert transfer.patterns[0].metadata["bridge_concept"] == "Coolant Flow"

    repeated = run_pattern_benchmark()
    assert repeated.reproducibility_hash == report.reproducibility_hash
    assert [case.model_dump() for case in repeated.cases] == [
        case.model_dump() for case in report.cases
    ]


def test_pattern_benchmark_report_rendering_and_writing(tmp_path: Path) -> None:
    report = run_pattern_benchmark(case_ids=["gap_pump_thermal_runaway"])
    assert report.metrics.total_cases == 1
    assert report.metrics.matched_total == 1

    markdown = render_pattern_benchmark_markdown(report)
    assert "# Synapse Pattern Detector Benchmark Report" in markdown
    assert "| Recall | 1.000 |" in markdown
    assert "gap_pump_thermal_runaway" in markdown
    assert "| gap |" in markdown

    json_path, markdown_path = write_pattern_benchmark_report(report, tmp_path / "out")
    assert json_path == tmp_path / "out" / "pattern_evaluation_report.json"
    assert markdown_path == tmp_path / "out" / "pattern_evaluation_report.md"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "pattern-eval-v1"
    assert payload["metrics"]["matched_total"] == 1
    assert markdown_path.read_text(encoding="utf-8") == markdown


def test_cli_eval_patterns_runs_offline_benchmark(tmp_path: Path) -> None:
    result = cli_runner.invoke(
        app,
        ["eval", "--patterns", "--output-dir", str(tmp_path / "eval")],
    )

    assert result.exit_code == 0, result.output
    assert "Pattern evaluation: 3/3 cases passed" in result.output
    assert "Patterns matched: 3/3" in result.output
    assert (tmp_path / "eval" / "pattern_evaluation_report.json").is_file()
    assert (tmp_path / "eval" / "pattern_evaluation_report.md").is_file()
