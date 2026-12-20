"""CLI tests for `synapse eval` (marked eval)."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_evaluation import _DynamicCompletion, _factory, _Tracker
from typer.testing import CliRunner

from synapse.cli import app
from synapse.config import get_settings
from synapse.eval.metrics import EvaluationReport
from synapse.pipeline import runner as runner_module

pytestmark = pytest.mark.eval

cli_runner = CliRunner()


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("SYNAPSE_DB__URL", f"sqlite:///{tmp_path / 'eval_cli.db'}")
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def _patch_clients(
    monkeypatch: pytest.MonkeyPatch,
    completion: _DynamicCompletion,
    tracker: _Tracker,
) -> None:
    monkeypatch.setattr(
        runner_module,
        "build_pipeline_clients",
        _factory(completion, tracker),
    )


def test_eval_cli_writes_report_and_reuses_cache(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completion = _DynamicCompletion()
    tracker = _Tracker()
    _patch_clients(monkeypatch, completion, tracker)
    output_dir = cli_env / "evaluation"
    args = [
        "eval",
        "--output-dir",
        str(output_dir),
        "--k",
        "5",
        "--max-llm-calls",
        "10",
    ]

    result = cli_runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    assert "Evaluation: 3/3 cases completed" in result.output
    assert "Recovery@5: 1.0" in result.output
    assert "Citation validity: 1.0" in result.output
    assert "Novelty FP rate: 0.0" in result.output
    assert "Evaluation JSON:" in result.output
    assert "Evaluation Markdown:" in result.output
    assert tracker.client_builds == 3
    assert len(completion.calls) == 9
    json_path = output_dir / "evaluation_report.json"
    markdown_path = output_dir / "evaluation_report.md"
    assert json_path.exists()
    assert markdown_path.exists()
    report = EvaluationReport.model_validate_json(json_path.read_text())
    assert report.metrics.completed_cases == 3
    assert report.metrics.recovery_at_k == pytest.approx(1.0)
    assert report.metrics.novelty_false_positive_rate == pytest.approx(0.0)
    hash_before = report.reproducibility_hash
    json_before = json_path.read_bytes()

    cached = cli_runner.invoke(app, args)

    assert cached.exit_code == 0, cached.output
    assert "3 cached" in cached.output
    assert tracker.client_builds == 3
    assert len(completion.calls) == 9
    cached_report = EvaluationReport.model_validate_json(json_path.read_text())
    assert cached_report.reproducibility_hash == hash_before
    assert all(case.cached for case in cached_report.cases)
    assert cached_report.metrics.evaluation_incremental_cost_usd == pytest.approx(0.0)
    assert json_path.read_bytes() != json_before  # generated_at/cached flags changed


def test_eval_cli_case_filter_and_failure_exit_code(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completion = _DynamicCompletion(fail_keyword="magnesium")
    tracker = _Tracker()
    _patch_clients(monkeypatch, completion, tracker)
    output_dir = cli_env / "evaluation"

    failed = cli_runner.invoke(app, ["eval", "--output-dir", str(output_dir), "--k", "5"])

    assert failed.exit_code == 1
    assert "2/3 cases completed" in failed.output
    assert (output_dir / "evaluation_report.json").exists()
    report = EvaluationReport.model_validate_json(
        (output_dir / "evaluation_report.json").read_text()
    )
    assert report.metrics.failed_cases == 1
    assert report.metrics.completed_cases == 2

    single = cli_runner.invoke(
        app,
        [
            "eval",
            "--output-dir",
            str(cli_env / "single"),
            "--k",
            "5",
            "--case",
            "fish_oil_raynaud_1986",
        ],
    )
    assert single.exit_code == 0, single.output
    single_report = EvaluationReport.model_validate_json(
        (cli_env / "single" / "evaluation_report.json").read_text()
    )
    assert [case.case_id for case in single_report.cases] == ["fish_oil_raynaud_1986"]
    assert single_report.metrics.completed_cases == 1
