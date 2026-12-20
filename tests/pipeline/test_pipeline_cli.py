"""CLI integration tests for `synapse run`."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_runner import _FakeCompletion, _make_factory, _Tracker
from typer.testing import CliRunner

from synapse.cli import app
from synapse.config import get_settings
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.repositories import RunRepository
from synapse.pipeline import runner as runner_module

cli_runner = CliRunner()


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("SYNAPSE_DB__URL", f"sqlite:///{tmp_path / 'cli.db'}")
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def _patch_clients(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    completion: _FakeCompletion,
    tracker: _Tracker,
) -> None:
    monkeypatch.setattr(
        runner_module,
        "build_pipeline_clients",
        _make_factory(completion, tracker),
    )


def _run_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "run",
        "--a",
        "fish oil",
        "--c",
        "raynaud",
        "--before-year",
        "1986",
        "--citation-check-limit",
        "0",
        "--max-llm-calls",
        "10",
        "--output-dir",
        str(tmp_path / "reports"),
        *extra,
    ]


def test_run_cli_full_and_cached_rerun(cli_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)

    result = cli_runner.invoke(app, _run_args(cli_env))

    assert result.exit_code == 0, result.output
    assert "Run " in result.output
    assert "completed" in result.output
    assert "Fish oil may improve Raynaud disease" in result.output
    assert "Confidence:" in result.output
    assert "JSON dossier:" in result.output
    assert "Markdown dossier:" in result.output
    assert tracker.client_builds == 1
    assert len(completion.calls) == 3

    engine = create_db_engine(f"sqlite:///{cli_env / 'cli.db'}")
    try:
        with session_scope(engine) as session:
            runs = RunRepository(session).list_runs()
            assert len(runs) == 1
            run_id = runs[0].id
            assert runs[0].status.value == "completed"
    finally:
        engine.dispose()
    json_path = cli_env / "reports" / run_id / "dossier.json"
    markdown_path = cli_env / "reports" / run_id / "dossier.md"
    assert json_path.exists()
    assert markdown_path.exists()
    json_bytes = json_path.read_bytes()
    markdown_bytes = markdown_path.read_bytes()

    cached = cli_runner.invoke(app, _run_args(cli_env))

    assert cached.exit_code == 0, cached.output
    assert "reused cached" in cached.output
    assert json_path.read_bytes() == json_bytes
    assert markdown_path.read_bytes() == markdown_bytes
    assert tracker.client_builds == 1
    assert len(completion.calls) == 3

    explicit_json = cli_env / "explicit" / "out.json"
    explicit_md = cli_env / "explicit" / "out.md"
    copied = cli_runner.invoke(
        app,
        _run_args(
            cli_env,
            "--json-out",
            str(explicit_json),
            "--markdown-out",
            str(explicit_md),
        ),
    )
    assert copied.exit_code == 0, copied.output
    assert explicit_json.read_bytes() == json_bytes
    assert explicit_md.read_bytes() == markdown_bytes
    assert f"JSON output: {explicit_json}" in copied.output
    assert f"Markdown output: {explicit_md}" in copied.output


def test_run_cli_failure_exit_code_and_resume(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completion = _FakeCompletion()
    completion.fail_once_formats.add(
        __import__("synapse.core.synthesis", fromlist=["SynthesisOutput"]).SynthesisOutput
    )
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)

    failed = cli_runner.invoke(app, _run_args(cli_env))

    assert failed.exit_code == 1
    assert "Pipeline failed at stage synthesis" in failed.output
    assert "Resume with: synapse run --resume" in failed.output
    engine = create_db_engine(f"sqlite:///{cli_env / 'cli.db'}")
    try:
        with session_scope(engine) as session:
            runs = RunRepository(session).list_runs()
            assert len(runs) == 1
            failed_run_id = runs[0].id
            assert runs[0].status.value == "failed"
    finally:
        engine.dispose()
    search_calls = tracker.pubmed_search_calls
    pubtator_calls = tracker.pubtator_calls
    assert not (cli_env / "reports" / failed_run_id / "dossier.json").exists()

    resumed = cli_runner.invoke(
        app,
        [
            "run",
            "--resume",
            failed_run_id,
            "--output-dir",
            str(cli_env / "reports"),
        ],
    )

    assert resumed.exit_code == 0, resumed.output
    assert "completed (resumed)" in resumed.output
    assert tracker.pubmed_search_calls == search_calls
    assert tracker.pubtator_calls == pubtator_calls
    assert (cli_env / "reports" / failed_run_id / "dossier.json").exists()
    with session_scope(engine) as session:
        run = RunRepository(session).get(failed_run_id)
        assert run is not None
        assert run.status.value == "completed"


def test_run_cli_budget_failure_resume_with_higher_budget(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)
    args = [
        "run",
        "--a",
        "fish oil",
        "--c",
        "raynaud",
        "--before-year",
        "1986",
        "--citation-check-limit",
        "0",
        "--max-llm-calls",
        "1",
        "--output-dir",
        str(cli_env / "reports"),
    ]

    failed = cli_runner.invoke(app, args)

    assert failed.exit_code == 1
    assert "budget" in failed.output.lower()
    engine = create_db_engine(f"sqlite:///{cli_env / 'cli.db'}")
    try:
        with session_scope(engine) as session:
            run = RunRepository(session).list_runs()[0]
            run_id = run.id
            assert run.status.value == "failed"
    finally:
        engine.dispose()

    resumed = cli_runner.invoke(
        app,
        [
            "run",
            "--resume",
            run_id,
            "--max-llm-calls",
            "10",
            "--output-dir",
            str(cli_env / "reports"),
        ],
    )

    assert resumed.exit_code == 0, resumed.output
    assert "completed (resumed)" in resumed.output
    assert (cli_env / "reports" / run_id / "dossier.json").exists()


def test_run_cli_requires_entities_or_resume(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)

    result = cli_runner.invoke(app, ["run"])

    assert result.exit_code == 1
    assert "--a and --c are required" in result.output
    assert tracker.client_builds == 0
