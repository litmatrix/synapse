"""Streamlit AppTest acceptance tests for the dashboard."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from synapse.config import Settings, get_settings
from synapse.db.engine import create_db_engine
from synapse.db.migrations import run_migrations
from synapse.pipeline import runner as runner_module
from synapse.services import DashboardService, RunRequest

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"


def _configure_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("SYNAPSE_DB__URL", f"sqlite:///{tmp_path / 'dashboard_app.db'}")
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    get_settings.cache_clear()
    return get_settings()


def _service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fakes: Any) -> DashboardService:
    settings = _configure_env(tmp_path, monkeypatch)
    engine = create_db_engine(settings.db.url)
    run_migrations(settings.db.url)
    return DashboardService(engine=engine, settings=settings, clients_factory=fakes.factory)


def _seed_completed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_fakes: Any,
    *,
    before_year: int | None = None,
) -> tuple[str, Any]:
    fakes = pipeline_fakes()
    service = _service(tmp_path, monkeypatch, fakes)
    outcome = service.run_pipeline(
        RunRequest(entity_a="fish oil", entity_c="raynaud", before_year=before_year)
    )
    assert outcome.success is True
    assert outcome.run_id is not None
    return outcome.run_id, fakes


def _seed_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_fakes: Any,
) -> str:
    fakes = pipeline_fakes(fail_keyword="fish oil")
    service = _service(tmp_path, monkeypatch, fakes)
    outcome = service.run_pipeline(RunRequest(entity_a="fish oil", entity_c="raynaud"))
    assert outcome.success is False
    assert outcome.run_id is not None
    return outcome.run_id


def _markdown_text(at: AppTest) -> str:
    return "\n".join(element.value for element in at.markdown)


def _dataframe_text(at: AppTest) -> str:
    return "\n".join(frame.value.to_string() for frame in at.dataframe)


def _info_text(at: AppTest) -> str:
    return "\n".join(element.value for element in at.info)


def test_dashboard_renders_completed_dossier_from_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_fakes: Any
) -> None:
    run_id, _ = _seed_completed(tmp_path, monkeypatch, pipeline_fakes, before_year=1986)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert at.selectbox[0].value == run_id
    assert "completed" in at.selectbox[0].format_func(run_id).lower()
    assert "dossier" in at.selectbox[0].format_func(run_id).lower()

    marks = _markdown_text(at)
    for expected in (
        "101/201 pathway through MESH:D013931 may be causal.",
        "Both sides link through the bridge.",
        "Fish oil reduces the bridge entity.",
        "Bridge entity drives the disease endpoint.",
        "This study measured the bridge.",
        "Validate the proposed mechanistic chain.",
        "Protocol limitations",
        "Manifest keys:",
    ):
        assert expected in marks
    metrics = {(metric.label, metric.value) for metric in at.metric}
    assert ("Confidence", "85.0/100") in metrics
    assert ("Novelty", "90.0/100") in metrics
    assert ("Primary bridge", "Thromboxane") in metrics

    frames = _dataframe_text(at)
    for expected in (
        "MESH:D013931",
        "Thromboxane",
        "Mouse model",
        "Human endothelial cells",
        "Vehicle",
        "Bridge level",
        "No mediator or disease change",
        "Paper 101",
        "synthesis-v1",
        "critic-v1",
        "protocol-v1",
        "confidence-rubric-v1",
        "novelty-rubric-v1",
        "bridge-score-v1",
        "fake-model",
    ):
        assert expected in frames
    assert not at.exception


def test_dashboard_form_reuses_cached_completed_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_fakes: Any,
) -> None:
    run_id, fakes = _seed_completed(tmp_path, monkeypatch, pipeline_fakes)
    completion_calls = len(fakes.completion.calls)
    client_builds = fakes.tracker.client_builds

    def fail_factory(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("cached dashboard run must not build clients")

    monkeypatch.setattr(runner_module, "build_pipeline_clients", fail_factory)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    at.text_input(key="new_entity_a").input("fish oil")
    at.text_input(key="new_entity_c").input("raynaud")
    submit = next(button for button in at.button if button.label == "Run pipeline")
    submit.click().run()

    assert not at.exception
    assert [success.value for success in at.success] == ["Reused cached completed run."]
    assert not at.error
    assert at.selectbox[0].value == run_id
    assert "101/201 pathway through MESH:D013931 may be causal." in _markdown_text(at)
    assert len(fakes.completion.calls) == completion_calls
    assert fakes.tracker.client_builds == client_builds


def test_dashboard_runs_new_pipeline_from_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_fakes: Any
) -> None:
    _configure_env(tmp_path, monkeypatch)
    fakes = pipeline_fakes()
    monkeypatch.setattr(runner_module, "build_pipeline_clients", fakes.factory)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert "No completed dossier found" in _info_text(at)

    at.text_input(key="new_entity_a").input("fish oil")
    at.text_input(key="new_entity_c").input("raynaud")
    submit = next(button for button in at.button if button.label == "Run pipeline")
    submit.click().run()

    assert not at.exception
    assert [success.value for success in at.success] == ["Run completed and dossier generated."]
    assert not at.error
    assert len(fakes.completion.calls) == 3
    assert fakes.tracker.client_builds == 1
    assert at.selectbox[0].value
    assert "101/201 pathway through MESH:D013931 may be causal." in _markdown_text(at)
    assert "Paper 101" in _dataframe_text(at)


def test_dashboard_shows_failed_run_status_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_fakes: Any
) -> None:
    run_id = _seed_failed(tmp_path, monkeypatch, pipeline_fakes)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert at.selectbox[0].value == run_id
    assert any("provider down" in error.value for error in at.error)
    assert any("dossier" in info.value for info in at.info)
    frames = _dataframe_text(at)
    assert "synthesis" in frames
    assert "failed" in frames


def test_dashboard_empty_database_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_env(tmp_path, monkeypatch)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert not at.error
    assert "No completed dossier found" in _info_text(at)


def test_dashboard_app_imports_only_service_layer() -> None:
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    allowed_roots = {"streamlit", "synapse.services"}
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                continue
            assert node.module is not None
            imported.append(node.module)

    assert imported
    for module in imported:
        root = "synapse.services" if module.startswith("synapse.services") else module.split(".")[0]
        if module.startswith("synapse.services"):
            assert module.startswith("synapse.services")
        else:
            assert root in allowed_roots, f"unexpected dashboard import: {module}"
    forbidden = ("synapse.db", "synapse.pipeline", "synapse.core", "sqlalchemy", "litellm")
    assert not any(module.startswith(forbidden) for module in imported)
