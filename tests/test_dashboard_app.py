"""Streamlit AppTest acceptance tests for the dashboard."""

from __future__ import annotations

import ast
import threading
import time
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


def _run_until(at: AppTest, predicate: Any, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)
        at.run()
    assert predicate()


def test_dashboard_renders_completed_dossier_from_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_fakes: Any
) -> None:
    run_id, _ = _seed_completed(tmp_path, monkeypatch, pipeline_fakes, before_year=1986)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert at.selectbox(key="run_selector").value == run_id
    assert "completed" in at.selectbox(key="run_selector").format_func(run_id).lower()
    assert "dossier" in at.selectbox(key="run_selector").format_func(run_id).lower()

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
        "Domain profile: `biomedical`",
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
    _run_until(
        at,
        lambda: any(success.value == "Reused cached completed run." for success in at.success),
    )

    assert not at.exception
    assert [success.value for success in at.success] == ["Reused cached completed run."]
    assert not at.error
    assert at.selectbox(key="run_selector").value == run_id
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
    _run_until(
        at,
        lambda: any(
            success.value == "Run completed and dossier generated." for success in at.success
        ),
    )

    assert not at.exception
    assert [success.value for success in at.success] == ["Run completed and dossier generated."]
    assert not at.error
    assert len(fakes.completion.calls) == 3
    assert fakes.tracker.client_builds == 1
    assert at.selectbox(key="run_selector").value
    assert "101/201 pathway through MESH:D013931 may be causal." in _markdown_text(at)
    assert "Paper 101" in _dataframe_text(at)


def test_dashboard_year_cutoff_input_is_editable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_env(tmp_path, monkeypatch)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    year = at.number_input(key="new_before_year")
    assert year.value == 1986
    assert year.disabled is False

    at.checkbox(key="new_use_before_year").check().run()

    assert not at.exception
    year = at.number_input(key="new_before_year")
    assert year.disabled is False
    assert year.value == 1986


def test_dashboard_can_stop_background_pipeline_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_fakes: Any
) -> None:
    _configure_env(tmp_path, monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    blocked = False

    def before_call(kwargs: dict[str, object]) -> None:
        nonlocal blocked
        if not blocked:
            blocked = True
            entered.set()
            assert release.wait(timeout=5)

    fakes = pipeline_fakes(before_completion_call=before_call)
    monkeypatch.setattr(runner_module, "build_pipeline_clients", fakes.factory)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    at.text_input(key="new_entity_a").input("fish oil")
    at.text_input(key="new_entity_c").input("raynaud")
    submit = next(button for button in at.button if button.label == "Run pipeline")
    submit.click().run()
    try:
        assert entered.wait(timeout=5)
        _run_until(at, lambda: any(button.label == "Stop pipeline" for button in at.button))
        assert "Live progress log" in _markdown_text(at)
        assert len(at.progress) >= 1

        stop = next(button for button in at.button if button.label == "Stop pipeline")
        stop.click().run()

        assert not at.exception
        assert "Stopping pipeline gracefully" in _info_text(at)
    finally:
        release.set()

    _run_until(
        at,
        lambda: any("Run cancelled gracefully" in warning.value for warning in at.warning),
    )

    assert not at.exception
    assert not at.error
    assert any(button.label == "Run pipeline" for button in at.button)
    selected_id = at.selectbox(key="run_selector").value
    assert "cancelled" in at.selectbox(key="run_selector").format_func(selected_id).lower()
    frames = _dataframe_text(at)
    assert "synthesis" in frames
    assert "cancelled" in frames


def test_dashboard_runs_seed_paper_mode_from_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_fakes: Any
) -> None:
    _configure_env(tmp_path, monkeypatch)
    fakes = pipeline_fakes()
    monkeypatch.setattr(runner_module, "build_pipeline_clients", fakes.factory)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.text_area) == 0

    at.selectbox(key="new_retrieval_mode").select("seed_papers").run()
    assert not at.exception
    assert len(at.text_area) == 2
    at.text_area(key="new_seed_a").input("PMID:101")
    at.text_area(key="new_seed_c").input("201")
    submit = next(button for button in at.button if button.label == "Run pipeline")
    submit.click().run()
    _run_until(
        at,
        lambda: any(
            success.value == "Run completed and dossier generated." for success in at.success
        ),
    )

    assert not at.exception
    assert not at.error
    assert [success.value for success in at.success] == ["Run completed and dossier generated."]
    assert at.selectbox(key="run_selector").value
    assert "seed_papers" in at.selectbox(key="run_selector").format_func(
        at.selectbox(key="run_selector").value
    )
    frames = _dataframe_text(at)
    assert "Retrieval provenance" in _markdown_text(at)
    assert "pmid:101" in frames
    assert "pmid:201" in frames
    assert "included" in frames
    assert "101" in frames


def test_dashboard_shows_live_stage_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_fakes: Any
) -> None:
    _configure_env(tmp_path, monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    blocked = False

    def before_call(kwargs: dict[str, object]) -> None:
        nonlocal blocked
        if not blocked:
            blocked = True
            entered.set()
            assert release.wait(timeout=5)

    fakes = pipeline_fakes(before_completion_call=before_call)
    monkeypatch.setattr(runner_module, "build_pipeline_clients", fakes.factory)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    at.text_input(key="new_entity_a").input("fish oil")
    at.text_input(key="new_entity_c").input("raynaud")
    submit = next(button for button in at.button if button.label == "Run pipeline")
    submit.click().run()
    try:
        assert entered.wait(timeout=5)
        _run_until(
            at,
            lambda: (
                "✅ Retrieval" in _markdown_text(at)
                and "✅ Entity extraction" in _markdown_text(at)
                and "✅ Bridge scoring" in _markdown_text(at)
                and "⏳ Grounded synthesis" in _markdown_text(at)
                and "Live progress log" in _markdown_text(at)
            ),
        )
        marks = _markdown_text(at)
        assert not at.exception
        assert "✅ Retrieval" in marks
        assert "✅ Entity extraction" in marks
        assert "✅ Bridge scoring" in marks
        assert "⏳ Grounded synthesis" in marks
        assert "Live progress log" in marks
        assert "Retrieval completed" in _dataframe_text(at)
        assert len(at.progress) >= 1
    finally:
        release.set()

    _run_until(
        at,
        lambda: any(
            success.value == "Run completed and dossier generated." for success in at.success
        ),
    )
    assert not at.exception


def test_dashboard_shows_failed_run_status_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_fakes: Any
) -> None:
    run_id = _seed_failed(tmp_path, monkeypatch, pipeline_fakes)

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert at.selectbox(key="run_selector").value == run_id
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
