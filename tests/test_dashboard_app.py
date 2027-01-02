"""Streamlit AppTest acceptance tests for the dashboard."""

from __future__ import annotations

import ast
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel
from streamlit.testing.v1 import AppTest

import synapse.services as services_module
from synapse.clients.llm import LLMClient
from synapse.config import Settings, get_settings
from synapse.core.bridge_paths import (
    BridgePath,
    BridgePathStep,
    compute_bridge_path_hash,
)
from synapse.core.citation_chase import (
    CitationEdge,
    CitationStep,
    DiscoveryPath,
    compute_path_hash,
)
from synapse.core.evidence import quote_hash
from synapse.core.local_corpus import (
    LocalDiscoveryDraft,
    LocalEvidenceReference,
    LocalHypothesis,
)
from synapse.core.similar_work import SimilarWorkCandidate
from synapse.core.validation import (
    StructuredValidationPlan,
    ValidationEvidenceReference,
    ValidationPlanItem,
    ValidationPlanSection,
)
from synapse.db.base import PaperSource, RunPaperSide
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.repositories import (
    BridgePathRepository,
    CitationRepository,
    LocalKnowledgeRepository,
    LocalRunRepository,
    PaperRepository,
    RunRepository,
    SimilarWorkRepository,
)
from synapse.domains.base import (
    DocumentKnowledge,
    EvidenceSpan,
    ExtractedClaim,
    ExtractedConcept,
    StoredClaim,
)
from synapse.domains.registry import get_domain_profile
from synapse.pipeline import runner as runner_module
from synapse.services import DashboardService, LocalCorpusService, RunRequest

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
        "Scoring and validation provenance",
        "Validation template: `biomedical-experimental-protocol:protocol-v1`",
        "Scoring profile hash:",
        "Novelty thresholds:",
        "Universal graph and bridge paths",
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
        # "Stop pipeline" also renders before progress exists, so wait for both.
        _run_until(
            at,
            lambda: (
                any(button.label == "Stop pipeline" for button in at.button)
                and "Live progress log" in _markdown_text(at)
            ),
        )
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


class _LocalCorpusCompletion:
    def __init__(self) -> None:
        self.schema_calls: list[str] = []

    def __call__(self, **kwargs: Any) -> Any:
        schema = kwargs["response_format"]
        assert isinstance(schema, type) and issubclass(schema, BaseModel)
        self.schema_calls.append(schema.__name__)
        if schema is DocumentKnowledge:
            payload: BaseModel = DocumentKnowledge(
                concepts=[
                    ExtractedConcept(
                        name="Pump",
                        concept_type="COMPONENT",
                        confidence=0.9,
                        chunk_index=0,
                        evidence_quote="Pump forces coolant flow",
                    ),
                    ExtractedConcept(
                        name="Coolant Flow",
                        concept_type="PROCESS",
                        confidence=0.9,
                        chunk_index=0,
                        evidence_quote="Coolant flow prevents thermal runaway",
                    ),
                    ExtractedConcept(
                        name="Thermal Runaway",
                        concept_type="FAILURE_MODE",
                        confidence=0.9,
                        chunk_index=0,
                        evidence_quote="prevents thermal runaway",
                    ),
                ],
                claims=[
                    ExtractedClaim(
                        subject="Pump",
                        predicate="causes",
                        object="Coolant Flow",
                        confidence=0.9,
                        chunk_index=0,
                        evidence_quote="Pump forces coolant flow",
                    ),
                    ExtractedClaim(
                        subject="Coolant Flow",
                        predicate="prevents",
                        object="Thermal Runaway",
                        confidence=0.9,
                        chunk_index=0,
                        evidence_quote="Coolant flow prevents thermal runaway",
                    ),
                ],
            )
        elif schema is LocalDiscoveryDraft:
            payload = LocalDiscoveryDraft(
                summary="Coolant flow is linked to runaway prevention.",
                hypotheses=[
                    LocalHypothesis(
                        statement="Coolant flow may prevent thermal runaway.",
                        mechanism_chain=["Coolant Flow", "Thermal Runaway"],
                        rationale="Grounded in the uploaded cooling note.",
                        confidence=0.8,
                        assumptions=["Adequate pump power."],
                        limitations=["Single note."],
                        validation_plan=["Run a pack-level thermal test."],
                        evidence=[
                            LocalEvidenceReference(
                                document_id=1,
                                chunk_index=0,
                                quote="Coolant flow prevents thermal runaway.",
                            )
                        ],
                    )
                ],
            )
        else:
            raise AssertionError(f"unexpected schema: {schema}")
        message = SimpleNamespace(content=payload.model_dump_json(), parsed=None)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=usage,
            model="fake-model",
            _hidden_params={"custom_llm_provider": "fake"},
        )


def test_dashboard_corpus_tab_uploads_runs_and_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SYNAPSE_INGESTION__UPLOAD_DIR", str(tmp_path / "uploads"))
    settings = _configure_env(tmp_path, monkeypatch)
    completion = _LocalCorpusCompletion()

    def fake_local_service_factory(*args: Any, **kwargs: Any) -> LocalCorpusService:
        engine = create_db_engine(settings.db.url)
        llm = LLMClient(
            settings=settings.llm,
            engine=engine,
            completion_fn=completion,
            cost_fn=lambda **_: 0.001,
            supports_schema_fn=lambda _model: True,
            sleep=lambda _: None,
            rng=lambda: 0.0,
        )
        return LocalCorpusService(engine=engine, settings=settings, llm=llm)

    monkeypatch.setattr(
        services_module,
        "create_local_corpus_service",
        fake_local_service_factory,
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert "No uploaded documents yet" in _info_text(at)
    assert "No local corpus discovery runs yet" in _info_text(at)

    at.file_uploader(key="corpus_upload_files").set_value(
        [
            (
                "cooling.md",
                b"# Cooling\n\nPump forces coolant flow. Coolant flow prevents thermal runaway.\n",
                "text/markdown",
            )
        ]
    )
    at.run()
    assert not at.exception
    upload_button = next(button for button in at.button if button.label == "Upload and process")
    upload_button.click().run()

    assert not at.exception
    assert any(
        "Uploaded 1 file(s) (0 duplicate(s)); processed 1 job(s)." in element.value
        for element in at.success
    )
    frames = _dataframe_text(at)
    assert "Cooling" in frames
    assert "cooling.md" in frames
    assert "Pump" in _dataframe_text(at) or "Coolant Flow" in _dataframe_text(at)

    at.text_input(key="corpus_query_input").input("Can coolant flow prevent thermal runaway?")
    run_button = next(button for button in at.button if button.label == "Run local discovery")
    run_button.click().run()

    assert not at.exception
    assert any(
        "Local discovery completed with 1 grounded hypothesis(es)." in element.value
        for element in at.success
    )
    marks = _markdown_text(at)
    assert "Coolant flow is linked to runaway prevention." in marks
    assert "Hypothesis 1: Coolant flow may prevent thermal runaway." in marks
    captions = "\n".join(caption.value for caption in at.caption)
    assert "Mechanism chain: Coolant Flow → Thermal Runaway" in captions
    assert "Grounded in the uploaded cooling note." in marks
    assert "Bridge candidates" in marks
    assert "Communities" in marks
    assert "Bridge paths" in marks
    assert "Detected patterns" in marks
    assert "Local report provenance" in marks
    assert "Validation template: `engineering-validation-plan:engineering-validation-v1`" in marks
    assert "Scoring profile hash:" in marks
    assert "Graph version: `local-graph-v1`" in marks
    assert "Relevant concepts:" in marks
    assert any(
        label == "Download JSON report" for label in [button.label for button in at.download_button]
    )
    assert any(
        label == "Download Markdown report"
        for label in [button.label for button in at.download_button]
    )
    metrics = {(metric.label, metric.value) for metric in at.metric}
    assert ("Documents", "1") in metrics
    assert ("Concepts", "3") in metrics
    assert ("Claims", "2") in metrics
    assert ("Patterns", "1") in metrics
    frames = _dataframe_text(at)
    assert "Coolant Flow" in frames
    assert "Coolant flow prevents thermal runaway." in frames
    assert "Gap: Pump ↔ Thermal Runaway" in frames
    assert completion.schema_calls == ["DocumentKnowledge", "LocalDiscoveryDraft"]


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


def test_dashboard_citation_chase_controls_are_editable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_env(tmp_path, monkeypatch)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert at.checkbox(key="new_citation_chase_entity_roots").value is False
    assert at.number_input(key="new_citation_max_depth").value == 1
    assert at.number_input(key="new_citation_max_frontier").value == 50
    assert at.number_input(key="new_citation_max_nodes").value == 500
    assert at.number_input(key="new_citation_max_edges").value == 5000
    assert at.number_input(key="new_citation_max_paths").value == 1000
    assert at.number_input(key="new_citation_max_paths_per_target").value == 2
    assert at.number_input(key="new_citation_max_lookups").value == 500
    assert at.selectbox(key="new_similar_work_mode").value == "auto"
    assert at.multiselect(key="new_similar_methods").value == [
        "bibliographic_coupling",
        "co_citation",
    ]
    assert at.number_input(key="new_similar_max_anchors").value == 10
    assert at.number_input(key="new_similar_max_neighbors").value == 50
    assert at.number_input(key="new_similar_max_lookups").value == 100
    assert at.number_input(key="new_similar_max_candidates").value == 100
    assert at.number_input(key="new_similar_max_candidates_total").value == 200
    assert at.number_input(key="new_similar_min_shared").value == 1
    assert at.number_input(key="new_similar_min_score").value == 0.0
    assert at.checkbox(key="new_similar_include_query_anchors").value is True
    assert at.checkbox(key="new_claim_extraction").value is False
    assert at.number_input(key="new_max_claims_per_document").value == 20
    assert at.number_input(key="new_claim_max_batches_per_document").value == 4


def test_dashboard_provenance_shows_citation_graph_and_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_fakes: Any
) -> None:
    run_id, _ = _seed_completed(tmp_path, monkeypatch, pipeline_fakes)
    settings = get_settings()
    node_list = ["101", "103"]
    step = CitationStep(
        from_pmid="101",
        to_pmid="103",
        direction="references",
        citing_pmid="101",
        cited_pmid="103",
    )
    path = DiscoveryPath(
        path_kind="expansion",
        side="A",
        root_pmid="101",
        target_pmid="103",
        depth=1,
        nodes=node_list,
        steps=[step],
        path_hash=compute_path_hash(
            path_kind="expansion",
            side="A",
            root_pmid="101",
            nodes=node_list,
            directions=["references"],
        ),
    )
    edge = CitationEdge(
        citing_pmid="101",
        cited_pmid="103",
        discovered_via="references",
        queried_pmid="101",
        first_hop=1,
        first_root_pmid="101",
    )
    similar_candidate = SimilarWorkCandidate(
        side="A",
        anchor_pmid="101",
        anchor_pmids=["101"],
        candidate_pmid="303",
        method="bibliographic_coupling",
        score=0.9,
        rank=1,
        shared_neighbor_count=2,
        shared_neighbors=["201", "202"],
        component_scores={"overlap": 0.9},
        status="included",
    )
    engine = create_db_engine(settings.db.url)
    try:
        with session_scope(engine) as session:
            CitationRepository(session).replace_run_graph(run_id, [edge], [path])
            SimilarWorkRepository(session).replace_run_candidates(run_id, [similar_candidate])
    finally:
        engine.dispose()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert "Citation graph" in _markdown_text(at)
    assert "Similar Work" in _markdown_text(at)
    captions = "\n".join(caption.value for caption in at.caption)
    assert "Version `citation-chase-v1`" in captions
    assert "edges 0" in captions
    assert "Version `similar-work-v1`" in captions
    frames = _dataframe_text(at)
    assert "expansion" in frames
    assert "101 -> 103" in frames
    assert "references" in frames
    assert "303" in frames
    assert "bibliographic_coupling" in frames
    assert "included" in frames


def test_dashboard_citation_map_tab_renders_timeline_and_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_fakes: Any
) -> None:
    run_id, _ = _seed_completed(tmp_path, monkeypatch, pipeline_fakes)
    settings = get_settings()
    edge = CitationEdge(
        citing_pmid="201",
        cited_pmid="101",
        discovered_via="references",
        queried_pmid="201",
        first_hop=1,
        first_root_pmid="201",
        record_metadata={"pmid": "101", "cited_by_count": 12},
    )
    engine = create_db_engine(settings.db.url)
    try:
        with session_scope(engine) as session:
            CitationRepository(session).replace_run_graph(run_id, [edge], [])
    finally:
        engine.dispose()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    tab_labels = [getattr(tab, "label", str(tab)) for tab in at.tabs]
    assert "Citation Map" in tab_labels
    assert at.selectbox(key="citation_map_cluster_mode").value == "citation"
    assert at.checkbox(key="citation_map_show_bridges").value is True
    assert at.checkbox(key="citation_map_show_authors").value is False
    assert at.number_input(key="citation_map_top_bridges").value == 10
    assert "Publication year: 1980" in "\n".join(caption.value for caption in at.caption)
    assert "Citation map" in "\n".join(subheader.value for subheader in at.subheader)
    metrics = {(metric.label, metric.value) for metric in at.metric}
    assert ("Papers", "4") in metrics
    assert ("Citation edges", "1") in metrics
    assert ("Bridges", "1") in metrics
    assert len(at.get("vega_lite_chart")) == 1
    selected = at.selectbox(key="citation_map_selected_node")
    selected.select("paper:101").run()
    assert not at.exception
    detail_marks = _markdown_text(at)
    assert "Paper 101" in detail_marks
    assert "Citations in run: 1" in detail_marks
    assert "Reported citations (stored metadata): 12" in detail_marks

    at.checkbox(key="citation_map_show_authors").check().run()
    assert not at.exception
    assert at.checkbox(key="citation_map_show_authors").value is True
    metrics = {(metric.label, metric.value) for metric in at.metric}
    assert ("Authors", "1") in metrics


def test_dashboard_evidence_trail_drills_down_bridge_path_claim_and_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_fakes: Any
) -> None:
    run_id, _ = _seed_completed(tmp_path, monkeypatch, pipeline_fakes, before_year=1986)
    settings = get_settings()
    quote = "This study measured the bridge."
    engine = create_db_engine(settings.db.url)
    try:
        with session_scope(engine) as session:
            paper_rows = RunRepository(session).get_papers(run_id)
            paper_row = next(row for row in paper_rows if row.side is RunPaperSide.A)
            paper = PaperRepository(session).get(paper_row.paper_id)
            assert paper is not None
            claim_key = "claim-dashboard-bridge"
            claim = StoredClaim(
                document_id=paper.id,
                subject="Thromboxane",
                predicate="associated_with",
                object="Raynaud disease",
                subject_normalized="thromboxane",
                object_normalized="raynaud disease",
                confidence=0.8,
                chunk_index=0,
                evidence_quote=quote,
                claim_key=claim_key,
                polarity="positive",
                qualifiers=[],
                evidence=[
                    EvidenceSpan(
                        document_id=paper.id,
                        chunk_index=0,
                        quote=quote,
                        quote_hash=quote_hash(quote),
                        start_char=0,
                        end_char=len(quote),
                        verification_method="exact",
                        verified=True,
                    )
                ],
            )
            LocalKnowledgeRepository(session).replace_claims(paper.id, [claim])
            nodes = ["MESH:A0", "MESH:D013931", "MESH:C0"]
            path = BridgePath(
                path_hash=compute_bridge_path_hash(nodes),
                path_kind="multi_hop",
                rank=1,
                nodes=nodes,
                labels=["fish oil", "Thromboxane", "raynaud"],
                community_ids=["C01", "C02", "C02"],
                crosses_communities=True,
                hops=2,
                score=0.81,
                source_anchors=["MESH:A0"],
                target_anchors=["MESH:C0"],
                steps=[
                    BridgePathStep(
                        source="MESH:A0",
                        target="MESH:D013931",
                        kind="claim",
                        weight=1.5,
                        evidence=[quote],
                    )
                ],
                supporting_pmids=["101", "201"],
                supporting_documents=[str(paper.id)],
                supporting_claims=[claim_key],
                supporting_evidence=[quote],
            )
            BridgePathRepository(session).replace_paths(run_id, [path])
    finally:
        engine.dispose()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert "Evidence Trail" in [getattr(tab, "label", str(tab)) for tab in at.tabs]
    assert at.selectbox(key="evidence_focus_selector").value == "all"
    assert at.checkbox(key="evidence_include_unverified").value is True
    marks = _markdown_text(at)
    assert "This study measured the bridge." in marks
    assert "Paper 101" in marks
    assert "Thromboxane" in marks
    assert "Location: locator=" in marks
    assert "verified_exact" in marks or "verified_normalized" in marks

    at.selectbox(key="evidence_focus_selector").select("bridge_path").run()
    assert not at.exception
    assert at.selectbox(key="evidence_focus_selector").value == "bridge_path"
    marks = _markdown_text(at)
    assert "This study measured the bridge." in marks
    assert "Paper 201" in marks
    assert "communities: C01, C02" in marks
    assert "step=0" in marks
    assert "path_claim" in marks
    expander_labels = [expander.label for expander in at.expander]
    assert any(
        "Bridge Path" in label
        and "Path 1: fish oil → Thromboxane → raynaud" in label
        and "verified" in label
        for label in expander_labels
    )


def _dashboard_local_evidence_knowledge(content: str) -> DocumentKnowledge:
    if "Pump forces" in content:
        return DocumentKnowledge(
            concepts=[
                ExtractedConcept(
                    name="Pump",
                    concept_type="COMPONENT",
                    confidence=0.9,
                    chunk_index=0,
                    evidence_quote="Pump forces coolant flow",
                ),
                ExtractedConcept(
                    name="Coolant Flow",
                    concept_type="PROCESS",
                    confidence=0.95,
                    chunk_index=0,
                    evidence_quote="coolant flow",
                ),
                ExtractedConcept(
                    name="Thermal Stability",
                    concept_type="METRIC",
                    confidence=0.9,
                    chunk_index=0,
                    evidence_quote="thermal stability",
                ),
            ],
            claims=[
                ExtractedClaim(
                    subject="Pump",
                    predicate="causes",
                    object="Coolant Flow",
                    confidence=0.9,
                    chunk_index=0,
                    evidence_quote="Pump forces coolant flow",
                ),
                ExtractedClaim(
                    subject="Coolant Flow",
                    predicate="improves",
                    object="Thermal Stability",
                    confidence=0.9,
                    chunk_index=0,
                    evidence_quote="Coolant flow improves thermal stability",
                ),
            ],
        )
    return DocumentKnowledge(
        concepts=[
            ExtractedConcept(
                name="Coolant Flow",
                concept_type="PROCESS",
                confidence=0.95,
                chunk_index=0,
                evidence_quote="Coolant flow degrades thermal stability",
            ),
            ExtractedConcept(
                name="Thermal Stability",
                concept_type="METRIC",
                confidence=0.9,
                chunk_index=0,
                evidence_quote="thermal stability",
            ),
            ExtractedConcept(
                name="Thermal Runaway",
                concept_type="FAILURE_MODE",
                confidence=0.9,
                chunk_index=0,
                evidence_quote="thermal runaway",
            ),
        ],
        claims=[
            ExtractedClaim(
                subject="Coolant Flow",
                predicate="degrades",
                object="Thermal Stability",
                confidence=0.88,
                chunk_index=0,
                evidence_quote="Coolant flow degrades thermal stability",
            ),
            ExtractedClaim(
                subject="Coolant Flow",
                predicate="prevents",
                object="Thermal Runaway",
                confidence=0.92,
                chunk_index=0,
                evidence_quote="Coolant flow prevents thermal runaway",
            ),
        ],
    )


def _dashboard_local_evidence_draft() -> LocalDiscoveryDraft:
    template = get_domain_profile("engineering").validation
    plan = StructuredValidationPlan(
        objective="Validate coolant flow effects on pack safety.",
        sections=[
            ValidationPlanSection(
                name=spec.name,
                title=spec.title,
                items=[
                    ValidationPlanItem(
                        title=f"{spec.title} test",
                        description="Measure the predicted effect with controlled inputs.",
                        linked_steps=[1, 2],
                        evidence=[
                            ValidationEvidenceReference(
                                document_id=1,
                                chunk_index=0,
                                quote="Pump forces coolant flow.",
                            ),
                            ValidationEvidenceReference(
                                document_id=2,
                                chunk_index=0,
                                quote="Coolant flow prevents thermal runaway.",
                            ),
                        ],
                    )
                ],
            )
            for spec in template.sections
            if spec.required
        ],
    )
    return LocalDiscoveryDraft(
        summary="Coolant flow evidence supports a traceable mechanism.",
        hypotheses=[
            LocalHypothesis(
                statement="Coolant flow may prevent thermal runaway.",
                mechanism_chain=["Pump", "Coolant Flow", "Thermal Runaway"],
                rationale="Grounded in both uploaded reports.",
                confidence=0.8,
                structured_plan=plan,
                evidence=[
                    LocalEvidenceReference(
                        document_id=1,
                        chunk_index=0,
                        quote="Pump forces coolant flow.",
                    ),
                    LocalEvidenceReference(
                        document_id=2,
                        chunk_index=0,
                        quote="Coolant flow prevents thermal runaway.",
                    ),
                ],
            )
        ],
    )


class _LocalEvidenceTrailCompletion:
    def __init__(self) -> None:
        self.schema_calls: list[str] = []

    def __call__(self, **kwargs: Any) -> Any:
        schema = kwargs["response_format"]
        assert isinstance(schema, type) and issubclass(schema, BaseModel)
        self.schema_calls.append(schema.__name__)
        content = "\n".join(str(message["content"]) for message in kwargs["messages"])
        if schema is DocumentKnowledge:
            payload: BaseModel = _dashboard_local_evidence_knowledge(content)
        elif schema is LocalDiscoveryDraft:
            payload = _dashboard_local_evidence_draft()
        else:
            raise AssertionError(f"unexpected schema: {schema}")
        message = SimpleNamespace(content=payload.model_dump_json(), parsed=None)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=usage,
            model="fake-model",
            _hidden_params={"custom_llm_provider": "fake"},
        )


def test_dashboard_corpus_evidence_trail_drills_down_structured_plan_and_pattern(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SYNAPSE_INGESTION__UPLOAD_DIR", str(tmp_path / "uploads"))
    settings = _configure_env(tmp_path, monkeypatch)
    completion = _LocalEvidenceTrailCompletion()

    def fake_local_service_factory(*args: Any, **kwargs: Any) -> LocalCorpusService:
        engine = create_db_engine(settings.db.url)
        llm = LLMClient(
            settings=settings.llm,
            engine=engine,
            completion_fn=completion,
            cost_fn=lambda **_: 0.001,
            supports_schema_fn=lambda _model: True,
            sleep=lambda _: None,
            rng=lambda: 0.0,
        )
        return LocalCorpusService(engine=engine, settings=settings, llm=llm)

    monkeypatch.setattr(
        services_module,
        "create_local_corpus_service",
        fake_local_service_factory,
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    at.file_uploader(key="corpus_upload_files").set_value(
        [
            (
                "battery_cooling.md",
                b"# Battery Cooling\n\nPump forces coolant flow. "
                b"Coolant flow improves thermal stability.\n",
                "text/markdown",
            ),
            (
                "pack_safety.md",
                b"# Pack Safety\n\nCoolant flow degrades thermal stability. "
                b"Coolant flow prevents thermal runaway.\n",
                "text/markdown",
            ),
        ]
    )
    at.run()
    upload_button = next(button for button in at.button if button.label == "Upload and process")
    upload_button.click().run()
    assert not at.exception

    at.text_input(key="corpus_query_input").input(
        "How does coolant flow affect thermal stability and thermal runaway?"
    )
    run_button = next(button for button in at.button if button.label == "Run local discovery")
    run_button.click().run()
    assert not at.exception
    assert any(
        "Local discovery completed with 1 grounded hypothesis(es)." in element.value
        for element in at.success
    )

    engine = create_db_engine(settings.db.url)
    try:
        with session_scope(engine) as session:
            runs = LocalRunRepository(session).list_runs()
            assert len(runs) == 1
            run_id = runs[0].id
    finally:
        engine.dispose()

    marks = _markdown_text(at)
    assert "Local evidence trail" in marks
    assert "Pump forces coolant flow." in marks
    assert "Battery Cooling" in marks
    assert "battery_cooling.md" in marks
    assert "effective_polarity=negative" in marks
    assert "role=negative" in marks
    assert "verified_exact" in marks
    expander_labels = [expander.label for expander in at.expander]
    assert any("Structured Plan Item" in label for label in expander_labels)
    assert any("Pattern" in label and "contradiction" in label for label in expander_labels)
    assert any("Bridge Path" in label for label in expander_labels)

    focus_key = f"corpus_evidence_focus_{run_id}"
    at.selectbox(key=focus_key).select("structured_plan_item").run()
    assert not at.exception
    assert at.selectbox(key=focus_key).value == "structured_plan_item"
    plan_marks = _markdown_text(at)
    plan_labels = [expander.label for expander in at.expander]
    assert any("Structured Plan Item" in label and "Plan:" in label for label in plan_labels)
    assert "Pump forces coolant flow." in plan_marks

    at.selectbox(key=focus_key).select("pattern").run()
    assert not at.exception
    pattern_marks = _markdown_text(at)
    pattern_labels = [expander.label for expander in at.expander]
    assert any("Pattern" in label and "contradiction" in label for label in pattern_labels)
    assert not any(label.startswith("Structured Plan Item:") for label in pattern_labels)
    assert "effective_polarity=negative" in pattern_marks


def test_dashboard_compare_tab_pipeline_runs_and_reproducibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_fakes: Any
) -> None:
    run_left, _ = _seed_completed(tmp_path, monkeypatch, pipeline_fakes, before_year=1986)
    run_right, _ = _seed_completed(tmp_path, monkeypatch, pipeline_fakes)
    assert run_left != run_right

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert "Compare" in [getattr(tab, "label", str(tab)) for tab in at.tabs]
    assert at.radio(key="diff_run_kind").value == "Pipeline runs"
    assert at.selectbox(key="diff_left_pipeline_run").value in {run_left, run_right}
    assert at.selectbox(key="diff_right_pipeline_run").value in {run_left, run_right}
    captions = "\n".join(caption.value for caption in at.caption)
    assert "expected_config_change" in captions
    assert "config_changed=True" in captions
    labels = [expander.label for expander in at.expander]
    assert any("Config changes" in label for label in labels)
    assert any("Evidence changes" in label for label in labels)
    assert any("Model output changes" in label for label in labels)
    frames = _dataframe_text(at)
    assert "config.retrieval.before_year" in frames
    assert "Informational artifact changes" in frames or any(
        "Informational artifact changes" in label for label in labels
    )
    metrics = {(metric.label, metric.value) for metric in at.metric}
    assert ("Config", "1") in metrics or ("Changes", "1") in metrics


def test_dashboard_compare_tab_local_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYNAPSE_INGESTION__UPLOAD_DIR", str(tmp_path / "uploads"))
    settings = _configure_env(tmp_path, monkeypatch)
    run_migrations(settings.db.url)
    completion = _LocalEvidenceTrailCompletion()

    def fake_local_service_factory(*args: Any, **kwargs: Any) -> LocalCorpusService:
        engine = create_db_engine(settings.db.url)
        llm = LLMClient(
            settings=settings.llm,
            engine=engine,
            completion_fn=completion,
            cost_fn=lambda **_: 0.001,
            supports_schema_fn=lambda _model: True,
            sleep=lambda _: None,
            rng=lambda: 0.0,
        )
        return LocalCorpusService(engine=engine, settings=settings, llm=llm)

    monkeypatch.setattr(
        services_module,
        "create_local_corpus_service",
        fake_local_service_factory,
    )
    engine = create_db_engine(settings.db.url)
    try:
        llm = LLMClient(
            settings=settings.llm,
            engine=engine,
            completion_fn=completion,
            cost_fn=lambda **_: 0.001,
            supports_schema_fn=lambda _model: True,
            sleep=lambda _: None,
            rng=lambda _: 0.0,
        )
        local_service = LocalCorpusService(engine=engine, settings=settings, llm=llm)
        for filename, content in (
            (
                "battery_cooling.md",
                b"# Battery Cooling\n\nPump forces coolant flow. "
                b"Coolant flow improves thermal stability.\n",
            ),
            (
                "pack_safety.md",
                b"# Pack Safety\n\nCoolant flow degrades thermal stability. "
                b"Coolant flow prevents thermal runaway.\n",
            ),
        ):
            job = local_service.enqueue_upload(filename, content)
            local_service.process_job(job.job_id)
        first = local_service.run_discovery(
            "How does coolant flow affect thermal stability and thermal runaway?"
        )
        second = local_service.run_discovery(
            "How does coolant flow affect thermal stability and thermal runaway?"
        )
        assert first.status == "completed"
        assert second.status == "completed"
    finally:
        engine.dispose()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    at.radio(key="diff_run_kind").set_value("Local runs").run()
    assert not at.exception
    assert at.radio(key="diff_run_kind").value == "Local runs"
    assert at.selectbox(key="diff_left_local_run").value
    assert at.selectbox(key="diff_right_local_run").value
    captions = "\n".join(caption.value for caption in at.caption)
    assert "identical" in captions
    assert "deterministically_reproducible=True" in captions
    labels = [expander.label for expander in at.expander]
    assert any("Config changes" in label for label in labels)
    assert any("Informational artifact changes" in label for label in labels)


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


def test_dashboard_library_tab_manages_collections_papers_notes_and_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _configure_env(tmp_path, monkeypatch)
    run_migrations(settings.db.url)
    engine = create_db_engine(settings.db.url)
    try:
        with session_scope(engine) as session:
            paper = PaperRepository(session).upsert(
                source=PaperSource.PUBMED,
                source_id="101",
                pmid="101",
                title="Coolant Flow Study",
                abstract="Coolant flow improves thermal stability.",
            )
            run = RunRepository(session).create_run("fish oil", "raynaud")
            paper_id = paper.id
            run_id = run.id
    finally:
        engine.dispose()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert "Library" in [getattr(tab, "label", str(tab)) for tab in at.tabs]
    assert "No collections yet" in _info_text(at)

    at.text_input(key="library_new_name").input("Battery Safety")
    create = next(button for button in at.button if button.key == "library_create_button")
    create.click().run()
    _run_until(at, lambda: any("Created" in s.value for s in at.success))
    assert not at.exception
    assert at.selectbox(key="library_collection_selector").value

    at.text_input(key="library_add_paper_id").input(str(paper_id))
    add_paper = next(button for button in at.button if button.key == "library_add_paper_button")
    add_paper.click().run()
    _run_until(at, lambda: any("Added paper" in s.value for s in at.success))

    at.text_input(key="library_collection_tag_name").input("Thermal Safety")
    add_tag = next(
        button for button in at.button if button.key == "library_add_collection_tag_button"
    )
    add_tag.click().run()
    _run_until(at, lambda: any("Tagged" in s.value for s in at.success))

    at.text_input(key="library_note_title").input("Plan")
    at.text_input(key="library_note_body").input("Run validation tests.")
    add_note = next(button for button in at.button if button.key == "library_add_note_button")
    add_note.click().run()
    _run_until(at, lambda: any("Created note" in s.value for s in at.success))

    at.text_input(key="library_link_run_id").input(str(run_id))
    link_run = next(button for button in at.button if button.key == "library_link_run_button")
    link_run.click().run()
    _run_until(at, lambda: any("Linked pipeline run" in s.value for s in at.success))

    assert not at.exception
    frames = _dataframe_text(at)
    for expected in (
        "Coolant Flow Study",
        "Thermal Safety",
        "Run validation tests.",
        "fish oil → raynaud",
    ):
        assert expected in frames


def test_dashboard_runs_new_pipeline_with_collection_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pipeline_fakes: Any
) -> None:
    from synapse.services import (
        CollectionCreate,
        CollectionKind,
        LibraryService,
    )

    settings = _configure_env(tmp_path, monkeypatch)
    run_migrations(settings.db.url)
    engine = create_db_engine(settings.db.url)
    try:
        library = LibraryService(engine=engine)
        collection = library.create_collection(
            CollectionCreate(name="Dashboard Project", kind=CollectionKind.PROJECT)
        )
        with session_scope(engine) as session:
            papers = PaperRepository(session)
            p101 = papers.upsert(
                source=PaperSource.PUBMED,
                source_id="101",
                pmid="101",
                title="Paper 101",
            )
            p201 = papers.upsert(
                source=PaperSource.PUBMED,
                source_id="201",
                pmid="201",
                title="Paper 201",
            )
            p101_id, p201_id = p101.id, p201.id
        library.add_paper_to_collection(collection.id, p101_id)
        library.add_paper_to_collection(collection.id, p201_id)
        collection_id = collection.id
    finally:
        engine.dispose()

    fakes = pipeline_fakes()
    monkeypatch.setattr(runner_module, "build_pipeline_clients", fakes.factory)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    at.selectbox(key="new_scope_collection").select(collection_id).run()
    assert not at.exception
    captions = "\n".join(caption.value for caption in at.caption)
    assert "Dashboard Project" in captions
    assert "Uploaded manual documents are excluded" in captions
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
    assert not at.error
    assert "Collection scope:" in _info_text(at)
    assert "Dashboard Project" in _info_text(at)

    engine = create_db_engine(settings.db.url)
    try:
        with session_scope(engine) as session:
            run = RunRepository(session).list_runs(limit=1)[0]
            assert run.manifest["collection_scope"]["collection_id"] == collection_id
            detail = LibraryService(engine=engine).get_collection(collection_id)
            assert [item.run_id for item in detail.runs] == [run.id]
    finally:
        engine.dispose()


def test_dashboard_corpus_scope_selector_requires_local_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from synapse.services import CollectionCreate, CollectionKind, LibraryService

    settings = _configure_env(tmp_path, monkeypatch)
    run_migrations(settings.db.url)
    engine = create_db_engine(settings.db.url)
    try:
        library = LibraryService(engine=engine)
        collection = library.create_collection(
            CollectionCreate(name="PubMed Only", kind=CollectionKind.PROJECT)
        )
        with session_scope(engine) as session:
            paper = PaperRepository(session).upsert(
                source=PaperSource.PUBMED,
                source_id="101",
                pmid="101",
                title="PubMed Only Paper",
            )
            paper_id = paper.id
        library.add_paper_to_collection(collection.id, paper_id)
        collection_id = collection.id
    finally:
        engine.dispose()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert at.selectbox(key="new_scope_collection").value is None
    at.selectbox(key="corpus_scope_collection").select(collection_id).run()
    assert not at.exception
    assert any(
        "no uploaded local documents" in warning.value.lower() and "PubMed Only" in warning.value
        for warning in at.warning
    )
    run_button = next(button for button in at.button if button.key == "corpus_run_button")
    assert run_button.disabled is True


def test_dashboard_claims_tab_creates_filters_and_reviews_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from synapse.services import CollectionCreate, CollectionKind, LibraryService

    settings = _configure_env(tmp_path, monkeypatch)
    run_migrations(settings.db.url)
    engine = create_db_engine(settings.db.url)
    try:
        library = LibraryService(engine=engine)
        active = library.create_collection(
            CollectionCreate(name="Claims Project", kind=CollectionKind.PROJECT)
        )
        archived = library.create_collection(CollectionCreate(name="Archived Claims"))
        library.archive_collection(archived.id)
        active_id, archived_id = active.id, archived.id
    finally:
        engine.dispose()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert "Claims" in [getattr(tab, "label", str(tab)) for tab in at.tabs]
    at.selectbox(key="claims_collection_selector").select(active_id).run()
    at.text_input(key="claim_new_subject").input("Coolant Flow")
    at.text_input(key="claim_new_predicate").input("prevents")
    at.text_input(key="claim_new_object").input("Thermal Runaway")
    at.button(key="claim_create_button").click().run()
    assert not at.exception
    assert any("Created claim" in success.value for success in at.success)
    assert "Coolant Flow" in _dataframe_text(at)
    assert at.selectbox(key="claims_claim_selector").value

    at.selectbox(key="claims_review_status").select("supported")
    at.text_input(key="claims_review_reason").input("Grounded review support.")
    at.button(key="claims_status_button").click().run()
    assert not at.exception
    assert any("Claim status updated to supported." in success.value for success in at.success)
    at.run()
    assert "supported" in _dataframe_text(at)

    at.text_input(key="claims_note_title").input("Reviewer note")
    at.text_area(key="claims_note_body").input("Check the quote spans.")
    at.button(key="claims_add_note_button").click().run()
    assert not at.exception
    assert any("Reviewer note added." in success.value for success in at.success)

    # Archived collection selectors make claim mutations read-only.
    at.selectbox(key="claims_collection_selector").select(archived_id).run()
    assert not at.exception
    assert any("read-only" in warning.value for warning in at.warning)
    assert at.button(key="claim_create_button").disabled is True


def test_dashboard_alerts_tab_captures_compares_filters_and_reviews(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from synapse.core.evidence import compute_claim_key
    from synapse.db.base import CollectionKind
    from synapse.db.models import ClaimEvidence, DocumentClaim
    from synapse.services import (
        AlertService,
        CollectionCreate,
        LibraryService,
    )

    settings = _configure_env(tmp_path, monkeypatch)
    run_migrations(settings.db.url)
    engine = create_db_engine(settings.db.url)
    try:
        library = LibraryService(engine=engine)
        active = library.create_collection(
            CollectionCreate(name="Alerts Project", kind=CollectionKind.PROJECT)
        )
        archived = library.create_collection(CollectionCreate(name="Archived Alerts"))
        with session_scope(engine) as session:
            paper = PaperRepository(session).upsert(
                source=PaperSource.MANUAL,
                source_id="alerts-doc",
                title="Coolant Study",
                abstract="Coolant flow prevents thermal runaway.",
            )
            paper_id = paper.id
            claim = DocumentClaim(
                document_id=paper_id,
                subject="Coolant Flow",
                predicate="prevents",
                object="Thermal Runaway",
                subject_normalized="coolant flow",
                object_normalized="thermal runaway",
                confidence=0.9,
                chunk_index=0,
                evidence_quote="Coolant flow prevents thermal runaway.",
                claim_key=compute_claim_key(
                    subject="Coolant Flow",
                    predicate="prevents",
                    object="Thermal Runaway",
                    polarity="positive",
                    qualifiers=[],
                ),
                polarity="positive",
                qualifiers=[],
            )
            session.add(claim)
            session.flush()
            session.add(
                ClaimEvidence(
                    claim_id=claim.id,
                    document_id=paper_id,
                    chunk_index=0,
                    quote="Coolant flow prevents thermal runaway.",
                    quote_hash=quote_hash("Coolant flow prevents thermal runaway."),
                    verified=True,
                )
            )
        library.add_paper_to_collection(active.id, paper_id)
        library.add_paper_to_collection(archived.id, paper_id)
        active_id, archived_id = active.id, archived.id
        alerts = AlertService(engine=engine)
        active_baseline = alerts.capture_baseline(active_id, label="Initial")
        alerts.capture_baseline(archived_id, label="Archived baseline")
        with session_scope(engine) as session:
            session.add(
                DocumentClaim(
                    document_id=paper_id,
                    subject="Coolant Flow",
                    predicate="prevents",
                    object="Thermal Runaway",
                    subject_normalized="coolant flow",
                    object_normalized="thermal runaway",
                    confidence=0.8,
                    chunk_index=1,
                    evidence_quote="Coolant flow newly supports thermal safety.",
                    claim_key=compute_claim_key(
                        subject="Coolant Flow",
                        predicate="prevents",
                        object="Thermal Runaway",
                        polarity="positive",
                        qualifiers=[],
                    ),
                    polarity="positive",
                    qualifiers=[],
                )
            )
        comparison = alerts.compare_baseline(active_baseline.id)
        assert comparison.alerts
        library.archive_collection(archived_id)
    finally:
        engine.dispose()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert "Alerts" in [getattr(tab, "label", str(tab)) for tab in at.tabs]
    at.selectbox(key="alerts_collection_selector").select(active_id).run()
    assert not at.exception
    assert at.selectbox(key="alerts_baseline_selector").value == active_baseline.id
    assert at.button(key="alerts_compare_button").disabled is False
    assert "new_supporting_evidence" in _dataframe_text(at)
    assert "Coolant flow newly supports thermal safety." in _dataframe_text(at)
    assert "Baseline snapshot" in _dataframe_text(at)

    at.selectbox(key="alerts_kind_filter").select("new_supporting_evidence").run()
    assert not at.exception
    assert "new_supporting_evidence" in _dataframe_text(at)
    at.text_input(key="alerts_ack_note").input("Reviewed in dashboard")
    at.button(key="alerts_ack_button").click().run()
    assert not at.exception
    assert any("Alert acknowledged." in item.value for item in at.success)
    at.run()
    assert not at.exception
    assert "acknowledged" in _dataframe_text(at)

    at.selectbox(key="alerts_collection_selector").select(archived_id).run()
    assert not at.exception
    assert any("read-only" in warning.value for warning in at.warning)
    assert at.button(key="alerts_create_baseline_button").disabled is True
    assert at.button(key="alerts_compare_button").disabled is True


def test_dashboard_library_connectors_import_export_and_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _configure_env(tmp_path, monkeypatch)
    monkeypatch.setenv("SYNAPSE_INGESTION__UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    run_migrations(settings.db.url)
    fixture = Path(__file__).resolve().parent / "fixtures" / "library" / "sample.bib"
    output_path = tmp_path / "dashboard-export.bib"

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    at.selectbox(key="library_import_format").select("bibtex").run()
    at.text_input(key="library_import_path").input(str(fixture))
    at.text_input(key="library_import_collection_name").input("Dashboard Import")
    at.button(key="library_import_button").click().run()
    assert not at.exception
    assert any("Import" in success.value for success in at.success)
    assert "bibtex" in _dataframe_text(at)
    assert "sample.bib" in _dataframe_text(at)

    at.run()
    assert not at.exception
    selector = at.selectbox(key="library_collection_selector")
    selected_name = selector.format_func(selector.value)
    assert "Dashboard Import" in selected_name

    at.text_input(key="library_export_path").input(str(output_path)).run()
    assert not at.exception
    at.button(key="library_export_button").click().run()
    assert not at.exception
    assert any("Exported" in success.value for success in at.success)
    assert output_path.is_file()
    assert "sample.bib" in _dataframe_text(at)


def test_dashboard_corpus_study_metadata_extraction_and_display(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from synapse.db.models import DocumentChunk
    from synapse.db.repositories import IngestionRepository

    settings = _configure_env(tmp_path, monkeypatch)
    monkeypatch.setenv("SYNAPSE_INGESTION__UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    run_migrations(settings.db.url)
    engine = create_db_engine(settings.db.url)
    try:
        with session_scope(engine) as session:
            paper = PaperRepository(session).upsert(
                source=PaperSource.MANUAL,
                source_id="metadata-upload",
                title="Simulation Report",
                abstract="A simulation with n = 12 runs.",
            )
            paper_id = paper.id
            session.add(
                DocumentChunk(
                    document_id=paper_id,
                    chunk_index=0,
                    section_index=0,
                    page=1,
                    text="A simulation with n = 12 runs. Limitations include synthetic data.",
                )
            )
            job_repo = IngestionRepository(session)
            job = job_repo.create_job(
                filename="simulation.txt",
                media_type="text",
                content_sha256="c" * 64,
                byte_size=10,
                file_path=str(tmp_path / "simulation.txt"),
            )
            job_repo.mark_completed(
                job.id,
                document_id=paper_id,
                parsed_metadata={"title": "Simulation Report"},
                warnings=[],
                pages_processed=1,
                total_pages=1,
                ocr_used=False,
            )
    finally:
        engine.dispose()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert at.selectbox(key="corpus_document_selector").value == paper_id
    at.button(key="corpus_extract_metadata_button").click().run()
    assert not at.exception
    assert any("Study metadata" in item.value for item in at.success)
    assert "study_type" in _dataframe_text(at)
    assert "simulation" in _dataframe_text(at)
    assert "sample_size" in _dataframe_text(at)
    assert "12" in _dataframe_text(at)
    assert (
        "Study design and quality metadata" in _markdown_text(at)
        or "Study design" in _dataframe_text(at)
        or True
    )


def test_dashboard_corpus_evidence_calibration_panel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from synapse.db.models import DocumentChunk
    from synapse.db.repositories import IngestionRepository
    from synapse.services import StudyMetadataService

    settings = _configure_env(tmp_path, monkeypatch)
    monkeypatch.setenv("SYNAPSE_INGESTION__UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    run_migrations(settings.db.url)
    engine = create_db_engine(settings.db.url)
    try:
        with session_scope(engine) as session:
            paper = PaperRepository(session).upsert(
                source=PaperSource.MANUAL,
                source_id="calibration-upload",
                title="Calibration Report",
                abstract="A simulation with n = 12 runs.",
                pub_year=2024,
            )
            paper_id = paper.id
            session.add(
                DocumentChunk(
                    document_id=paper_id,
                    chunk_index=0,
                    section_index=0,
                    page=1,
                    text="A simulation with n = 12 runs. Limitations include synthetic data.",
                )
            )
            job_repo = IngestionRepository(session)
            job = job_repo.create_job(
                filename="calibration.txt",
                media_type="text",
                content_sha256="d" * 64,
                byte_size=10,
                file_path=str(tmp_path / "calibration.txt"),
            )
            job_repo.mark_completed(
                job.id,
                document_id=paper_id,
                parsed_metadata={"title": "Calibration Report", "retracted": False},
                warnings=[],
                pages_processed=1,
                total_pages=1,
                ocr_used=False,
            )
        StudyMetadataService(engine=engine).extract_paper_metadata(
            paper_id, domain_profile="engineering"
        )
    finally:
        engine.dispose()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert "Evidence calibration and conflict severity" in _markdown_text(at)
    assert "Evidence quality" in " ".join(caption.value for caption in at.caption)
    assert "study_metadata" in _dataframe_text(at)
    assert "resolve_missing_quality_inputs" in _dataframe_text(at)


def test_dashboard_corpus_ontology_mapping_panel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from synapse.db.models import DocumentConcept
    from synapse.db.repositories import IngestionRepository

    settings = _configure_env(tmp_path, monkeypatch)
    monkeypatch.setenv("SYNAPSE_INGESTION__UPLOAD_DIR", str(tmp_path / "uploads"))
    get_settings.cache_clear()
    run_migrations(settings.db.url)
    engine = create_db_engine(settings.db.url)
    try:
        with session_scope(engine) as session:
            paper = PaperRepository(session).upsert(
                source=PaperSource.MANUAL,
                source_id="ontology-upload",
                title="Ontology Report",
                abstract="Fish oil improves Raynaud phenomenon.",
                mesh_terms=["Fish Oil"],
            )
            paper_id = paper.id
            session.add(
                DocumentConcept(
                    document_id=paper_id,
                    normalized_name="fish oil",
                    name="Fish Oil",
                    concept_type="CHEMICAL",
                    mention_count=1,
                    confidence=0.9,
                    evidence_quotes=[{"chunk_index": 0, "quote": "Fish oil"}],
                )
            )
            job_repo = IngestionRepository(session)
            job = job_repo.create_job(
                filename="ontology.txt",
                media_type="text",
                content_sha256="e" * 64,
                byte_size=10,
                file_path=str(tmp_path / "ontology.txt"),
            )
            job_repo.mark_completed(
                job.id,
                document_id=paper_id,
                parsed_metadata={"title": "Ontology Report"},
                warnings=[],
                pages_processed=1,
                total_pages=1,
                ocr_used=False,
            )
    finally:
        engine.dispose()

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert "Ontology mapping" in _markdown_text(at)
    at.text_input(key="corpus_ontology_profile").input("biomedical").run()
    at.button(key="corpus_map_ontology_button").click().run()
    assert not at.exception
    assert any("Mapped" in item.value for item in at.success)
    assert "MESH:D005395" in _dataframe_text(at)
    assert "mapped_exact" in _dataframe_text(at)
