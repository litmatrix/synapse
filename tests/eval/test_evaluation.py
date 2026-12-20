"""Offline Swanson benchmark evaluation tests (marked eval)."""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.engine import Engine

from synapse.clients.llm import LLMClient
from synapse.clients.models import (
    CitationRecord,
    EntityMention,
    PubMedArticle,
    PubMedSearchResult,
)
from synapse.config import Settings
from synapse.core.dossier import (
    CellLineChoice,
    ControlArm,
    DoseArm,
    ExperimentalProtocol,
    FalsificationCriterion,
    ProtocolModel,
    Readout,
)
from synapse.core.synthesis import (
    ChainStep,
    CritiqueOutput,
    EvidenceQuote,
    SynthesisOutput,
)
from synapse.db.base import EntityType
from synapse.eval.metrics import EvaluationReport
from synapse.eval.runner import EvaluationRunner

pytestmark = pytest.mark.eval

_BRIDGES = {
    "101": ("MESH:D013931", "Thromboxane"),
    "102": ("MESH:D013931", "Thromboxane"),
    "201": ("MESH:D013931", "Thromboxane"),
    "202": ("MESH:D013931", "Thromboxane"),
    "301": ("MESH:D012701", "Serotonin"),
    "302": ("MESH:D012701", "Serotonin"),
    "401": ("MESH:D012701", "Serotonin"),
    "402": ("MESH:D012701", "Serotonin"),
    "501": ("MESH:C999", "C-Reactive Protein"),
    "502": ("MESH:C999", "C-Reactive Protein"),
    "601": ("MESH:C999", "C-Reactive Protein"),
    "602": ("MESH:C999", "C-Reactive Protein"),
}


class _Tracker:
    def __init__(self) -> None:
        self.client_builds = 0
        self.client_closes = 0
        self.pubmed_search_calls = 0
        self.pubmed_fetch_calls = 0
        self.pubtator_calls = 0
        self.europepmc_calls = 0


class _FakePubMed:
    def __init__(self, tracker: _Tracker) -> None:
        self._tracker = tracker

    @staticmethod
    def _ids(term: str) -> list[str]:
        low = term.lower()
        has_fish = "fish oil" in low
        has_raynaud = "raynaud" in low
        has_magnesium = "magnesium" in low
        has_migraine = "migraine" in low
        has_aspirin = "aspirin" in low
        has_headache = "headache" in low
        if has_fish and has_raynaud:
            return []
        if has_magnesium and has_migraine:
            return []
        if has_aspirin and has_headache:
            return ["700"]
        if has_fish:
            return ["101", "102"]
        if has_raynaud:
            return ["201", "202"]
        if has_magnesium:
            return ["301", "302"]
        if has_migraine:
            return ["401", "402"]
        if has_aspirin:
            return ["501", "502"]
        if has_headache:
            return ["601", "602"]
        return []

    def count(self, term: str, **kwargs: Any) -> int:
        return len(self._ids(term))

    def search(
        self,
        term: str,
        *,
        mindate: str | None = None,
        maxdate: str | None = None,
        datetype: str = "pdat",
        retmax: int = 500,
        retstart: int = 0,
        **kwargs: Any,
    ) -> PubMedSearchResult:
        self._tracker.pubmed_search_calls += 1
        ids = self._ids(term)
        window = [] if retmax == 0 else ids[retstart : retstart + retmax]
        return PubMedSearchResult(count=len(ids), pmids=window)

    def fetch(self, pmids: list[str], **kwargs: Any) -> list[PubMedArticle]:
        self._tracker.pubmed_fetch_calls += 1
        return [
            PubMedArticle(
                pmid=pmid,
                title=f"Paper {pmid}",
                abstract="This study measured the bridge.",
                authors=["Ada Lovelace"],
                journal="Test Journal",
                pub_year=1980,
                doi=f"10.1000/{pmid}",
            )
            for pmid in pmids
        ]

    def close(self) -> None:
        pass


class _FakeEuropePMC:
    def __init__(self, tracker: _Tracker) -> None:
        self._tracker = tracker

    def citations(self, pmid: str, **kwargs: Any) -> list[CitationRecord]:
        self._tracker.europepmc_calls += 1
        return []

    def references(self, pmid: str, **kwargs: Any) -> list[CitationRecord]:
        self._tracker.europepmc_calls += 1
        return []

    def close(self) -> None:
        pass


class _FakePubTator:
    def __init__(self, tracker: _Tracker) -> None:
        self._tracker = tracker

    def fetch_annotations(
        self, pmids: list[str], *, chunk_size: int = 100
    ) -> dict[str, list[EntityMention]]:
        self._tracker.pubtator_calls += 1
        result: dict[str, list[EntityMention]] = {}
        for pmid in pmids:
            bridge = _BRIDGES.get(pmid)
            if bridge is None:
                continue
            entity_id, name = bridge
            result[pmid] = [
                EntityMention(
                    entity_id=entity_id,
                    name=name,
                    entity_type=EntityType.CHEMICAL,
                    mention_count=2 if pmid.endswith("01") else 1,
                    sample_text=name,
                    surface_forms=[name],
                )
            ]
        return result

    def close(self) -> None:
        pass


class _DynamicCompletion:
    def __init__(self, *, fail_keyword: str | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_keyword = fail_keyword

    @staticmethod
    def _content(messages: list[dict[str, Any]]) -> str:
        return "\n".join(str(message.get("content", "")) for message in messages)

    @staticmethod
    def _allowed_pmids(content: str) -> tuple[str, str]:
        a_match = re.search(r"A-side allowed PMIDs: (\S+)", content)
        c_match = re.search(r"C-side allowed PMIDs: (\S+)", content)
        if a_match is None or c_match is None:
            raise RuntimeError("missing allowed PMIDs in prompt")
        return a_match.group(1).rstrip(",;"), c_match.group(1).rstrip(",;")

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        response_format = kwargs.get("response_format")
        content = self._content(kwargs.get("messages", []))
        if not isinstance(response_format, type):
            raise RuntimeError("expected schema response_format")
        if (
            response_format is SynthesisOutput
            and self.fail_keyword is not None
            and self.fail_keyword in content.lower()
        ):
            raise RuntimeError("provider down")
        a_pmid, c_pmid = self._allowed_pmids(content)
        if response_format is SynthesisOutput:
            bridge_match = re.search(r"Bridge entity: (\S+)", content)
            if bridge_match is None:
                raise RuntimeError("missing bridge entity in prompt")
            obj: Any = self._synthesis(bridge_match.group(1).rstrip("|"), a_pmid, c_pmid)
        elif response_format is CritiqueOutput:
            obj = CritiqueOutput(
                verdict="accept",
                summary="Grounded and testable.",
                strengths=["Uses provided evidence"],
                issues=[],
                referenced_pmids=[a_pmid],
                confidence=0.8,
            )
        elif response_format is ExperimentalProtocol:
            obj = self._protocol(a_pmid, c_pmid)
        else:
            raise RuntimeError(f"unexpected response format: {response_format}")
        message = SimpleNamespace(content=obj.model_dump_json(), parsed=None)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=usage,
            model="fake-model",
            _hidden_params={"custom_llm_provider": "fake"},
        )

    @staticmethod
    def _synthesis(bridge_id: str, a_pmid: str, c_pmid: str) -> SynthesisOutput:
        quote = "This study measured the bridge."
        return SynthesisOutput(
            hypothesis=f"{a_pmid}/{c_pmid} pathway through {bridge_id} may be causal.",
            bridge_entity_id=bridge_id,
            chain=[
                ChainStep(
                    step=1,
                    role="A_to_B",
                    from_entity="entity A",
                    to_entity=bridge_id,
                    direction="decreases",
                    mechanism="Entity A reduces bridge entity.",
                    pmids=[a_pmid],
                    confidence=0.7,
                    confidence_rationale="A-side evidence.",
                    evidence_quotes=[EvidenceQuote(pmid=a_pmid, quote=quote)],
                ),
                ChainStep(
                    step=2,
                    role="B_to_C",
                    from_entity=bridge_id,
                    to_entity="entity C",
                    direction="increases",
                    mechanism="Bridge entity drives entity C.",
                    pmids=[c_pmid],
                    confidence=0.6,
                    confidence_rationale="C-side evidence.",
                    evidence_quotes=[EvidenceQuote(pmid=c_pmid, quote=quote)],
                ),
            ],
            rationale="Both sides link through the bridge.",
            assumptions=["Bridge is causal."],
            limitations=["Needs experiments."],
        )

    @staticmethod
    def _protocol(a_pmid: str, c_pmid: str) -> ExperimentalProtocol:
        return ExperimentalProtocol(
            objective="Validate the proposed mechanistic chain.",
            models=[
                ProtocolModel(
                    kind="in_vivo",
                    name="Mouse model",
                    rationale="Tests the chain in vivo.",
                    linked_steps=[1, 2],
                    pmids=[a_pmid],
                )
            ],
            cell_lines=[
                CellLineChoice(
                    name="Human endothelial cells",
                    rationale="Tests mediator response in vitro.",
                    linked_steps=[1],
                    pmids=[],
                )
            ],
            doses=[
                DoseArm(
                    context="Mouse model",
                    agent="Intervention",
                    dose="10 mg/kg/day",
                    route_or_exposure="oral gavage",
                    schedule="4 weeks",
                    rationale="Matches prior evidence.",
                    linked_steps=[1],
                    pmids=[a_pmid],
                )
            ],
            controls=[
                ControlArm(
                    name="Vehicle",
                    kind="vehicle",
                    rationale="Controls administration.",
                    linked_steps=[1],
                    pmids=[],
                )
            ],
            readouts=[
                Readout(
                    name="Bridge level",
                    method="ELISA",
                    timepoint="day 28",
                    expected_effect="decrease",
                    primary=True,
                    rationale="Measures the mediator.",
                    linked_steps=[1],
                    pmids=[a_pmid],
                ),
                Readout(
                    name="Disease score",
                    method="clinical score",
                    timepoint="day 28",
                    expected_effect="decrease",
                    primary=False,
                    rationale="Functional endpoint.",
                    linked_steps=[2],
                    pmids=[c_pmid],
                ),
            ],
            falsification_criteria=[
                FalsificationCriterion(
                    criterion="No mediator or disease change",
                    refutes_hypothesis_if="Both remain unchanged.",
                    rationale="Direct chain test.",
                    linked_readouts=["Bridge level"],
                    linked_steps=[1, 2],
                    pmids=[],
                )
            ],
            timeline=["Week 0 baseline"],
            limitations=["Pilot only."],
        )


class _FakeBundle:
    def __init__(
        self,
        pubmed: _FakePubMed,
        pubtator: _FakePubTator,
        europepmc: _FakeEuropePMC,
        llm: LLMClient,
        tracker: _Tracker,
    ) -> None:
        self.pubmed = pubmed
        self.pubtator = pubtator
        self.europepmc = europepmc
        self.llm = llm
        self._tracker = tracker

    def close(self) -> None:
        self._tracker.client_closes += 1


def _factory(completion: _DynamicCompletion, tracker: _Tracker) -> Any:
    def build(settings: Settings, engine: Engine, config: Any) -> _FakeBundle:
        tracker.client_builds += 1
        llm = LLMClient(
            settings=config.effective_llm_settings(settings.llm),
            engine=engine,
            completion_fn=completion,
            cost_fn=lambda **_: 0.002,
            supports_schema_fn=lambda _model: True,
            sleep=lambda _: None,
            rng=lambda: 0.0,
        )
        return _FakeBundle(
            _FakePubMed(tracker),
            _FakePubTator(tracker),
            _FakeEuropePMC(tracker),
            llm,
            tracker,
        )

    return build


def _stable_report_payload(report: EvaluationReport) -> dict[str, Any]:
    payload = report.model_dump(mode="json")
    payload.pop("generated_at", None)
    payload["metrics"].pop("evaluation_incremental_cost_usd", None)
    for case in payload["cases"]:
        for key in (
            "run_id",
            "cached",
            "resumed",
            "incremental_cost_usd",
            "wall_time_seconds",
            "dossier_json_path",
            "dossier_markdown_path",
        ):
            case.pop(key, None)
    return payload


def test_offline_swanson_benchmark_and_cached_report(engine: Engine, tmp_path: Any) -> None:
    completion = _DynamicCompletion()
    tracker = _Tracker()
    output_dir = tmp_path / "evaluation"
    runner = EvaluationRunner(
        engine=engine,
        settings=Settings(_env_file=None),
        output_dir=output_dir,
        k=5,
        clients_factory=_factory(completion, tracker),
    )

    report = runner.run()

    assert report.schema_version == "eval-v1"
    assert report.k == 5
    metrics = report.metrics
    assert metrics.total_cases == 3
    assert metrics.completed_cases == 3
    assert metrics.failed_cases == 0
    assert metrics.positive_completed == 2
    assert metrics.negative_completed == 1
    assert metrics.recovery_at_k == pytest.approx(1.0)
    assert metrics.per_case_recovery_at_k == {
        "fish_oil_raynaud_1986": True,
        "magnesium_migraine_1988": True,
    }
    assert metrics.mean_first_hit_rank == pytest.approx(1.0)
    assert metrics.mean_concept_recall_at_k == pytest.approx(0.2)
    assert metrics.citations_checked == 6
    assert metrics.citation_valid_count == 6
    assert metrics.citation_validity == pytest.approx(1.0)
    assert metrics.traceability_rate == pytest.approx(1.0)
    assert metrics.novelty_false_positive_rate == pytest.approx(0.0)
    assert metrics.novelty_false_positive_cases == []
    assert metrics.total_llm_calls == 9
    assert metrics.total_input_tokens == 90
    assert metrics.total_output_tokens == 45
    assert metrics.total_cost_usd == pytest.approx(0.018)
    assert metrics.mean_cost_per_completed_case_usd == pytest.approx(0.006)
    assert metrics.evaluation_incremental_cost_usd == pytest.approx(0.018)
    assert len(completion.calls) == 9

    by_id = {case.case_id: case for case in report.cases}
    assert set(by_id) == {
        "fish_oil_raynaud_1986",
        "magnesium_migraine_1988",
        "aspirin_headache_control",
    }
    for case_id in ("fish_oil_raynaud_1986", "magnesium_migraine_1988"):
        case = by_id[case_id]
        assert case.status == "completed"
        assert case.recovery_at_k is True
        assert case.first_hit_rank == 1
        assert case.concept_recall_at_k == pytest.approx(0.2)
        assert len(case.golden_concepts_in_corpus) == 1
        assert len(case.unmatched_golden_concepts) == 4
        assert case.citation_validity == pytest.approx(1.0)
        assert case.citations_traceable is True
        assert case.novelty_status == "novel"
        assert case.novelty_false_positive is None
        assert case.config_hash is not None and len(case.config_hash) == 64
        assert case.hypothesis is not None
        assert case.dossier_json_path is not None and case.dossier_markdown_path is not None
        assert case.verification["synthesis_passed"] is True
        assert case.verification["protocol_passed"] is True
    assert by_id["fish_oil_raynaud_1986"].golden_concepts_in_corpus == ["thromboxane"]
    assert by_id["magnesium_migraine_1988"].golden_concepts_in_corpus == ["serotonin"]

    control = by_id["aspirin_headache_control"]
    assert control.status == "completed"
    assert control.recovery_at_k is None
    assert control.novelty_false_positive is False
    assert control.novelty_status == "semi_novel"
    assert control.disjointness["direct_cooccurrence_count"] == 1
    assert control.disjointness["status"] == "connected"
    assert control.golden_concepts_in_corpus == []

    json_path = output_dir / "evaluation_report.json"
    markdown_path = output_dir / "evaluation_report.md"
    assert json_path.exists()
    assert markdown_path.exists()
    assert EvaluationReport.model_validate_json(json_path.read_text()) == report
    markdown = markdown_path.read_text()
    for expected in [
        "# Synapse Evaluation Report",
        "## Summary Metrics",
        "## Per-Case Results",
        "## Metric Definitions",
        "fish_oil_raynaud_1986",
        "magnesium_migraine_1988",
        "aspirin_headache_control",
        "Recovery@5",
        "Novelty false-positive rate",
        "Reproducibility hash",
    ]:
        assert expected in markdown

    # Cached rerun: no new client/LLM calls, same reproducibility hash and stable payload.
    builds = tracker.client_builds
    search_calls = tracker.pubmed_search_calls
    fetch_calls = tracker.pubmed_fetch_calls
    pubtator_calls = tracker.pubtator_calls
    completion_calls = len(completion.calls)

    second = runner.run()

    assert second.metrics.evaluation_incremental_cost_usd == pytest.approx(0.0)
    assert all(case.cached is True for case in second.cases)
    assert second.metrics.recovery_at_k == report.metrics.recovery_at_k
    assert second.metrics.citation_validity == report.metrics.citation_validity
    assert second.reproducibility_hash == report.reproducibility_hash
    assert _stable_report_payload(second) == _stable_report_payload(report)
    assert tracker.client_builds == builds
    assert tracker.pubmed_search_calls == search_calls
    assert tracker.pubmed_fetch_calls == fetch_calls
    assert tracker.pubtator_calls == pubtator_calls
    assert len(completion.calls) == completion_calls
    assert EvaluationReport.model_validate_json(json_path.read_text()) == second


def test_evaluation_isolates_case_failure(engine: Engine, tmp_path: Any) -> None:
    completion = _DynamicCompletion(fail_keyword="magnesium")
    tracker = _Tracker()
    runner = EvaluationRunner(
        engine=engine,
        settings=Settings(_env_file=None),
        output_dir=tmp_path / "evaluation",
        k=5,
        clients_factory=_factory(completion, tracker),
    )

    report = runner.run()

    assert report.metrics.completed_cases == 2
    assert report.metrics.failed_cases == 1
    assert report.metrics.positive_completed == 1
    assert report.metrics.recovery_at_k == pytest.approx(1.0)
    by_id = {case.case_id: case for case in report.cases}
    failed = by_id["magnesium_migraine_1988"]
    assert failed.status == "failed"
    assert failed.error is not None
    assert "synthesis" in failed.error
    assert failed.recovery_at_k is None
    assert by_id["fish_oil_raynaud_1986"].recovery_at_k is True
    assert report.metrics.case_success_rate == pytest.approx(2 / 3)
    assert (tmp_path / "evaluation" / "evaluation_report.json").exists()
