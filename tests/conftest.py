"""Shared pytest fixtures."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from synapse.config import get_settings


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run every test from a temp cwd without ambient SYNAPSE_ variables."""
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith("SYNAPSE_"):
            monkeypatch.delenv(key, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class _DashboardTracker:
    def __init__(self) -> None:
        self.client_builds = 0
        self.client_closes = 0
        self.pubmed_search_calls = 0
        self.pubmed_fetch_calls = 0
        self.pubtator_calls = 0
        self.europepmc_calls = 0


class _DashboardPubMed:
    _IDS = {
        "fish oil": ["101", "102"],
        "raynaud": ["201", "202"],
        "magnesium": ["301", "302"],
        "migraine": ["401", "402"],
    }

    def __init__(self, tracker: _DashboardTracker) -> None:
        self._tracker = tracker

    @staticmethod
    def _ids(term: str) -> list[str]:
        low = term.lower()
        if "fish oil" in low and "raynaud" in low:
            return []
        if "magnesium" in low and "migraine" in low:
            return []
        for key, ids in _DashboardPubMed._IDS.items():
            if key in low:
                return ids
        return []

    def count(self, term: str, **kwargs: object) -> int:
        return len(self._ids(term))

    def search(
        self,
        term: str,
        *,
        retmax: int = 500,
        retstart: int = 0,
        **kwargs: object,
    ) -> object:
        from synapse.clients.models import PubMedSearchResult

        self._tracker.pubmed_search_calls += 1
        ids = self._ids(term)
        window = [] if retmax == 0 else ids[retstart : retstart + retmax]
        return PubMedSearchResult(count=len(ids), pmids=window)

    def fetch(self, pmids: list[str], **kwargs: object) -> list[object]:
        from synapse.clients.models import PubMedArticle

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


class _DashboardEuropePMC:
    def __init__(self, tracker: _DashboardTracker) -> None:
        self._tracker = tracker

    def citations(self, pmid: str, **kwargs: object) -> list[object]:
        self._tracker.europepmc_calls += 1
        return []

    def references(self, pmid: str, **kwargs: object) -> list[object]:
        self._tracker.europepmc_calls += 1
        return []

    def close(self) -> None:
        pass


class _DashboardPubTator:
    _BRIDGES = {
        "101": ("MESH:D013931", "Thromboxane"),
        "102": ("MESH:D013931", "Thromboxane"),
        "201": ("MESH:D013931", "Thromboxane"),
        "202": ("MESH:D013931", "Thromboxane"),
        "301": ("MESH:D012701", "Serotonin"),
        "302": ("MESH:D012701", "Serotonin"),
        "401": ("MESH:D012701", "Serotonin"),
        "402": ("MESH:D012701", "Serotonin"),
    }

    def __init__(self, tracker: _DashboardTracker) -> None:
        self._tracker = tracker

    def fetch_annotations(
        self, pmids: list[str], *, chunk_size: int = 100
    ) -> dict[str, list[object]]:
        from synapse.clients.models import EntityMention
        from synapse.db.base import EntityType

        self._tracker.pubtator_calls += 1
        result: dict[str, list[object]] = {}
        for pmid in pmids:
            bridge = self._BRIDGES.get(pmid)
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


class _DashboardCompletion:
    def __init__(
        self,
        *,
        fail_keyword: str | None = None,
        before_call: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        self.calls: list[dict[str, object]] = []
        self.fail_keyword = fail_keyword
        self.before_call = before_call

    @staticmethod
    def _content(messages: list[dict[str, object]]) -> str:
        return "\n".join(str(message.get("content", "")) for message in messages)

    @staticmethod
    def _allowed_pmids(content: str) -> tuple[str, str]:
        import re

        a_match = re.search(r"A-side allowed PMIDs: (\S+)", content)
        c_match = re.search(r"C-side allowed PMIDs: (\S+)", content)
        if a_match is None or c_match is None:
            raise RuntimeError("missing allowed PMIDs in prompt")
        return a_match.group(1).rstrip(",;"), c_match.group(1).rstrip(",;")

    def __call__(self, **kwargs: object) -> object:
        import re
        from types import SimpleNamespace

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

        self.calls.append(kwargs)
        if self.before_call is not None:
            self.before_call(kwargs)
        response_format = kwargs.get("response_format")
        content = self._content(kwargs.get("messages", []))  # type: ignore[arg-type]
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
            bridge_id = bridge_match.group(1).rstrip("|")
            quote = "This study measured the bridge."
            obj: object = SynthesisOutput(
                hypothesis=f"{a_pmid}/{c_pmid} pathway through {bridge_id} may be causal.",
                bridge_entity_id=bridge_id,
                chain=[
                    ChainStep(
                        step=1,
                        role="A_to_B",
                        from_entity="fish oil",
                        to_entity=bridge_id,
                        direction="decreases",
                        mechanism="Fish oil reduces the bridge entity.",
                        pmids=[a_pmid],
                        confidence=0.7,
                        confidence_rationale="A-side evidence.",
                        evidence_quotes=[EvidenceQuote(pmid=a_pmid, quote=quote)],
                    ),
                    ChainStep(
                        step=2,
                        role="B_to_C",
                        from_entity=bridge_id,
                        to_entity="Raynaud disease",
                        direction="increases",
                        mechanism="Bridge entity drives the disease endpoint.",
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
            obj = ExperimentalProtocol(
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
                        agent="Fish oil",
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
        else:
            raise RuntimeError(f"unexpected response format: {response_format}")
        message = SimpleNamespace(content=obj.model_dump_json(), parsed=None)  # type: ignore[union-attr]
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=usage,
            model="fake-model",
            _hidden_params={"custom_llm_provider": "fake"},
        )


class _DashboardBundle:
    def __init__(
        self,
        pubmed: _DashboardPubMed,
        pubtator: _DashboardPubTator,
        europepmc: _DashboardEuropePMC,
        llm: object,
        tracker: _DashboardTracker,
    ) -> None:
        self.pubmed = pubmed
        self.pubtator = pubtator
        self.europepmc = europepmc
        self.llm = llm
        self._tracker = tracker

    def close(self) -> None:
        self._tracker.client_closes += 1


class PipelineFakes:
    """Deterministic fake pipeline clients and call trackers for dashboard tests."""

    def __init__(
        self,
        *,
        fail_keyword: str | None = None,
        before_completion_call: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        from synapse.clients.llm import LLMClient

        self.completion = _DashboardCompletion(
            fail_keyword=fail_keyword,
            before_call=before_completion_call,
        )
        self.tracker = _DashboardTracker()
        completion = self.completion
        tracker = self.tracker

        def factory(settings: object, engine: object, config: object) -> _DashboardBundle:
            tracker.client_builds += 1
            llm = LLMClient(
                settings=config.effective_llm_settings(settings.llm),  # type: ignore[attr-defined]
                engine=engine,  # type: ignore[arg-type]
                completion_fn=completion,
                cost_fn=lambda **_: 0.002,
                supports_schema_fn=lambda _model: True,
                sleep=lambda _: None,
                rng=lambda: 0.0,
            )
            return _DashboardBundle(
                _DashboardPubMed(tracker),
                _DashboardPubTator(tracker),
                _DashboardEuropePMC(tracker),
                llm,
                tracker,
            )

        self.factory = factory


@pytest.fixture
def pipeline_fakes():
    def build(
        *,
        fail_keyword: str | None = None,
        before_completion_call: Callable[[dict[str, object]], None] | None = None,
    ) -> PipelineFakes:
        return PipelineFakes(
            fail_keyword=fail_keyword,
            before_completion_call=before_completion_call,
        )

    return build
