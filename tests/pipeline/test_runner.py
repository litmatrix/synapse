"""Tests for the resumable, cached pipeline runner."""

from __future__ import annotations

import copy
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.engine import Engine

from synapse.cancellation import CancellationToken, PipelineCancelledError
from synapse.clients.llm import LLMClient
from synapse.clients.models import (
    CitationRecord,
    EntityMention,
    PubMedArticle,
    PubMedSearchResult,
)
from synapse.config import Settings
from synapse.core.audit import (
    AUDIT_BUNDLE_FILENAME,
    load_audit_bundle,
    verify_audit_bundle_file,
    verify_pipeline_run_audit,
)
from synapse.core.claims import ClaimKnowledge
from synapse.core.dossier import (
    CellLineChoice,
    ControlArm,
    DoseArm,
    ExperimentalProtocol,
    FalsificationCriterion,
    ProtocolModel,
    Readout,
)
from synapse.core.queries import RetrievalConstraints
from synapse.core.seeds import RetrievalMode, SeedExpansionConstraints
from synapse.core.synthesis import (
    ChainStep,
    CritiqueOutput,
    EvidenceQuote,
    SynthesisOutput,
)
from synapse.db.base import EntityType, RunStatus
from synapse.db.engine import session_scope
from synapse.db.models import Run
from synapse.db.repositories import (
    HypothesisRepository,
    LLMCallRepository,
    RunRepository,
)
from synapse.domains import registry as domain_registry
from synapse.domains.biomedical import BIOMEDICAL_PROFILE
from synapse.pipeline.config import LLMRunOverrides, RunConfig
from synapse.pipeline.runner import PipelineError, PipelineRunner

BRIDGE = "MESH:B1"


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
        if "fish oil" in low and "raynaud" in low:
            return []
        if "fish oil" in low:
            return ["101", "102"]
        if "raynaud" in low:
            return ["201", "202"]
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
        specs = {
            "101": (
                "Fish oil and blood viscosity",
                "Bridge Molecule reduces blood viscosity in fish oil treated rats.",
            ),
            "102": (
                "Fish oil pilot",
                "Second Bridge lowered platelet aggregation.",
            ),
            "201": (
                "Bridge molecule in Raynaud disease",
                "Bridge Molecule is elevated in Raynaud disease.",
            ),
            "202": (
                "Raynaud disease markers",
                "Second Bridge correlates with disease severity.",
            ),
        }
        articles: list[PubMedArticle] = []
        for pmid in pmids:
            title, abstract = specs.get(pmid, (f"Paper {pmid}", f"Abstract {pmid}"))
            articles.append(
                PubMedArticle(
                    pmid=pmid,
                    title=title,
                    abstract=abstract,
                    authors=["Ada Lovelace"],
                    journal="Test Journal",
                    pub_year=1980,
                    doi=f"10.1000/{pmid}",
                )
            )
        return articles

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
    _COUNTS = {"101": 2, "102": 1, "201": 1, "202": 1}

    def __init__(self, tracker: _Tracker) -> None:
        self._tracker = tracker

    def fetch_annotations(
        self, pmids: list[str], *, chunk_size: int = 100
    ) -> dict[str, list[EntityMention]]:
        self._tracker.pubtator_calls += 1
        result: dict[str, list[EntityMention]] = {}
        for pmid in pmids:
            if pmid in self._COUNTS:
                result[pmid] = [
                    EntityMention(
                        entity_id=BRIDGE,
                        name="Bridge Molecule",
                        entity_type=EntityType.CHEMICAL,
                        mention_count=self._COUNTS[pmid],
                        sample_text="Bridge Molecule",
                        surface_forms=["Bridge Molecule"],
                    )
                ]
        return result

    def close(self) -> None:
        pass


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


def _valid_synthesis() -> SynthesisOutput:
    return SynthesisOutput(
        hypothesis="Fish oil may improve Raynaud disease by reducing Bridge Molecule.",
        bridge_entity_id=BRIDGE,
        chain=[
            ChainStep(
                step=1,
                role="A_to_B",
                from_entity="fish oil",
                to_entity="Bridge Molecule",
                direction="decreases",
                mechanism="Fish oil reduces Bridge Molecule.",
                pmids=["101"],
                confidence=0.7,
                confidence_rationale="A-side paper reports the reduction.",
                evidence_quotes=[
                    EvidenceQuote(
                        pmid="101",
                        quote="Bridge Molecule reduces blood viscosity",
                    )
                ],
            ),
            ChainStep(
                step=2,
                role="B_to_C",
                from_entity="Bridge Molecule",
                to_entity="Raynaud disease",
                direction="increases",
                mechanism="Bridge Molecule is associated with Raynaud disease.",
                pmids=["201"],
                confidence=0.6,
                confidence_rationale="C-side paper reports elevated levels.",
                evidence_quotes=[
                    EvidenceQuote(
                        pmid="201",
                        quote="Bridge Molecule is elevated in Raynaud disease",
                    )
                ],
            ),
        ],
        rationale="The two corpora link fish oil to Bridge Molecule and Bridge Molecule to disease.",
        assumptions=["Bridge Molecule is causal rather than a marker."],
        limitations=["No direct intervention study yet."],
    )


def _valid_critique() -> CritiqueOutput:
    return CritiqueOutput(
        verdict="accept",
        summary="Grounded and testable.",
        strengths=["Uses provided evidence"],
        issues=[],
        referenced_pmids=["101"],
        confidence=0.8,
    )


def _valid_protocol() -> ExperimentalProtocol:
    return ExperimentalProtocol(
        objective="Test whether fish oil lowers Bridge Molecule and improves Raynaud endpoints.",
        models=[
            ProtocolModel(
                kind="in_vivo",
                name="Mouse Raynaud model",
                rationale="Recapitulates vasospasm and permits dosing.",
                linked_steps=[1, 2],
                pmids=["101"],
            )
        ],
        cell_lines=[
            CellLineChoice(
                name="Human endothelial cells",
                rationale="Measures Bridge Molecule response in vitro.",
                linked_steps=[1],
                pmids=[],
            )
        ],
        doses=[
            DoseArm(
                context="Mouse model",
                agent="Fish oil",
                dose="300 mg/kg/day",
                route_or_exposure="oral gavage",
                schedule="4 weeks",
                rationale="Matched to prior supplementation studies.",
                linked_steps=[1],
                pmids=["101"],
            )
        ],
        controls=[
            ControlArm(
                name="Vehicle",
                kind="vehicle",
                rationale="Controls for gavage stress and oil carrier.",
                linked_steps=[1],
                pmids=[],
            )
        ],
        readouts=[
            Readout(
                name="Bridge Molecule plasma level",
                method="ELISA",
                timepoint="day 28",
                expected_effect="decrease",
                primary=True,
                rationale="Directly measures the proposed mediator.",
                linked_steps=[1],
                pmids=["101"],
            ),
            Readout(
                name="Vasoconstriction score",
                method="laser Doppler",
                timepoint="day 28",
                expected_effect="decrease",
                primary=False,
                rationale="Functional disease endpoint.",
                linked_steps=[2],
                pmids=["201"],
            ),
        ],
        falsification_criteria=[
            FalsificationCriterion(
                criterion="No change in Bridge Molecule or vasoconstriction",
                refutes_hypothesis_if="Both mediator and endpoint remain unchanged.",
                rationale="Direct test of the proposed chain.",
                linked_readouts=["Bridge Molecule plasma level"],
                linked_steps=[1, 2],
                pmids=[],
            )
        ],
        timeline=["Week 0 baseline", "Week 4 endpoint"],
        limitations=["Small pilot sample."],
    )


class _FakeCompletion:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_once_formats: set[type[Any]] = set()

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        response_format = kwargs.get("response_format")
        if not isinstance(response_format, type):
            raise RuntimeError("expected schema response_format")
        if response_format in self.fail_once_formats:
            self.fail_once_formats.remove(response_format)
            raise RuntimeError("provider down")
        if response_format is ClaimKnowledge:
            obj: Any = ClaimKnowledge(claims=[])
        elif response_format is SynthesisOutput:
            obj = _valid_synthesis()
        elif response_format is CritiqueOutput:
            obj = _valid_critique()
        elif response_format is ExperimentalProtocol:
            obj = _valid_protocol()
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


def _make_factory(completion: _FakeCompletion, tracker: _Tracker) -> Any:
    def factory(settings: Settings, engine: Engine, config: RunConfig) -> _FakeBundle:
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

    return factory


def _config(tmp_path: Any, **overrides: Any) -> RunConfig:
    params: dict[str, Any] = {
        "entity_a_text": "fish oil",
        "entity_c_text": "raynaud",
        "retrieval": RetrievalConstraints(before_year=1986, citation_check_limit=0),
        "output_dir": tmp_path / "reports",
    }
    params.update(overrides)
    return RunConfig(**params)


def _runner(engine: Engine, completion: _FakeCompletion, tracker: _Tracker) -> PipelineRunner:
    return PipelineRunner(
        engine=engine,
        settings=Settings(_env_file=None),
        clients_factory=_make_factory(completion, tracker),
        log=logging.getLogger("test.pipeline"),
    )


def test_runner_full_run_and_cached_rerun(engine: Engine, tmp_path: Any) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    config = _config(tmp_path)
    runner = _runner(engine, completion, tracker)

    result = runner.run(config)

    assert result.status == "completed"
    assert result.cached is False
    assert result.resumed is False
    assert result.hypothesis_id is not None
    assert result.hypothesis is not None
    assert "Fish oil may improve Raynaud disease" in result.hypothesis
    assert result.confidence_score is not None and result.confidence_score > 0
    assert result.novelty_score is not None and result.novelty_score > 0
    assert result.novelty_status in {"novel", "semi_novel", "known"}
    assert result.top_bridge is not None
    assert result.top_bridge["entity_id"] == BRIDGE
    assert result.stages == {
        "retrieval": "completed",
        "entity_extraction": "completed",
        "claim_extraction": "completed",
        "bridge_scoring": "completed",
        "synthesis": "completed",
        "dossier": "completed",
    }
    assert result.json_path is not None and result.json_path.exists()
    assert result.markdown_path is not None and result.markdown_path.exists()
    assert result.json_path.parent == tmp_path / "reports" / result.run_id
    assert result.markdown_path.parent == tmp_path / "reports" / result.run_id
    assert result.llm_usage["calls"] == 3
    assert len(completion.calls) == 3
    assert tracker.client_builds == 1
    assert tracker.client_closes == 1
    assert tracker.pubmed_search_calls >= 3
    assert tracker.pubmed_fetch_calls == 1
    assert tracker.pubtator_calls == 1

    json_bytes = result.json_path.read_bytes()
    markdown_bytes = result.markdown_path.read_bytes()
    with session_scope(engine) as session:
        run = RunRepository(session).get(result.run_id)
        assert run is not None
        assert run.status is RunStatus.COMPLETED
        assert run.config_hash == config.fingerprint()
        assert run.manifest["pipeline"]["status"] == "completed"
        assert run.manifest["pipeline"]["config_hash"] == config.fingerprint()
        for stage in result.stages:
            assert run.manifest["pipeline"]["stages"][stage]["status"] == "completed"
            assert run.manifest["pipeline"]["stages"][stage]["attempts"] == 1
        assert run.manifest["dossier"]["status"] == "completed"
        assert run.manifest["claim_extraction"]["status"] == "completed"
        assert run.manifest["claim_extraction"]["enabled"] is False
        assert run.manifest["claim_extraction"]["skip_reason"] == "disabled"
        hypotheses = HypothesisRepository(session).list_for_run(result.run_id)
        assert len(hypotheses) == 1
        assert hypotheses[0].confidence_score == result.confidence_score
        assert hypotheses[0].dossier is not None
        assert hypotheses[0].dossier["schema_version"] == "dossier-v1"
        assert len(LLMCallRepository(session).list_for_run(result.run_id)) == 3

    # Cached rerun: no client factory, no HTTP/LLM calls, identical files.
    search_calls = tracker.pubmed_search_calls
    pubtator_calls = tracker.pubtator_calls
    builds = tracker.client_builds
    completion_calls = len(completion.calls)

    cached = runner.run(config)

    assert cached.cached is True
    assert cached.resumed is False
    assert cached.run_id == result.run_id
    assert cached.hypothesis_id == result.hypothesis_id
    assert cached.json_path.read_bytes() == json_bytes
    assert cached.markdown_path.read_bytes() == markdown_bytes
    assert tracker.client_builds == builds
    assert tracker.pubmed_search_calls == search_calls
    assert tracker.pubtator_calls == pubtator_calls
    assert len(completion.calls) == completion_calls

    # Different output directory reuses the same dossier and only writes files.
    other_config = _config(tmp_path / "other")
    assert other_config.fingerprint() == config.fingerprint()
    relocated = runner.run(other_config)
    assert relocated.cached is True
    assert relocated.run_id == result.run_id
    assert relocated.json_path.parent == tmp_path / "other" / "reports" / result.run_id
    assert relocated.json_path.read_bytes() == json_bytes
    assert relocated.markdown_path.read_bytes() == markdown_bytes
    assert tracker.client_builds == builds
    assert len(completion.calls) == completion_calls


def test_runner_writes_and_verifies_audit_bundle_for_fresh_cached_and_relocated_runs(
    engine: Engine, tmp_path: Any
) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    config = _config(tmp_path)
    runner = _runner(engine, completion, tracker)

    result = runner.run(config)

    bundle_path = tmp_path / "reports" / result.run_id / AUDIT_BUNDLE_FILENAME
    assert bundle_path.is_file()
    with session_scope(engine) as session:
        run = RunRepository(session).get(result.run_id)
        assert run is not None
        assert run.audit_bundle_path == str(bundle_path.resolve())
        assert run.audit_bundle_hash is not None and len(run.audit_bundle_hash) == 64
        assert run.audit_bundle_schema_version == "audit-bundle-v1"
    bundle = load_audit_bundle(bundle_path)
    assert bundle.subject.id == result.run_id
    assert bundle.subject.status == "completed"
    assert bundle.config.hash_source == "pipeline_run_fingerprint"
    assert bundle.config.config_hash == config.fingerprint()
    assert bundle.config.sanitized_config["entity_a_text"] == "fish oil"
    assert "output_dir" not in bundle.config.sanitized_config
    assert bundle.evidence.by_kind["chain_quote"] == 2
    assert bundle.evidence.by_kind["protocol_pmid"] == 4
    assert bundle.evidence.by_kind["citation"] == 2
    assert bundle.inputs.items
    assert all(item.kind == "paper" for item in bundle.inputs.items)
    report = verify_pipeline_run_audit(engine, result.run_id)
    assert report.verified is True
    assert "db_consistency" in report.checks

    original_bytes = bundle_path.read_bytes()
    cached = runner.run(config)
    assert cached.cached is True
    assert bundle_path.read_bytes() == original_bytes

    other_config = _config(tmp_path / "other")
    relocated = runner.run(other_config)
    assert relocated.cached is True
    relocated_bundle_path = tmp_path / "other" / "reports" / result.run_id / AUDIT_BUNDLE_FILENAME
    assert relocated_bundle_path.read_bytes() == original_bytes
    with session_scope(engine) as session:
        run = RunRepository(session).get(result.run_id)
        assert run is not None
        assert run.audit_bundle_path == str(relocated_bundle_path.resolve())
    report = verify_pipeline_run_audit(engine, result.run_id)
    assert report.verified is True

    # Tampering with a dossier artifact fails; a cached rerun rematerializes and repairs it.
    markdown_path = relocated_bundle_path.parent / "dossier.md"
    original_markdown = markdown_path.read_bytes()
    markdown_path.write_bytes(original_markdown.replace(b"Fish oil", b"Tamper!"))
    tampered = verify_audit_bundle_file(
        relocated_bundle_path,
        artifact_root=relocated_bundle_path.parent,
        engine=engine,
    )
    assert tampered.verified is False
    assert "artifact_hash_mismatch" in tampered.error_codes

    repaired = runner.run(other_config)
    assert repaired.cached is True
    assert markdown_path.read_bytes() == original_markdown
    assert verify_pipeline_run_audit(engine, result.run_id).verified is True


def test_audit_db_consistency_detects_config_manifest_and_metadata_tamper(
    engine: Engine, tmp_path: Any
) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    config = _config(tmp_path)
    runner = _runner(engine, completion, tracker)
    result = runner.run(config)
    bundle_path = tmp_path / "reports" / result.run_id / AUDIT_BUNDLE_FILENAME
    original_bundle_bytes = bundle_path.read_bytes()
    with session_scope(engine) as session:
        run = RunRepository(session).get(result.run_id)
        assert run is not None
        original_config_hash = run.config_hash
        original_manifest = run.manifest
        original_audit_hash = run.audit_bundle_hash

    with session_scope(engine) as session:
        run = RunRepository(session).get(result.run_id)
        assert run is not None
        run.config_hash = "0" * 64
    report = verify_pipeline_run_audit(engine, result.run_id)
    assert "config_hash_mismatch" in report.error_codes

    with session_scope(engine) as session:
        run = RunRepository(session).get(result.run_id)
        assert run is not None
        run.config_hash = original_config_hash
        manifest = copy.deepcopy(original_manifest)
        manifest["dossier"]["artifacts"]["json_sha256"] = "0" * 64
        run.manifest = manifest
    report = verify_pipeline_run_audit(engine, result.run_id)
    assert "db_manifest_hash_mismatch" in report.error_codes

    with session_scope(engine) as session:
        run = RunRepository(session).get(result.run_id)
        assert run is not None
        run.manifest = copy.deepcopy(original_manifest)
        run.audit_bundle_hash = "0" * 64
    report = verify_pipeline_run_audit(engine, result.run_id)
    assert "db_bundle_metadata_mismatch" in report.error_codes
    assert bundle_path.read_bytes() == original_bundle_bytes
    assert original_audit_hash is not None


def test_runner_rematerializes_missing_artifacts_without_llm(engine: Engine, tmp_path: Any) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    config = _config(tmp_path)
    runner = _runner(engine, completion, tracker)
    first = runner.run(config)
    assert first.json_path is not None and first.markdown_path is not None
    json_bytes = first.json_path.read_bytes()
    markdown_bytes = first.markdown_path.read_bytes()
    first.markdown_path.unlink()
    first.json_path.unlink()
    builds = tracker.client_builds
    calls = len(completion.calls)

    cached = runner.run(config)

    assert cached.cached is True
    assert cached.json_path.read_bytes() == json_bytes
    assert cached.markdown_path.read_bytes() == markdown_bytes
    assert tracker.client_builds == builds
    assert len(completion.calls) == calls


def test_runner_resumes_failed_stage_and_skips_completed(engine: Engine, tmp_path: Any) -> None:
    completion = _FakeCompletion()
    completion.fail_once_formats.add(SynthesisOutput)
    tracker = _Tracker()
    config = _config(tmp_path)
    runner = _runner(engine, completion, tracker)

    with pytest.raises(PipelineError) as exc_info:
        runner.run(config)

    error = exc_info.value
    assert error.stage == "synthesis"
    failed_run_id = error.run_id
    search_calls = tracker.pubmed_search_calls
    fetch_calls = tracker.pubmed_fetch_calls
    pubtator_calls = tracker.pubtator_calls

    with session_scope(engine) as session:
        run = RunRepository(session).get(failed_run_id)
        assert run is not None
        assert run.status is RunStatus.FAILED
        assert run.error is not None
        pipeline = run.manifest["pipeline"]
        assert pipeline["status"] == "failed"
        assert pipeline["stages"]["retrieval"]["status"] == "completed"
        assert pipeline["stages"]["entity_extraction"]["status"] == "completed"
        assert pipeline["stages"]["claim_extraction"]["status"] == "completed"
        assert pipeline["stages"]["bridge_scoring"]["status"] == "completed"
        assert pipeline["stages"]["synthesis"]["status"] == "failed"
        assert pipeline["stages"]["synthesis"]["attempts"] == 1
        assert pipeline["stages"]["dossier"]["status"] == "pending"
        assert HypothesisRepository(session).list_for_run(failed_run_id) == []

    resumed = runner.run(config)

    assert resumed.resumed is True
    assert resumed.cached is False
    assert resumed.run_id == failed_run_id
    assert resumed.stages["synthesis"] == "completed"
    assert resumed.stages["dossier"] == "completed"
    assert tracker.pubmed_search_calls == search_calls
    assert tracker.pubmed_fetch_calls == fetch_calls
    assert tracker.pubtator_calls == pubtator_calls
    with session_scope(engine) as session:
        run = RunRepository(session).get(failed_run_id)
        assert run is not None
        assert run.status is RunStatus.COMPLETED
        pipeline = run.manifest["pipeline"]
        assert pipeline["status"] == "completed"
        assert pipeline["stages"]["retrieval"]["attempts"] == 1
        assert pipeline["stages"]["entity_extraction"]["attempts"] == 1
        assert pipeline["stages"]["claim_extraction"]["attempts"] == 1
        assert pipeline["stages"]["bridge_scoring"]["attempts"] == 1
        assert pipeline["stages"]["synthesis"]["attempts"] == 2
        assert pipeline["stages"]["synthesis"]["error"] is None
        assert pipeline["stages"]["dossier"]["attempts"] == 1
        calls = LLMCallRepository(session).list_for_run(failed_run_id)
        assert len(calls) == 4
        assert sum(1 for call in calls if call.error is not None) == 1


def test_runner_cancellation_marks_run_cancelled_and_resumes(engine: Engine, tmp_path: Any) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    config = _config(tmp_path)
    runner = _runner(engine, completion, tracker)
    token = CancellationToken()
    token.cancel()

    with pytest.raises(PipelineCancelledError) as exc_info:
        runner.run(config, cancel_token=token)

    cancelled = exc_info.value
    assert cancelled.run_id is not None
    assert cancelled.stage == "retrieval"
    run_id = cancelled.run_id
    assert len(completion.calls) == 0
    with session_scope(engine) as session:
        run = RunRepository(session).get(run_id)
        assert run is not None
        assert run.status is RunStatus.CANCELLED
        assert run.error is not None
        assert "cancelled" in run.error.lower()
        pipeline = run.manifest["pipeline"]
        assert pipeline["status"] == "cancelled"
        assert pipeline["stages"]["retrieval"]["status"] == "pending"
        assert LLMCallRepository(session).list_for_run(run_id) == []

    resumed = runner.run(config)

    assert resumed.resumed is True
    assert resumed.run_id == run_id
    assert resumed.stages == {
        "retrieval": "completed",
        "entity_extraction": "completed",
        "claim_extraction": "completed",
        "bridge_scoring": "completed",
        "synthesis": "completed",
        "dossier": "completed",
    }
    assert len(completion.calls) == 3
    with session_scope(engine) as session:
        run = RunRepository(session).get(run_id)
        assert run is not None
        assert run.status is RunStatus.COMPLETED
        assert run.manifest["pipeline"]["status"] == "completed"


def test_runner_uses_configured_domain_profile(
    engine: Engine, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = BIOMEDICAL_PROFILE.model_copy(
        update={
            "name": "runner-custom",
            "version": "9",
            "concepts": BIOMEDICAL_PROFILE.concepts.model_copy(
                update={
                    "id": "runner-concepts",
                    "version": "9",
                }
            ),
            "claims": BIOMEDICAL_PROFILE.claims.model_copy(
                update={"id": "runner-claims", "version": "9"}
            ),
            "validation": BIOMEDICAL_PROFILE.validation.model_copy(
                update={
                    "id": "runner-protocol",
                    "version": "runner-protocol-v9",
                    "system_prompt": "Runner custom validation prompt.",
                }
            ),
            "scoring": BIOMEDICAL_PROFILE.scoring.model_copy(
                update={
                    "confidence_rubric_version": "runner-confidence-v9",
                    "novelty_rubric_version": "runner-novelty-v9",
                }
            ),
        }
    )
    monkeypatch.setitem(domain_registry._PROFILES, "runner-custom", profile)
    completion = _FakeCompletion()
    tracker = _Tracker()
    config = _config(tmp_path, domain_profile="runner-custom")
    runner = _runner(engine, completion, tracker)

    result = runner.run(config)

    assert result.status == "completed"
    with session_scope(engine) as session:
        run = RunRepository(session).get(result.run_id)
        assert run is not None
        assert run.manifest["pipeline"]["domain_profile"] == "runner-custom"
        assert run.manifest["pipeline"]["domain_profile_version"] == "9"
        assert run.manifest["entity_extraction"]["concept_schema"]["id"] == "runner-concepts"
        assert run.manifest["bridge_scoring"]["concept_schema"]["id"] == "runner-concepts"
        hypotheses = HypothesisRepository(session).list_for_run(result.run_id)
        assert len(hypotheses) == 1
        dossier = hypotheses[0].dossier
        assert dossier is not None
        assert dossier["provenance"]["domain_profile"] == "runner-custom"
        assert dossier["provenance"]["prompt_versions"]["protocol"] == "runner-protocol-v9"
        assert dossier["provenance"]["rubrics"]["confidence"] == "runner-confidence-v9"
        assert dossier["provenance"]["rubrics"]["novelty"] == "runner-novelty-v9"
    assert "Runner custom validation prompt." in completion.calls[2]["messages"][0]["content"]


def test_runner_emits_structured_progress_events(engine: Engine, tmp_path: Any) -> None:
    from synapse.pipeline.progress import PipelineProgressEvent

    completion = _FakeCompletion()
    tracker = _Tracker()
    config = _config(tmp_path)
    runner = _runner(engine, completion, tracker)
    events: list[PipelineProgressEvent] = []

    result = runner.run(config, progress_callback=events.append)

    assert events[0].kind == "run_created"
    assert events[0].run_id == result.run_id
    assert events[0].message.startswith("Created run")
    started = [event.stage for event in events if event.kind == "stage_started"]
    completed = [event.stage for event in events if event.kind == "stage_completed"]
    assert started == [
        "retrieval",
        "entity_extraction",
        "claim_extraction",
        "bridge_scoring",
        "synthesis",
        "dossier",
    ]
    assert completed == started
    assert all(
        event.data.get("duration_seconds") is not None
        for event in events
        if event.kind == "stage_completed"
    )
    assert any(event.message == "Writing dossier artifacts" for event in events)
    assert events[-1].kind == "run_completed"
    assert events[-1].run_id == result.run_id

    cached_events: list[PipelineProgressEvent] = []
    cached = runner.run(config, progress_callback=cached_events.append)
    assert cached.cached is True
    assert [event.kind for event in cached_events] == ["run_cached", "run_completed"]


def test_runner_seed_paper_and_hybrid_modes(engine: Engine, tmp_path: Any) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    runner = _runner(engine, completion, tracker)
    no_expansion = SeedExpansionConstraints(directions=frozenset())

    seed_config = RunConfig(
        retrieval_mode=RetrievalMode.SEED_PAPERS,
        seed_papers_a=("101",),  # type: ignore[arg-type]
        seed_papers_c=("201",),  # type: ignore[arg-type]
        seed_expansion=no_expansion,
        retrieval=RetrievalConstraints(citation_check_limit=0),
        output_dir=tmp_path / "seed_reports",
    )
    seeded = runner.run(seed_config)

    assert seeded.status == "completed"
    assert seeded.stages["retrieval"] == "completed"
    assert seeded.stages["dossier"] == "completed"
    assert seeded.hypothesis is not None
    assert tracker.pubmed_search_calls == 0
    assert tracker.pubmed_fetch_calls == 1
    assert tracker.client_builds == 1
    with session_scope(engine) as session:
        run = RunRepository(session).get(seeded.run_id)
        assert run is not None
        assert run.entity_a_text == "Seed literature A"
        assert run.manifest["retrieval_mode"] == "seed_papers"
        assert run.manifest["entity_a"]["included_pmids"] == ["101"]
        assert run.manifest["entity_c"]["included_pmids"] == ["201"]
        assert run.manifest["disjointness"]["direct_cooccurrence_checked"] is False
        assert run.manifest["retrieval_warnings"] == []

    cached = runner.run(seed_config)
    assert cached.cached is True
    assert tracker.client_builds == 1

    hybrid_config = RunConfig(
        entity_a_text="fish oil",
        entity_c_text="raynaud",
        retrieval_mode=RetrievalMode.HYBRID,
        seed_papers_a=("102",),  # type: ignore[arg-type]
        seed_papers_c=("202",),  # type: ignore[arg-type]
        seed_expansion=no_expansion,
        retrieval=RetrievalConstraints(citation_check_limit=0),
        output_dir=tmp_path / "hybrid_reports",
    )
    hybrid = runner.run(hybrid_config)

    assert hybrid.status == "completed"
    assert hybrid.run_id != seeded.run_id
    assert tracker.pubmed_search_calls >= 3
    assert tracker.client_builds == 2
    with session_scope(engine) as session:
        run = RunRepository(session).get(hybrid.run_id)
        assert run is not None
        assert run.manifest["retrieval_mode"] == "hybrid"
        assert run.manifest["entity_a"]["seed_pmids"] == ["102"]
        assert run.manifest["entity_c"]["seed_pmids"] == ["202"]
        assert run.manifest["disjointness"]["direct_cooccurrence_checked"] is True


def test_runner_budget_cap_and_resume_with_higher_budget(engine: Engine, tmp_path: Any) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    low_budget = _config(tmp_path, llm=LLMRunOverrides(max_calls=1))
    runner = _runner(engine, completion, tracker)

    with pytest.raises(PipelineError) as exc_info:
        runner.run(low_budget)
    assert exc_info.value.stage == "synthesis"
    run_id = exc_info.value.run_id

    with session_scope(engine) as session:
        run = session.get(Run, run_id)
        assert run is not None
        assert run.status is RunStatus.FAILED
        assert run.manifest["synthesis"]["status"] == "failed"
        assert "budget" in run.manifest["synthesis"]["error"].lower()

    higher_budget = _config(tmp_path, llm=LLMRunOverrides(max_calls=10))
    assert higher_budget.fingerprint() == low_budget.fingerprint()

    resumed = runner.run(higher_budget)

    assert resumed.resumed is True
    assert resumed.run_id == run_id
    assert resumed.stages["dossier"] == "completed"


def test_runner_force_and_explicit_resume_validation(engine: Engine, tmp_path: Any) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    config = _config(tmp_path)
    runner = _runner(engine, completion, tracker)
    first = runner.run(config)

    forced = runner.run(config, force=True)
    assert forced.cached is False
    assert forced.run_id != first.run_id
    assert tracker.client_builds == 2

    with pytest.raises(LookupError):
        runner.run(config, resume_run_id="missing")

    completed_resume = runner.run(config, resume_run_id=first.run_id)
    assert completed_resume.cached is True
    assert completed_resume.run_id == first.run_id

    changed = _config(tmp_path, entity_c_text="migraine")
    with pytest.raises(ValueError, match="config hash"):
        runner.run(changed, resume_run_id=first.run_id)

    completion.fail_once_formats.add(ExperimentalProtocol)
    with pytest.raises(PipelineError):
        runner.run(config, force=True)
    with session_scope(engine) as session:
        runs = RunRepository(session).find_by_config_hash(config.fingerprint())
        failed = next(run for run in runs if run.status is RunStatus.FAILED)
        failed_id = failed.id
    explicit = runner.run(config, resume_run_id=failed_id)
    assert explicit.resumed is True
    assert explicit.run_id == failed_id
    assert explicit.stages["dossier"] == "completed"
