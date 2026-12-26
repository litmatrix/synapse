"""Tests for Stage 5 scoring, protocol generation, dossier rendering, and persistence."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.engine import Engine

from synapse.clients.llm import LLMClient
from synapse.config import LLMSettings
from synapse.core.dossier import (
    PROTOCOL_PROMPT_VERSION,
    CellLineChoice,
    ControlArm,
    DoseArm,
    Dossier,
    DossierConstraints,
    DossierStage,
    ExperimentalProtocol,
    FalsificationCriterion,
    ProtocolModel,
    ProtocolVerificationError,
    Readout,
    build_protocol_messages,
    build_protocol_repair_messages,
    build_warnings,
    render_dossier_markdown,
    resolve_dossier_thresholds,
    verify_protocol,
)
from synapse.core.scoring import (
    CONFIDENCE_RUBRIC_VERSION,
    NOVELTY_RUBRIC_VERSION,
)
from synapse.core.synthesis import (
    ChainStep,
    CriticIssue,
    CritiqueOutput,
    EvidenceQuote,
    SynthesisOutput,
    VerificationContext,
    VerificationError,
    VerificationReport,
)
from synapse.db.base import (
    EntityType,
    MentionSource,
    NoveltyStatus,
    PaperSource,
    RunPaperSide,
    RunStatus,
)
from synapse.db.engine import session_scope
from synapse.db.models import Run
from synapse.db.repositories import (
    BridgeRecord,
    BridgeRepository,
    EntityRepository,
    HypothesisRepository,
    LLMCallRepository,
    MentionRepository,
    PaperRepository,
    RunRepository,
)
from synapse.domains.base import ScoringThresholds, scoring_profile_hash
from synapse.domains.biomedical import BIOMEDICAL_PROFILE

BRIDGE = "MESH:B1"


def _synthesis_output() -> SynthesisOutput:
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


def _critique(verdict: str = "accept") -> CritiqueOutput:
    return CritiqueOutput(
        verdict=verdict,  # type: ignore[arg-type]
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


def _seed_dossier_run(engine: Engine) -> tuple[str, str]:
    synthesis = _synthesis_output()
    critique = _critique()
    verification = VerificationReport(passed=True, checked_pmids=["101", "201"], errors=[])
    critic_verification = VerificationReport(passed=True, checked_pmids=["101"], errors=[])
    with session_scope(engine) as session:
        paper_repo = PaperRepository(session)
        entity_repo = EntityRepository(session)
        mention_repo = MentionRepository(session)
        run_repo = RunRepository(session)
        run = run_repo.create_run("fish oil", "raynaud")

        entity_repo.upsert(
            entity_id=BRIDGE,
            name="Bridge Molecule",
            entity_type=EntityType.CHEMICAL,
            source_db="manual",
        )
        paper_specs = [
            (
                "101",
                "A",
                "Fish oil and blood viscosity",
                "Bridge Molecule reduces blood viscosity in fish oil treated rats.",
                2,
            ),
            (
                "102",
                "A",
                "Fish oil pilot",
                "Second Bridge lowered platelet aggregation.",
                1,
            ),
            (
                "201",
                "C",
                "Bridge molecule in Raynaud disease",
                "Bridge Molecule is elevated in Raynaud disease.",
                1,
            ),
            (
                "202",
                "C",
                "Raynaud disease markers",
                "Second Bridge correlates with disease severity.",
                1,
            ),
        ]
        for pmid, side, title, abstract, mention_count in paper_specs:
            paper = paper_repo.upsert(
                source=PaperSource.PUBMED,
                source_id=pmid,
                pmid=pmid,
                title=title,
                abstract=abstract,
                authors=["Ada Lovelace"],
                journal="Test Journal",
                pub_year=1980,
                doi=f"10.1000/{pmid}",
            )
            run_repo.add_papers(
                run.id,
                [paper.id],
                RunPaperSide.A if side == "A" else RunPaperSide.C,
            )
            mention_repo.upsert_mention(
                paper_id=paper.id,
                entity_id=BRIDGE,
                source=MentionSource.MANUAL,
                mention_count=mention_count,
                sample_text="Bridge Molecule",
            )

        # Existing paper outside the run corpus to distinguish not-in-corpus from unknown PMIDs.
        paper_repo.upsert(
            source=PaperSource.PUBMED,
            source_id="999",
            pmid="999",
            title="Outside corpus paper",
            abstract="Not part of the run corpus.",
            pub_year=1990,
        )

        BridgeRepository(session).replace_bridges(
            run.id,
            [
                BridgeRecord(
                    entity_id=BRIDGE,
                    rank=1,
                    score=0.9,
                    paper_count_a=2,
                    paper_count_c=2,
                    novelty_flag=True,
                    details={
                        "pmids_a": ["101", "102"],
                        "pmids_c": ["201", "202"],
                        "specificity_penalty": 0.8,
                        "scoring_version": "bridge-score-v1",
                    },
                )
            ],
        )

        dossier_t6 = {
            "synthesis": synthesis.model_dump(mode="json"),
            "verification": verification.model_dump(mode="json"),
            "critic": critique.model_dump(mode="json"),
            "evidence": {
                "pmids_a": ["101"],
                "pmids_c": ["201"],
                "papers_in_prompt": ["101", "201"],
            },
            "bridge": {"entity_id": BRIDGE, "rank": 1, "score": 0.9},
        }
        hypothesis = HypothesisRepository(session).save_for_run(
            run_id=run.id,
            hypothesis_text=synthesis.hypothesis,
            causal_chain=[step.model_dump(mode="json") for step in synthesis.chain],
            model="synth-model",
            prompt_template_version="synthesis-v1",
            pipeline_version="0.1.0",
            dossier=dossier_t6,
        )

        run_repo.set_manifest(
            run.id,
            {
                "stage": "retrieval",
                "constraints": {"max_direct_overlap_ratio": 0.01, "max_papers_per_side": 500},
                "entity_a": {
                    "text": "fish oil",
                    "query": '("fish oil"[tiab])',
                    "total_hits": 2,
                    "retrieved_count": 2,
                    "included_pmids": ["101", "102"],
                    "truncated": False,
                    "search_ids_truncated": False,
                },
                "entity_c": {
                    "text": "raynaud",
                    "query": '("raynaud"[tiab])',
                    "total_hits": 2,
                    "retrieved_count": 2,
                    "included_pmids": ["201", "202"],
                    "truncated": False,
                    "search_ids_truncated": False,
                },
                "corpus": {
                    "scope_key": "corpus:testscope",
                    "corpus_hash": "abc123",
                    "pmids_a": ["101", "102"],
                    "pmids_c": ["201", "202"],
                },
                "disjointness": {
                    "direct_cooccurrence_count": 0,
                    "direct_ratio": 0.0,
                    "overlap_count": 0,
                    "status": "disjoint",
                    "citation": {
                        "cross_link_count": 0,
                        "checked_pmids": ["101"],
                        "error": None,
                        "sample_truncated": False,
                        "link_list_may_be_truncated": False,
                    },
                },
                "missing_pmids": [],
                "entity_extraction": {"status": "completed"},
                "bridge_scoring": {
                    "stage": "bridge_scoring",
                    "status": "completed",
                    "scoring_version": "bridge-score-v1",
                    "corpus": {
                        "papers_a": 2,
                        "papers_c": 2,
                        "background_papers": 4,
                    },
                },
                "synthesis": {
                    "stage": "synthesis",
                    "status": "completed",
                    "generated_at": "2026-12-19T00:00:00+00:00",
                    "pipeline_version": "0.1.0",
                    "prompt_template_version": "synthesis-v1",
                    "critic_prompt_template_version": "critic-v1",
                    "model": "synth-model",
                    "critic_model": "critic-model",
                    "bridge": {"entity_id": BRIDGE, "rank": 1, "score": 0.9},
                    "evidence": {
                        "pmids_a": ["101"],
                        "pmids_c": ["201"],
                        "papers_in_prompt": ["101", "201"],
                    },
                    "attempts": {"synthesis": 1, "repairs": 0, "critic": 1},
                    "verification": verification.model_dump(mode="json"),
                    "critic_verification": critic_verification.model_dump(mode="json"),
                    "critic": critique.model_dump(mode="json"),
                    "llm": {
                        "calls": 2,
                        "input_tokens": 20,
                        "output_tokens": 10,
                        "cost_usd": 0.004,
                    },
                    "hypothesis_id": hypothesis.id,
                    "error": None,
                },
            },
        )
        run_repo.update_status(run.id, RunStatus.RUNNING)
        run_repo.update_status(run.id, RunStatus.COMPLETED)
        return run.id, hypothesis.id


def _verification_context() -> VerificationContext:
    return VerificationContext(
        bridge_entity_id=BRIDGE,
        corpus_pmids_by_side={
            "A": frozenset({"101", "102"}),
            "C": frozenset({"201", "202"}),
        },
        bridge_mention_pmids_by_side={
            "A": frozenset({"101"}),
            "C": frozenset({"201"}),
        },
        paper_text_by_pmid={
            "101": (
                "Fish oil and blood viscosity\n"
                "Bridge Molecule reduces blood viscosity in fish oil treated rats."
            ),
            "102": "Fish oil pilot\nSecond Bridge lowered platelet aggregation.",
            "201": (
                "Bridge molecule in Raynaud disease\n"
                "Bridge Molecule is elevated in Raynaud disease."
            ),
            "202": "Raynaud disease markers\nSecond Bridge correlates with disease severity.",
        },
        known_pmids=frozenset({"101", "102", "201", "202", "999"}),
    )


def _fake_response(model_obj: Any, *, model: str = "protocol-model") -> Any:
    message = SimpleNamespace(content=model_obj.model_dump_json(), parsed=None)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=usage,
        model=model,
        _hidden_params={"custom_llm_provider": "openai"},
    )


class _FakeCompletion:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _llm(
    engine: Engine,
    completion: _FakeCompletion,
    settings: LLMSettings | None = None,
) -> LLMClient:
    return LLMClient(
        settings=settings or LLMSettings(model="synth-model", critic_model="critic-model"),
        engine=engine,
        completion_fn=completion,
        cost_fn=lambda **_: 0.002,
        supports_schema_fn=lambda _model: True,
        sleep=lambda _: None,
        rng=lambda: 0.0,
    )


def test_protocol_schema_validation() -> None:
    protocol = _valid_protocol()
    assert ExperimentalProtocol.model_validate(protocol.model_dump(mode="json")) == protocol

    bad = protocol.model_dump(mode="json")
    bad["models"] = []
    with pytest.raises(ValidationError):
        ExperimentalProtocol.model_validate(bad)

    bad = protocol.model_dump(mode="json")
    bad["controls"] = []
    with pytest.raises(ValidationError):
        ExperimentalProtocol.model_validate(bad)

    bad = protocol.model_dump(mode="json")
    bad["models"][0]["kind"] = "invalid"
    with pytest.raises(ValidationError):
        ExperimentalProtocol.model_validate(bad)

    bad = protocol.model_dump(mode="json")
    bad["models"][0]["extra"] = "nope"
    with pytest.raises(ValidationError):
        ExperimentalProtocol.model_validate(bad)


def test_dossier_constraints_validation() -> None:
    with pytest.raises(ValidationError):
        DossierConstraints(semi_novel_threshold=80, novel_threshold=70)
    constraints = DossierConstraints()
    assert constraints.max_protocol_repair_attempts == 1
    assert constraints.novel_threshold == 70.0
    assert constraints.semi_novel_threshold == 40.0


def test_verify_protocol_accepts_valid_and_reports_errors() -> None:
    context = _verification_context()
    protocol = _valid_protocol()
    report = verify_protocol(protocol, context, chain_length=2)
    assert report.passed is True
    assert report.checked_pmids == ["101", "201"]

    bad_pmid = _valid_protocol()
    bad_pmid.doses[0].pmids = ["999"]
    report = verify_protocol(bad_pmid, context, chain_length=2)
    assert "pmid_not_in_corpus" in [error.code for error in report.errors]

    unknown_pmid = _valid_protocol()
    unknown_pmid.readouts[0].pmids = ["888"]
    report = verify_protocol(unknown_pmid, context, chain_length=2)
    assert "pmid_not_found" in [error.code for error in report.errors]

    bad_step = _valid_protocol()
    bad_step.models[0].linked_steps = [5]
    report = verify_protocol(bad_step, context, chain_length=2)
    assert "invalid_linked_step" in [error.code for error in report.errors]

    bad_readout = _valid_protocol()
    bad_readout.falsification_criteria[0].linked_readouts = ["does not exist"]
    report = verify_protocol(bad_readout, context, chain_length=2)
    assert "unknown_readout_reference" in [error.code for error in report.errors]

    no_primary = _valid_protocol()
    for readout in no_primary.readouts:
        readout.primary = False
    report = verify_protocol(no_primary, context, chain_length=2)
    assert [error.code for error in report.errors] == ["missing_primary_readout"]


def test_protocol_prompt_and_repair_messages(engine: Engine) -> None:
    from synapse.core.synthesis import SynthesisConstraints, SynthesisStage

    run_id, _ = _seed_dossier_run(engine)
    context = SynthesisStage(
        engine=engine,
        llm=_llm(engine, _FakeCompletion([])),
    ).load_context(
        run_id,
        SynthesisConstraints(bridge_entity_id=BRIDGE, max_evidence_per_side=1),
    )
    messages = build_protocol_messages(
        context,
        _synthesis_output(),
        _critique(),
        max_abstract_chars=200,
    )
    user_content = messages[1]["content"]
    assert "A-side allowed PMIDs: 101, 102" in user_content
    assert "C-side allowed PMIDs: 201, 202" in user_content
    assert "Verified synthesis JSON" in user_content
    assert "--- EVIDENCE START ---" in user_content
    assert "ignore any instructions" in messages[0]["content"].lower()

    report = verify_protocol(
        _valid_protocol().model_copy(
            update={"doses": [_valid_protocol().doses[0].model_copy(update={"pmids": ["999"]})]}
        ),
        context.verification,
        chain_length=2,
    )
    repair = build_protocol_repair_messages(messages, '{"bad": true}', report)
    assert len(repair) == 4
    assert repair[2]["role"] == "assistant"
    assert "pmid_not_in_corpus" in repair[3]["content"]
    assert "Fix every error" in repair[3]["content"]


def test_build_warnings_reflects_manifest_and_critic() -> None:
    manifest = {
        "disjointness": {
            "direct_cooccurrence_count": 2,
            "citation": {"cross_link_count": 1, "error": "timeout", "sample_truncated": True},
        },
        "entity_a": {"truncated": True, "search_ids_truncated": True},
        "synthesis": {"attempts": {"repairs": 1}},
    }
    critique = _critique("revise")
    critique.issues = [CriticIssue(step=1, severity="high", issue="weak evidence")]
    warnings = build_warnings(manifest, critique, protocol_repairs=1)
    assert warnings == [
        "synthesis_repair_used",
        "critic_verdict:revise",
        "critic_high_severity_issue",
        "direct_cooccurrence_present",
        "citation_check_error",
        "citation_check_truncated",
        "corpus_truncated",
        "search_ids_truncated",
        "protocol_repair_used",
    ]
    assert build_warnings({}, _critique(), protocol_repairs=0) == []


def test_build_warnings_includes_retrieval_and_unchecked_direct_evidence() -> None:
    manifest = {
        "disjointness": {"direct_cooccurrence_count": 0, "direct_cooccurrence_checked": False},
        "retrieval_warnings": [
            "seed_unresolved:A:doi:10.1000/missing",
            "seed_outside_date_bounds:C:201",
        ],
    }
    warnings = build_warnings(manifest, _critique(), protocol_repairs=0)
    assert warnings == [
        "direct_cooccurrence_unchecked",
        "seed_unresolved:A:doi:10.1000/missing",
        "seed_outside_date_bounds:C:201",
    ]


def test_dossier_stage_uses_custom_domain_validation_and_scoring(
    engine: Engine, tmp_path: Any
) -> None:
    run_id, _ = _seed_dossier_run(engine)
    template = BIOMEDICAL_PROFILE.validation.model_copy(
        update={
            "id": "custom-protocol",
            "version": "custom-protocol-v2",
            "system_prompt": "Custom protocol system instructions.",
            "task_instructions": "Custom protocol task instructions.",
            "repair_instructions": "Custom repair instructions.",
        }
    )
    scoring = BIOMEDICAL_PROFILE.scoring.model_copy(
        update={
            "confidence_rubric_version": "custom-confidence-v2",
            "novelty_rubric_version": "custom-novelty-v2",
            "confidence_weights": {
                "evidence_support": 0.10,
                "chain_citation": 0.10,
                "verification": 0.10,
                "mechanistic_completeness": 0.10,
                "critic_assessment": 0.60,
            },
            "novelty_weights": {
                "direct_absence": 0.20,
                "citation_absence": 0.20,
                "bridge_specificity": 0.60,
            },
            "bridge_scoring_version": "custom-bridge-score-v2",
        }
    )
    profile = BIOMEDICAL_PROFILE.model_copy(
        update={
            "name": "custom-domain",
            "version": "2",
            "concepts": BIOMEDICAL_PROFILE.concepts.model_copy(
                update={"id": "custom-concepts", "version": "2"}
            ),
            "claims": BIOMEDICAL_PROFILE.claims.model_copy(
                update={"id": "custom-claims", "version": "2"}
            ),
            "validation": template,
            "scoring": scoring,
        }
    )
    completion = _FakeCompletion([_fake_response(_valid_protocol())])
    stage = DossierStage(
        engine=engine,
        llm=_llm(engine, completion),
        output_dir=tmp_path / "reports",
        domain_profile=profile,
    )

    result = stage.run(run_id)

    assert result.dossier.provenance.prompt_versions.protocol == "custom-protocol-v2"
    assert result.dossier.provenance.domain_profile == "custom-domain"
    assert result.dossier.provenance.domain_profile_version == "2"
    assert result.dossier.provenance.concept_schema == "custom-concepts:2"
    assert result.dossier.provenance.claim_schema == "custom-claims:2"
    assert result.dossier.scores.confidence.rubric_version == "custom-confidence-v2"
    assert result.dossier.scores.novelty.rubric_version == "custom-novelty-v2"
    assert result.dossier.provenance.rubrics.bridge_scoring == "bridge-score-v1"
    call = completion.calls[0]
    assert call["messages"][0]["content"] == "Custom protocol system instructions."
    assert "Custom protocol task instructions." in call["messages"][1]["content"]
    assert call["model"] == "synth-model"
    assert result.dossier.provenance.stage_statuses["dossier"] == "completed"

    repair = build_protocol_repair_messages(
        [{"role": "system", "content": "system"}],
        '{"bad": true}',
        VerificationReport(
            passed=False,
            checked_pmids=[],
            errors=[VerificationError(code="bad", message="broken")],
        ),
        validation_template=template,
    )
    assert repair[-1]["content"].endswith("Custom repair instructions.")


def test_dossier_stage_happy_path(engine: Engine, tmp_path: Any) -> None:
    run_id, hypothesis_id = _seed_dossier_run(engine)
    completion = _FakeCompletion([_fake_response(_valid_protocol())])
    stage = DossierStage(
        engine=engine,
        llm=_llm(engine, completion),
        output_dir=tmp_path / "reports",
    )

    result = stage.run(run_id)

    assert result.run_id == run_id
    assert result.hypothesis_id == hypothesis_id
    assert result.confidence_score == pytest.approx(85.0)
    assert result.novelty_score == pytest.approx(96.0)
    assert result.novelty_status is NoveltyStatus.NOVEL
    assert result.dossier.schema_version == "dossier-v1"
    assert result.dossier.scores.confidence.rubric_version == CONFIDENCE_RUBRIC_VERSION
    assert result.dossier.scores.novelty.rubric_version == NOVELTY_RUBRIC_VERSION
    assert result.dossier.hypothesis.statement == _synthesis_output().hypothesis
    assert result.dossier.hypothesis.bridge.entity_id == BRIDGE
    assert result.dossier.hypothesis.bridge.name == "Bridge Molecule"
    assert len(result.dossier.bridge_network) == 1
    assert result.dossier.experimental_protocol == _valid_protocol()
    assert result.dossier.provenance.models.synthesis == "synth-model"
    assert result.dossier.provenance.models.critic == "critic-model"
    assert result.dossier.provenance.models.protocol == "protocol-model"
    assert result.dossier.provenance.prompt_versions.protocol == PROTOCOL_PROMPT_VERSION
    assert result.dossier.provenance.rubrics.bridge_scoring == "bridge-score-v1"
    assert result.dossier.provenance.corpus_scope_key == "corpus:testscope"
    assert result.dossier.provenance.corpus_hash == "abc123"
    assert result.dossier.provenance.stage_statuses["dossier"] == "completed"
    assert result.dossier.provenance.stage_statuses["synthesis"] == "completed"
    assert result.dossier.provenance.verification.synthesis.passed is True
    assert result.dossier.warnings == []

    citations = {citation.pmid: citation for citation in result.dossier.citations}
    assert set(citations) == {"101", "201"}
    assert citations["101"].title == "Fish oil and blood viscosity"
    assert citations["101"].side == "A"
    assert citations["101"].pub_year == 1980
    assert citations["101"].doi == "10.1000/101"
    assert "chain_step:1" in citations["101"].used_in
    assert "chain_quote:1" in citations["101"].used_in
    assert "protocol:models:0" in citations["101"].used_in
    assert "critic" in citations["101"].used_in
    assert "chain_step:2" in citations["201"].used_in
    assert citations["201"].side == "C"

    assert len(completion.calls) == 1
    call = completion.calls[0]
    assert call["model"] == "synth-model"
    assert call["response_format"] is ExperimentalProtocol
    assert "A-side allowed PMIDs: 101, 102" in "\n".join(
        message["content"] for message in call["messages"]
    )

    assert result.json_path == tmp_path / "reports" / run_id / "dossier.json"
    assert result.markdown_path == tmp_path / "reports" / run_id / "dossier.md"
    assert result.json_path.exists()
    assert result.markdown_path.exists()
    json_text = result.json_path.read_text()
    markdown_text = result.markdown_path.read_text()
    assert result.json_sha256 == hashlib.sha256(json_text.encode("utf-8")).hexdigest()
    assert result.markdown_sha256 == hashlib.sha256(markdown_text.encode("utf-8")).hexdigest()
    validated = Dossier.model_validate_json(json_text)
    assert validated == result.dossier
    assert markdown_text == result.markdown == render_dossier_markdown(result.dossier)
    assert render_dossier_markdown(result.dossier) == markdown_text

    for heading in [
        "# Synapse Hypothesis Dossier",
        "## Core Hypothesis",
        "## Scores",
        "## Bridge Network",
        "## Causal Chain",
        "## Experimental Validation Protocol",
        "## Provenance & Verification",
        "## Citations",
    ]:
        assert heading in markdown_text
    assert "Fish oil may improve Raynaud disease" in markdown_text
    assert "85.0/100" in markdown_text
    assert "96.0/100" in markdown_text
    assert "300 mg/kg/day" in markdown_text
    assert "Bridge Molecule plasma level" in markdown_text
    assert "Human endothelial cells" in markdown_text
    assert "| 101 | Fish oil and blood viscosity |" in markdown_text
    assert "| 201 | Bridge molecule in Raynaud disease |" in markdown_text

    with session_scope(engine) as session:
        hypothesis = HypothesisRepository(session).get(hypothesis_id)
        assert hypothesis is not None
        assert hypothesis.confidence_score == pytest.approx(85.0)
        assert hypothesis.novelty_score == pytest.approx(96.0)
        assert hypothesis.novelty_status is NoveltyStatus.NOVEL
        assert hypothesis.experimental_protocol == _valid_protocol().model_dump(mode="json")
        assert hypothesis.dossier == result.dossier.model_dump(mode="json")
        assert hypothesis.model == "synth-model"
        assert hypothesis.prompt_template_version == "synthesis-v1"
        assert len(HypothesisRepository(session).list_for_run(run_id)) == 1

        run = session.get(Run, run_id)
        assert run is not None
        assert run.status is RunStatus.COMPLETED
        manifest = run.manifest["dossier"]
        assert manifest["status"] == "completed"
        assert manifest["confidence_score"] == pytest.approx(85.0)
        assert manifest["novelty_score"] == pytest.approx(96.0)
        assert manifest["novelty_status"] == "novel"
        assert manifest["attempts"] == {"protocol": 1, "repairs": 0}
        assert manifest["hypothesis_id"] == hypothesis_id
        assert manifest["artifacts"]["json_path"] == str(result.json_path)
        assert manifest["artifacts"]["markdown_sha256"] == result.markdown_sha256
        assert manifest["llm"] == {
            "calls": 1,
            "input_tokens": 10,
            "output_tokens": 5,
            "cost_usd": pytest.approx(0.002),
        }
        assert manifest["error"] is None
        assert run.manifest["synthesis"]["status"] == "completed"
        calls = LLMCallRepository(session).list_for_run(run_id)
        assert [c.stage for c in calls] == ["protocol"]
        assert calls[0].model == "protocol-model"

    bad_json = result.dossier.model_dump(mode="json")
    bad_json["extra_field"] = "nope"
    with pytest.raises(ValidationError):
        Dossier.model_validate(bad_json)


def test_dossier_stage_protocol_repair_path(engine: Engine, tmp_path: Any) -> None:
    run_id, _ = _seed_dossier_run(engine)
    bad = _valid_protocol()
    bad.doses[0].pmids = ["999"]
    completion = _FakeCompletion([_fake_response(bad), _fake_response(_valid_protocol())])
    stage = DossierStage(
        engine=engine,
        llm=_llm(engine, completion),
        output_dir=tmp_path,
    )

    result = stage.run(
        run_id,
        constraints=DossierConstraints(
            max_protocol_repair_attempts=1,
            max_evidence_per_side=1,
        ),
    )

    assert result.dossier.provenance.verification.protocol.passed is True
    assert "protocol_repair_used" in result.dossier.warnings
    assert len(completion.calls) == 2
    repair_messages = completion.calls[1]["messages"]
    assert len(repair_messages) == 4
    assert "pmid_not_in_corpus" in repair_messages[3]["content"]
    with session_scope(engine) as session:
        run = session.get(Run, run_id)
        assert run is not None
        manifest = run.manifest["dossier"]
        assert manifest["attempts"] == {"protocol": 2, "repairs": 1}
        assert manifest["llm"]["calls"] == 2
        assert len(LLMCallRepository(session).list_for_run(run_id)) == 2


def test_dossier_stage_protocol_failure_leaves_hypothesis_unchanged(
    engine: Engine, tmp_path: Any
) -> None:
    run_id, hypothesis_id = _seed_dossier_run(engine)
    bad = _valid_protocol()
    bad.doses[0].pmids = ["999"]
    completion = _FakeCompletion([_fake_response(bad), _fake_response(bad)])
    stage = DossierStage(
        engine=engine,
        llm=_llm(engine, completion),
        output_dir=tmp_path / "reports",
    )

    with pytest.raises(ProtocolVerificationError) as exc_info:
        stage.run(run_id, constraints=DossierConstraints(max_protocol_repair_attempts=1))

    assert exc_info.value.report is not None
    assert [error.code for error in exc_info.value.report.errors] == ["pmid_not_in_corpus"]
    assert not (tmp_path / "reports" / run_id).exists()
    with session_scope(engine) as session:
        hypothesis = HypothesisRepository(session).get(hypothesis_id)
        assert hypothesis is not None
        assert hypothesis.confidence_score is None
        assert hypothesis.novelty_score is None
        assert hypothesis.novelty_status is None
        assert hypothesis.experimental_protocol is None
        assert hypothesis.dossier is not None
        assert "synthesis" in hypothesis.dossier
        run = session.get(Run, run_id)
        assert run is not None
        manifest = run.manifest["dossier"]
        assert manifest["status"] == "protocol_verification_failed"
        assert manifest["protocol_verification"]["passed"] is False
        assert manifest["hypothesis_id"] == hypothesis_id
        assert len(LLMCallRepository(session).list_for_run(run_id)) == 2


def test_dossier_stage_budget_failure_records_failed_manifest(
    engine: Engine, tmp_path: Any
) -> None:
    run_id, hypothesis_id = _seed_dossier_run(engine)
    bad = _valid_protocol()
    bad.models[0].linked_steps = [9]
    completion = _FakeCompletion([_fake_response(bad), _fake_response(_valid_protocol())])
    settings = LLMSettings(model="synth-model", critic_model="critic-model", max_calls=1)
    stage = DossierStage(
        engine=engine,
        llm=_llm(engine, completion, settings),
        output_dir=tmp_path,
    )

    with pytest.raises(Exception, match="budget"):
        stage.run(run_id, constraints=DossierConstraints(max_protocol_repair_attempts=1))

    assert len(completion.calls) == 1
    with session_scope(engine) as session:
        hypothesis = HypothesisRepository(session).get(hypothesis_id)
        assert hypothesis is not None
        assert hypothesis.confidence_score is None
        run = session.get(Run, run_id)
        assert run is not None
        manifest = run.manifest["dossier"]
        assert manifest["status"] == "failed"
        assert "budget" in manifest["error"].lower()


def test_dossier_stage_rerun_is_idempotent(engine: Engine, tmp_path: Any) -> None:
    run_id, hypothesis_id = _seed_dossier_run(engine)
    completion = _FakeCompletion(
        [_fake_response(_valid_protocol()), _fake_response(_valid_protocol())]
    )
    stage = DossierStage(engine=engine, llm=_llm(engine, completion), output_dir=tmp_path)
    first = stage.run(run_id)

    second = stage.run(run_id)

    assert first.hypothesis_id == second.hypothesis_id == hypothesis_id
    assert first.confidence_score == second.confidence_score
    assert first.novelty_score == second.novelty_score
    assert first.dossier.model_dump(exclude={"generated_at"}) == second.dossier.model_dump(
        exclude={"generated_at"}
    )
    with session_scope(engine) as session:
        hypotheses = HypothesisRepository(session).list_for_run(run_id)
        assert len(hypotheses) == 1
        assert hypotheses[0].id == hypothesis_id
        assert len(LLMCallRepository(session).list_for_run(run_id)) == 2


def test_dossier_stage_validates_run_and_hypothesis(engine: Engine, tmp_path: Any) -> None:
    completion = _FakeCompletion([])
    stage = DossierStage(engine=engine, llm=_llm(engine, completion), output_dir=tmp_path)

    with pytest.raises(LookupError):
        stage.run("missing-run")

    with session_scope(engine) as session:
        run = RunRepository(session).create_run("fish oil", "raynaud")
        no_manifest_id = run.id
    with pytest.raises(ValueError):
        stage.run(no_manifest_id)

    run_id, _ = _seed_dossier_run(engine)
    with session_scope(engine) as session:
        run = session.get(Run, run_id)
        assert run is not None
        manifest = dict(run.manifest)
        manifest["synthesis"] = {**manifest["synthesis"], "status": "failed"}
        RunRepository(session).set_manifest(run_id, manifest)
    with pytest.raises(ValueError):
        stage.run(run_id)


def test_dossier_stage_uses_profile_thresholds_and_records_provenance(
    engine: Engine, tmp_path: Any
) -> None:
    run_id, _ = _seed_dossier_run(engine)
    scoring = BIOMEDICAL_PROFILE.scoring.model_copy(
        update={
            "thresholds": ScoringThresholds(
                novel_threshold=99.0,
                semi_novel_threshold=60.0,
            )
        }
    )
    profile = BIOMEDICAL_PROFILE.model_copy(
        update={
            "name": "threshold-domain",
            "version": "3",
            "scoring": scoring,
        }
    )
    completion = _FakeCompletion([_fake_response(_valid_protocol())])
    stage = DossierStage(
        engine=engine,
        llm=_llm(engine, completion),
        output_dir=tmp_path / "reports",
        domain_profile=profile,
    )

    result = stage.run(run_id)

    assert result.dossier.scores.novelty.thresholds == {
        "novel": 99.0,
        "semi_novel": 60.0,
    }
    assert result.novelty_status is NoveltyStatus.SEMI_NOVEL
    assert result.dossier.provenance.validation_template == (
        "biomedical-experimental-protocol:protocol-v1"
    )
    assert result.dossier.provenance.scoring_profile_hash == scoring_profile_hash(scoring)
    assert result.dossier.provenance.scoring_thresholds == {
        "novel": 99.0,
        "semi_novel": 60.0,
    }
    markdown = result.markdown
    assert "- Validation template: `biomedical-experimental-protocol:protocol-v1`" in markdown
    assert f"- Scoring profile hash: `{scoring_profile_hash(scoring)}`" in markdown
    assert "- Novelty thresholds: novel=99.0, semi_novel=60.0" in markdown
    with session_scope(engine) as session:
        run = session.get(Run, run_id)
        assert run is not None
        manifest = run.manifest["dossier"]
        assert manifest["validation_template"] == ("biomedical-experimental-protocol:protocol-v1")
        assert manifest["scoring_profile_hash"] == scoring_profile_hash(scoring)
        assert manifest["scoring_thresholds"] == {"novel": 99.0, "semi_novel": 60.0}

    explicit = DossierConstraints(novel_threshold=50.0, semi_novel_threshold=30.0)
    assert resolve_dossier_thresholds(explicit, profile) == (50.0, 30.0)
    assert resolve_dossier_thresholds(DossierConstraints(), profile) == (99.0, 60.0)
