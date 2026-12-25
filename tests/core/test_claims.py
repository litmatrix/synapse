"""Tests for shared claim verification and biomedical claim extraction."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from synapse.clients.llm import LLMRequestError
from synapse.core.claims import (
    BIOMEDICAL_CLAIM_PROMPT_VERSION,
    CLAIM_SCHEMA_VERSION,
    ClaimExtractionConstraints,
    ClaimExtractionError,
    ClaimExtractionStage,
    ClaimKnowledge,
    aggregate_claims,
    claim_extraction_cache_key,
    claim_extraction_messages,
    verify_claims,
)
from synapse.core.documents import document_structure_from_abstract
from synapse.db.base import PaperSource, RunPaperSide
from synapse.db.engine import session_scope
from synapse.db.models import ClaimEvidence, ClaimExtractionCache, DocumentClaim, Paper
from synapse.db.repositories import (
    ClaimExtractionCacheRepository,
    DocumentRepository,
    LocalKnowledgeRepository,
    PaperRepository,
    RunRepository,
)
from synapse.domains.base import (
    DocumentChunk,
    EvidenceSpan,
    ExtractedClaim,
)
from synapse.domains.biomedical import BIOMEDICAL_PROFILE
from synapse.domains.engineering import ENGINEERING_PROFILE


class _FakeClaimLLM:
    def __init__(
        self,
        *,
        claims_by_call: list[list[ExtractedClaim]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.claims_by_call = claims_by_call or []
        self.error = error

    def complete_structured(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        index = min(len(self.calls) - 1, len(self.claims_by_call) - 1)
        claims = self.claims_by_call[index] if self.claims_by_call else []
        return SimpleNamespace(
            output=ClaimKnowledge(claims=claims),
            text="{}",
            call_ids=[len(self.calls)],
        )


def _seed_run(
    engine: Engine,
    papers: dict[str, tuple[str, str]],
) -> tuple[str, dict[str, int]]:
    with session_scope(engine) as session:
        paper_repo = PaperRepository(session)
        document_repo = DocumentRepository(session)
        paper_ids: dict[str, int] = {}
        for pmid, (title, abstract) in papers.items():
            paper = paper_repo.upsert(
                source=PaperSource.PUBMED,
                source_id=pmid,
                pmid=pmid,
                title=title,
                abstract=abstract,
                pub_year=1980,
            )
            sections, chunks = document_structure_from_abstract(abstract)
            document_repo.replace_structure(paper.id, sections=sections, chunks=chunks)
            paper_ids[pmid] = paper.id
        run_repo = RunRepository(session)
        run = run_repo.create_run("fish oil", "raynaud")
        first = sorted(paper_ids)
        run_repo.add_papers(run.id, [paper_ids[first[0]]], RunPaperSide.A)
        if len(first) > 1:
            run_repo.add_papers(run.id, [paper_ids[first[1]]], RunPaperSide.C)
        run_repo.set_manifest(
            run.id,
            {"stage": "retrieval", "corpus": {"scope_key": "corpus:claims-test"}},
        )
        return run.id, paper_ids


def _valid_claim() -> ExtractedClaim:
    return ExtractedClaim(
        subject="Fish oil",
        predicate="decreases",
        object="Bridge Molecule",
        confidence=0.9,
        chunk_index=0,
        evidence_quote="Bridge Molecule reduces blood viscosity",
        polarity="positive",
        qualifiers=["rat model"],
        evidence=[
            EvidenceSpan(chunk_index=0, quote="Bridge Molecule reduces blood viscosity"),
            EvidenceSpan(chunk_index=0, quote="Fish oil treated rats"),
        ],
    )


def test_verify_claims_accepts_verified_spans_and_records_rejections() -> None:
    chunk = DocumentChunk(
        chunk_index=0,
        text="Bridge Molecule reduces blood viscosity in fish oil treated rats.",
        start_offset=50,
        end_offset=113,
    )
    claims = [
        _valid_claim(),
        ExtractedClaim(
            subject="Fish oil",
            predicate="increases",
            object="Viscosity",
            confidence=0.7,
            chunk_index=0,
            evidence_quote="not present in abstract",
        ),
        ExtractedClaim(
            subject="Fish oil",
            predicate="not_a_relation",
            object="Viscosity",
            confidence=0.7,
            chunk_index=0,
            evidence_quote="Bridge Molecule reduces blood viscosity",
        ),
    ]

    verified, warnings = verify_claims(
        claims,
        {0: chunk},
        profile=BIOMEDICAL_PROFILE,
        document_id=4,
    )

    assert len(verified) == 1
    claim = verified[0]
    assert claim.predicate == "decreases"
    assert claim.qualifiers == ["rat model"]
    assert len(claim.evidence) == 2
    assert claim.evidence[0].document_id == 4
    assert claim.evidence[0].start_char == 0
    assert claim.evidence[0].document_start_offset == 50
    assert claim.evidence[1].verification_method == "normalized_whitespace"
    assert any(warning.startswith("ungrounded_claim:Fish oil->Viscosity") for warning in warnings)
    assert "invalid_claim_predicate:not_a_relation" in warnings

    stored = aggregate_claims(4, verified)
    assert len(stored) == 1
    assert stored[0].claim_key
    assert stored[0].subject_canonical == "fish oil"
    assert len(stored[0].evidence) == 2


def test_claim_extraction_messages_include_schema_and_verification_rules() -> None:
    messages = claim_extraction_messages(
        BIOMEDICAL_PROFILE,
        document_title="Paper title",
        chunks=[DocumentChunk(chunk_index=0, text="Fish oil reduces bridge levels.")],
    )
    system = messages[0]["content"]
    user = messages[1]["content"]
    assert "ClaimKnowledge" in system
    assert "decreases (Decreases)" in system
    assert "evidence list" in system
    assert "verbatim" in system
    assert "untrusted data" in system
    assert "[chunk_index=0]" in user
    assert "Fish oil reduces bridge levels." in user


def test_claim_extraction_cache_key_varies_by_content_profile_and_schema() -> None:
    base = claim_extraction_cache_key(
        paper_id=1,
        content_hash="abc",
        profile_name="biomedical",
        profile_version="1",
    )
    assert base == claim_extraction_cache_key(
        paper_id=1,
        content_hash="abc",
        profile_name="biomedical",
        profile_version="1",
    )
    assert base != claim_extraction_cache_key(
        paper_id=1,
        content_hash="def",
        profile_name="biomedical",
        profile_version="1",
    )
    assert base != claim_extraction_cache_key(
        paper_id=1,
        content_hash="abc",
        profile_name="biomedical",
        profile_version="2",
    )
    assert base != claim_extraction_cache_key(
        paper_id=1,
        content_hash="abc",
        profile_name="biomedical",
        profile_version="1",
        schema_version="claims-v3",
    )


def test_biomedical_claim_stage_disabled_is_explicit_and_makes_no_llm_call(engine: Engine) -> None:
    run_id, paper_ids = _seed_run(
        engine,
        {"101": ("Fish oil paper", "Fish oil reduces bridge levels.")},
    )
    llm = _FakeClaimLLM()

    stage = ClaimExtractionStage(engine=engine, llm=llm)  # type: ignore[arg-type]
    result = stage.run(run_id)

    assert llm.calls == []
    assert result.claims_extracted == 0
    assert result.cached_papers == 0
    manifest = result.stage_manifest
    assert manifest["status"] == "completed"
    assert manifest["enabled"] is False
    assert manifest["skip_reason"] == "disabled"
    assert manifest["counts"]["papers_considered"] == 1
    assert manifest["counts"]["claims_extracted"] == 0
    with session_scope(engine) as session:
        assert LocalKnowledgeRepository(session).get_claims([paper_ids["101"]]) == []
        assert session.scalar(select(func.count()).select_from(ClaimExtractionCache)) == 0


def test_biomedical_claim_stage_verifies_persists_caches_and_reports_rejections(
    engine: Engine,
) -> None:
    run_id, paper_ids = _seed_run(
        engine,
        {
            "101": (
                "Fish oil paper",
                "Bridge Molecule reduces blood viscosity in fish oil treated rats.",
            )
        },
    )
    invalid_claim = ExtractedClaim(
        subject="Fish oil",
        predicate="increases",
        object="Viscosity",
        confidence=0.7,
        chunk_index=0,
        evidence_quote="quote absent from abstract",
    )
    llm = _FakeClaimLLM(claims_by_call=[[_valid_claim(), invalid_claim]])
    stage = ClaimExtractionStage(engine=engine, llm=llm)  # type: ignore[arg-type]
    constraints = ClaimExtractionConstraints(
        enabled=True,
        max_claims_per_document=5,
        max_batches_per_document=2,
    )

    result = stage.run(run_id, constraints=constraints)

    assert len(llm.calls) == 1
    assert llm.calls[0]["stage"] == "claim_extraction"
    assert llm.calls[0]["prompt_template_version"] == BIOMEDICAL_CLAIM_PROMPT_VERSION
    assert result.claims_extracted == 1
    assert result.evidence_spans == 2
    assert result.rejected_items == 1
    assert result.cached_papers == 0
    manifest = result.stage_manifest
    assert manifest["enabled"] is True
    assert manifest["status"] == "completed"
    assert manifest["schema_version"] == CLAIM_SCHEMA_VERSION
    assert manifest["counts"]["papers_extracted"] == 1
    assert manifest["counts"]["llm_calls"] == 1
    assert manifest["counts"]["claims_extracted"] == 1
    assert manifest["counts"]["evidence_spans_extracted"] == 2
    assert manifest["counts"]["rejected_items"] == 1
    assert manifest["rejected_counts"] == {"ungrounded_claim": 1}
    assert any(w.startswith("ungrounded_claim:Fish oil->Viscosity") for w in manifest["warnings"])

    with session_scope(engine) as session:
        claims = LocalKnowledgeRepository(session).get_claims([paper_ids["101"]])
        assert len(claims) == 1
        claim = claims[0]
        assert claim.predicate == "decreases"
        assert claim.polarity == "positive"
        assert claim.qualifiers == ["rat model"]
        assert len(claim.evidence) == 2
        assert claim.evidence[0].document_id == paper_ids["101"]
        assert claim.evidence[0].start_char == 0
        assert claim.evidence[0].end_char == len("Bridge Molecule reduces blood viscosity")
        chunk = DocumentRepository(session).get_chunks(paper_ids["101"])[0]
        assert chunk.text[claim.evidence[0].start_char or 0 : claim.evidence[0].end_char or 0] == (
            claim.evidence[0].quote
        )
        cache = ClaimExtractionCacheRepository(session).get(
            paper_ids["101"],
            claim_extraction_cache_key(
                paper_id=paper_ids["101"],
                content_hash=session.get(Paper, paper_ids["101"]).content_hash,  # type: ignore[union-attr]
                profile_name=BIOMEDICAL_PROFILE.name,
                profile_version=BIOMEDICAL_PROFILE.version,
                constraints=constraints.model_dump(mode="json", exclude={"enabled"}),
            ),
        )
        assert cache is not None
        assert cache.claim_count == 1
        assert cache.evidence_count == 2
        assert cache.rejected_count == 1
        assert cache.prompt_template_version == BIOMEDICAL_CLAIM_PROMPT_VERSION
        assert cache.schema_version == CLAIM_SCHEMA_VERSION
        assert session.scalar(select(func.count()).select_from(DocumentClaim)) == 1
        assert session.scalar(select(func.count()).select_from(ClaimEvidence)) == 2

    cached_result = ClaimExtractionStage(engine=engine, llm=llm).run(  # type: ignore[arg-type]
        run_id,
        constraints=constraints,
    )
    assert len(llm.calls) == 1
    assert cached_result.cached_papers == 1
    assert cached_result.claims_extracted == 1
    assert cached_result.evidence_spans == 2
    assert any(
        w.startswith("ungrounded_claim:Fish oil->Viscosity")
        for w in cached_result.stage_manifest["warnings"]
    )

    forced = ClaimExtractionStage(engine=engine, llm=llm).run(  # type: ignore[arg-type]
        run_id,
        constraints=constraints,
        force=True,
    )
    assert len(llm.calls) == 2
    assert forced.cached_papers == 0


def test_biomedical_claim_stage_enforces_document_limit_and_records_failure(
    engine: Engine,
) -> None:
    run_id, paper_ids = _seed_run(
        engine,
        {
            "101": (
                "Fish oil paper",
                "Bridge Molecule reduces blood viscosity in fish oil treated rats.",
            )
        },
    )
    second_claim = ExtractedClaim(
        subject="Fish oil",
        predicate="increases",
        object="Viscosity",
        confidence=0.8,
        chunk_index=0,
        evidence_quote="Fish oil treated rats",
    )
    llm = _FakeClaimLLM(claims_by_call=[[_valid_claim(), second_claim]])
    stage = ClaimExtractionStage(engine=engine, llm=llm)  # type: ignore[arg-type]
    result = stage.run(
        run_id,
        constraints=ClaimExtractionConstraints(enabled=True, max_claims_per_document=1),
    )
    assert result.claims_extracted == 1
    assert "claims_truncated:2->1" in result.stage_manifest["warnings"]
    with session_scope(engine) as session:
        assert len(LocalKnowledgeRepository(session).get_claims([paper_ids["101"]])) == 1

    failing_llm = _FakeClaimLLM(error=LLMRequestError("provider down"))
    failing_stage = ClaimExtractionStage(engine=engine, llm=failing_llm)  # type: ignore[arg-type]
    with pytest.raises(ClaimExtractionError, match="provider down"):
        failing_stage.run(
            run_id,
            constraints=ClaimExtractionConstraints(enabled=True),
            force=True,
        )
    with session_scope(engine) as session:
        run = RunRepository(session).get(run_id)
        assert run is not None
        section = run.manifest["claim_extraction"]
        assert section["status"] == "failed"
        assert "provider down" in section["error"]


def test_biomedical_claim_stage_rejects_missing_scope(engine: Engine) -> None:
    with session_scope(engine) as session:
        run = RunRepository(session).create_run("fish oil", "raynaud")
        run_id = run.id
    stage = ClaimExtractionStage(engine=engine, llm=_FakeClaimLLM())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="scope_key"):
        stage.run(run_id, constraints=ClaimExtractionConstraints(enabled=True))


def test_engineering_profile_relations_are_used_by_shared_verifier() -> None:
    chunk = DocumentChunk(chunk_index=0, text="Coolant flow prevents thermal runaway.")
    claim = ExtractedClaim(
        subject="Coolant Flow",
        predicate="prevents",
        object="Thermal Runaway",
        confidence=0.9,
        chunk_index=0,
        evidence_quote="Coolant flow prevents thermal runaway",
    )
    verified, warnings = verify_claims(
        [claim],
        {0: chunk},
        profile=ENGINEERING_PROFILE,
    )
    assert warnings == []
    assert len(verified) == 1
