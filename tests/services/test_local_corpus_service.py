"""Tests for local corpus ingestion, knowledge extraction, and discovery services."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pymupdf
import pytest
from pydantic import BaseModel
from sqlalchemy.engine import Engine

from synapse.clients.llm import LLMClient
from synapse.config import IngestionSettings, LLMSettings, Settings
from synapse.core.audit import (
    AUDIT_BUNDLE_FILENAME,
    compute_bundle_hash,
    load_audit_bundle,
    verify_audit_bundle_file,
    verify_local_run_audit,
    write_audit_bundle,
)
from synapse.core.embeddings import CachedEmbeddingService
from synapse.core.evidence import quote_hash
from synapse.core.local_corpus import (
    LocalDiscoveryDraft,
    LocalDiscoveryReport,
    LocalEvidenceReference,
    LocalGraphSummary,
    LocalHypothesis,
)
from synapse.core.validation import (
    StructuredValidationPlan,
    ValidationEvidenceReference,
    ValidationPlanItem,
    ValidationPlanSection,
)
from synapse.db.base import utcnow
from synapse.db.engine import session_scope
from synapse.db.repositories import IngestionRepository, LocalRunRepository
from synapse.domains.base import (
    DocumentKnowledge,
    EvidenceSpan,
    ExtractedClaim,
    ExtractedConcept,
)
from synapse.domains.registry import get_domain_profile
from synapse.services import (
    EvidenceTrailQuery,
    LocalCorpusError,
    LocalCorpusService,
    parse_profile_overrides,
)


class _FakeCompletion:
    def __init__(
        self,
        *,
        knowledge_fn: Callable[[str], DocumentKnowledge] | None = None,
        draft_fn: Callable[[str], LocalDiscoveryDraft] | None = None,
    ) -> None:
        self.knowledge_fn = knowledge_fn
        self.draft_fn = draft_fn
        self.calls: list[dict[str, Any]] = []
        self.schema_calls: list[str] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        schema = kwargs["response_format"]
        assert isinstance(schema, type) and issubclass(schema, BaseModel)
        self.schema_calls.append(schema.__name__)
        messages = kwargs["messages"]
        content = "\n".join(str(message["content"]) for message in messages)
        if schema is DocumentKnowledge:
            assert self.knowledge_fn is not None
            payload: BaseModel = self.knowledge_fn(content)
        elif schema is LocalDiscoveryDraft:
            assert self.draft_fn is not None
            payload = self.draft_fn(content)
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


def _llm(engine: Engine, completion: _FakeCompletion) -> LLMClient:
    return LLMClient(
        settings=LLMSettings(api_key="test-key"),
        engine=engine,
        completion_fn=completion,
        cost_fn=lambda **_: 0.001,
        supports_schema_fn=lambda _model: True,
        sleep=lambda _: None,
        rng=lambda: 0.0,
    )


def _settings(
    tmp_path: Path,
    *,
    ingestion: IngestionSettings | None = None,
) -> Settings:
    return Settings(
        _env_file=None,
        report_dir=tmp_path / "reports",
        ingestion=ingestion
        or IngestionSettings(
            upload_dir=tmp_path / "uploads",
            chunk_chars=1200,
            chunk_overlap=200,
        ),
    )


def _service(
    tmp_path: Path,
    engine: Engine,
    *,
    completion: _FakeCompletion | None = None,
    ingestion: IngestionSettings | None = None,
    ocr_fn: Callable[[bytes, int], str] | None = None,
    embedding_service: CachedEmbeddingService | None = None,
) -> tuple[LocalCorpusService, _FakeCompletion]:
    fake = completion or _FakeCompletion()
    service = LocalCorpusService(
        engine=engine,
        settings=_settings(tmp_path, ingestion=ingestion),
        llm=_llm(engine, fake),
        ocr_fn=ocr_fn,
        embedding_service=embedding_service,
    )
    return service, fake


def _pdf_bytes(pages: list[str], *, title: str = "Engineering Report") -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    document.set_metadata({"title": title, "author": "Ada Lovelace"})
    data = document.tobytes()
    document.close()
    return bytes(data)


def _doc1_knowledge(content: str) -> DocumentKnowledge:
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
                evidence_quote="coolant flow through the cold plate",
            ),
            ExtractedConcept(
                name="Peak Cell Temperature",
                concept_type="METRIC",
                confidence=0.9,
                chunk_index=0,
                evidence_quote="Coolant flow lowers peak cell temperature",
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
                predicate="affects",
                object="Peak Cell Temperature",
                confidence=0.9,
                chunk_index=0,
                evidence_quote="Coolant flow lowers peak cell temperature",
            ),
        ],
    )


def _doc2_knowledge(content: str) -> DocumentKnowledge:
    return DocumentKnowledge(
        concepts=[
            ExtractedConcept(
                name="Coolant Flow",
                concept_type="PROCESS",
                confidence=0.95,
                chunk_index=0,
                evidence_quote="Coolant flow prevents thermal runaway",
            ),
            ExtractedConcept(
                name="Thermal Runaway",
                concept_type="FAILURE_MODE",
                confidence=0.9,
                chunk_index=0,
                evidence_quote="thermal runaway in lithium-ion packs",
            ),
        ],
        claims=[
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


def _discovery_knowledge(content: str) -> DocumentKnowledge:
    if "Pump forces" in content:
        return _doc1_knowledge(content)
    return _doc2_knowledge(content)


def _grounded_draft(content: str) -> LocalDiscoveryDraft:
    assert "Can coolant flow prevent thermal runaway?" in content
    return LocalDiscoveryDraft(
        summary="The uploaded reports support a coolant-flow mechanism.",
        hypotheses=[
            LocalHypothesis(
                statement=(
                    "Coolant flow may prevent thermal runaway by lowering peak cell temperature."
                ),
                mechanism_chain=["Coolant Flow", "Peak Cell Temperature", "Thermal Runaway"],
                rationale="Both reports connect coolant flow to lower temperature and safety.",
                confidence=0.82,
                assumptions=["Steady-state coolant loop."],
                limitations=["Only two local reports."],
                validation_plan=["Measure pack temperature under varied coolant flow."],
                evidence=[
                    LocalEvidenceReference(
                        document_id=1,
                        chunk_index=0,
                        quote="Coolant flow lowers peak cell temperature.",
                    ),
                    LocalEvidenceReference(
                        document_id=2,
                        chunk_index=0,
                        quote="Coolant flow prevents thermal runaway in lithium-ion packs.",
                    ),
                ],
            )
        ],
    )


def _pattern_knowledge(content: str) -> DocumentKnowledge:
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


def _pattern_draft(content: str) -> LocalDiscoveryDraft:
    assert "How does coolant flow affect thermal stability and thermal runaway?" in content
    assert "Detected patterns:" in content
    return LocalDiscoveryDraft(
        summary="The reports contain a contradiction, a gap, and a transferable mechanism.",
        hypotheses=[
            LocalHypothesis(
                statement="Coolant flow may prevent thermal runaway while affecting stability.",
                mechanism_chain=["Pump", "Coolant Flow", "Thermal Runaway"],
                rationale="Grounded in both uploaded reports.",
                confidence=0.8,
                validation_plan=["Measure stability and runaway under varied coolant flow."],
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


def _structured_local_plan() -> StructuredValidationPlan:
    template = get_domain_profile("engineering").validation
    return StructuredValidationPlan(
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
                                quote="Coolant flow lowers peak cell temperature.",
                            )
                        ],
                    )
                ],
            )
            for spec in template.sections
            if spec.required
        ],
    )


def _structured_plan_draft(content: str) -> LocalDiscoveryDraft:
    assert "structured_plan" in content
    return LocalDiscoveryDraft(
        summary="The uploaded reports support a coolant-flow mechanism.",
        hypotheses=[
            LocalHypothesis(
                statement=(
                    "Coolant flow may prevent thermal runaway by lowering peak cell temperature."
                ),
                mechanism_chain=["Coolant Flow", "Peak Cell Temperature", "Thermal Runaway"],
                rationale="Both reports connect coolant flow to lower temperature and safety.",
                confidence=0.82,
                structured_plan=_structured_local_plan(),
                evidence=[
                    LocalEvidenceReference(
                        document_id=1,
                        chunk_index=0,
                        quote="Coolant flow lowers peak cell temperature.",
                    ),
                    LocalEvidenceReference(
                        document_id=2,
                        chunk_index=0,
                        quote="Coolant flow prevents thermal runaway in lithium-ion packs.",
                    ),
                ],
            )
        ],
    )


def test_enqueue_process_documents_dedup_and_retrieve_provenance(
    tmp_path: Path, engine: Engine
) -> None:
    service, fake = _service(tmp_path, engine)
    markdown = b"""# Battery Thermal Study

## Methods
A coolant channel model evaluates heat transfer performance.
Fast charging increases cell heat generation.

## References
[1] Smith, J. (2024). "Battery thermal management". doi:10.1000/thermal. PMID: 12345678.
"""
    job = service.enqueue_upload("battery.md", markdown)
    assert job.status == "pending"
    assert job.media_type == "markdown"
    assert job.deduplicated is False
    assert job.job_id
    stored_path = _settings(tmp_path).ingestion.upload_dir / f"{job.job_id}.md"
    assert stored_path.is_file()
    assert stored_path.read_bytes() == markdown

    pending = service.process_pending_jobs()
    assert len(pending) == 1
    completed = pending[0]
    assert completed.status == "completed"
    assert completed.document_id == 1
    assert completed.error is None
    assert completed.parsed_metadata["section_count"] == 2
    assert completed.parsed_metadata["reference_count"] == 1
    assert completed.parsed_metadata["chunk_count"] == len(service.get_document(1).chunks)
    assert not fake.calls

    with session_scope(engine) as session:
        stored_job = IngestionRepository(session).get_job(job.job_id)
        assert stored_job is not None
        assert Path(stored_job.file_path).is_file()

    assert service.get_job(job.job_id).status == "completed"
    jobs = service.list_jobs()
    assert [item.job_id for item in jobs] == [job.job_id]

    documents = service.list_documents()
    assert len(documents) == 1
    summary = documents[0]
    assert summary.document_id == 1
    assert summary.job_id == job.job_id
    assert summary.filename == "battery.md"
    assert summary.media_type == "markdown"
    assert summary.title == "Battery Thermal Study"
    assert summary.section_count == 2
    assert summary.chunk_count >= 2
    assert summary.reference_count == 1
    assert summary.concept_count == 0
    assert summary.claim_count == 0
    assert summary.knowledge_extracted is False

    detail = service.get_document(1)
    assert [section.title for section in detail.sections] == ["Methods", "References"]
    assert len(detail.chunks) == summary.chunk_count
    assert all(chunk.start_offset is not None for chunk in detail.chunks)
    assert all(chunk.end_offset is not None for chunk in detail.chunks)
    assert all(chunk.page is None for chunk in detail.chunks)
    assert len(detail.references) == 1
    reference = detail.references[0]
    assert reference.doi == "10.1000/thermal"
    assert reference.pmid == "12345678"
    assert reference.year == 2024
    assert reference.title == "Battery thermal management"

    duplicate = service.enqueue_upload("renamed.md", markdown)
    assert duplicate.deduplicated is True
    assert duplicate.job_id == job.job_id
    assert duplicate.document_id == 1
    assert len(service.list_jobs()) == 1

    reprocessed = service.process_job(job.job_id)
    assert reprocessed.status == "completed"
    assert reprocessed.document_id == 1
    assert service.process_pending_jobs() == []


def test_service_records_failed_parse_and_rejects_bad_uploads(
    tmp_path: Path, engine: Engine
) -> None:
    service, _ = _service(tmp_path, engine)
    with pytest.raises(LocalCorpusError, match="unsupported"):
        service.enqueue_upload("archive.zip", b"not a document")
    with pytest.raises(LocalCorpusError, match="empty"):
        service.enqueue_upload("empty.md", b"")
    with pytest.raises(LocalCorpusError, match="filename"):
        service.enqueue_upload("   ", b"some text")
    with pytest.raises(LookupError):
        service.get_job("missing")
    with pytest.raises(LookupError):
        service.get_document(999)

    blank = service.enqueue_upload("blank.md", b"   \n\t")
    blank_summary = service.process_job(blank.job_id)
    assert blank_summary.status == "failed"
    assert blank_summary.error is not None
    assert "no text" in blank_summary.error.lower()
    assert blank_summary.document_id is None
    assert service.process_job(blank.job_id).status == "failed"
    assert service.list_documents() == []
    assert service.list_jobs()[0].status == "failed"


def test_service_processes_pdf_ocr_fallback_with_page_provenance(
    tmp_path: Path, engine: Engine
) -> None:
    ocr_calls: list[int] = []

    def fake_ocr(png: bytes, page: int) -> str:
        ocr_calls.append(page)
        assert png.startswith(b"\x89PNG")
        return "Coolant channels reduce peak cell temperature during fast charging."

    service, _ = _service(
        tmp_path,
        engine,
        ingestion=IngestionSettings(
            upload_dir=tmp_path / "uploads",
            ocr_min_chars=40,
            chunk_chars=100,
            chunk_overlap=20,
        ),
        ocr_fn=fake_ocr,
    )
    job = service.enqueue_upload("scan.bin", _pdf_bytes([""]), media_type="application/pdf")
    assert job.media_type == "pdf"
    completed = service.process_job(job.job_id)
    assert completed.status == "completed"
    assert completed.ocr_used is True
    assert ocr_calls == [1]
    assert "ocr_used:page:1" in completed.warnings
    assert completed.total_pages == 1
    detail = service.get_document(completed.document_id or 0)
    assert detail.ocr_used is True
    assert detail.title == "Engineering Report"
    assert detail.authors == ["Ada Lovelace"]
    assert detail.chunks
    assert all(chunk.page == 1 for chunk in detail.chunks)
    assert "Coolant channels reduce" in " ".join(chunk.text for chunk in detail.chunks)


def test_extract_document_knowledge_filters_grounding_caches_and_replaces(
    tmp_path: Path, engine: Engine
) -> None:
    def knowledge_fn(content: str) -> DocumentKnowledge:
        base = _doc1_knowledge(content)
        return base.model_copy(
            update={
                "concepts": [
                    *base.concepts,
                    ExtractedConcept(
                        name="Hallucinated Coating",
                        concept_type="MATERIAL",
                        confidence=0.9,
                        chunk_index=0,
                        evidence_quote="a quote that is not present",
                    ),
                    ExtractedConcept(
                        name="Pump",
                        concept_type="NOT_ALLOWED",
                        confidence=0.8,
                        chunk_index=0,
                        evidence_quote="Pump forces coolant flow",
                    ),
                ],
                "claims": [
                    *base.claims,
                    ExtractedClaim(
                        subject="Pump",
                        predicate="improves",
                        object="Efficiency",
                        confidence=0.7,
                        chunk_index=0,
                        evidence_quote="not present either",
                    ),
                ],
            }
        )

    service, fake = _service(
        tmp_path,
        engine,
        completion=_FakeCompletion(knowledge_fn=knowledge_fn),
    )
    markdown = b"# Battery Cooling\n\nPump forces coolant flow through the cold plate. Coolant flow lowers peak cell temperature."
    job = service.enqueue_upload("cooling.md", markdown)
    processed = service.process_job(job.job_id)
    document_id = processed.document_id
    assert document_id is not None

    result = service.extract_document_knowledge(document_id)
    assert result.cached is False
    assert result.concept_count == 3
    assert result.claim_count == 2
    assert result.evidence_span_count == 2
    assert result.rejected_count >= 3
    assert any("ungrounded_concept:Hallucinated Coating" in w for w in result.warnings)
    assert any("invalid_concept_type:Pump:NOT_ALLOWED" in w for w in result.warnings)
    assert len(fake.calls) == 1
    assert fake.schema_calls == ["DocumentKnowledge"]
    job = next(item for item in service.list_jobs())
    with session_scope(engine) as session:
        stored_job = IngestionRepository(session).get_job(job.job_id)
        assert stored_job is not None
        marker = stored_job.parsed_metadata["knowledge_extraction"]
        assert marker["schema_version"] == "claims-v2"
        assert marker["content_sha256"] == stored_job.content_sha256
        assert marker["rejected_counts"]["ungrounded_concept"] == 1
        assert marker["rejected_counts"]["invalid_concept_type"] == 1
        assert marker["rejected_counts"]["ungrounded_claim"] == 1

    cached = service.extract_document_knowledge(document_id)
    assert cached.cached is True
    assert cached.concept_count == 3
    assert cached.claim_count == 2
    assert cached.warnings == result.warnings
    assert len(fake.calls) == 1

    forced = service.extract_document_knowledge(document_id, force=True)
    assert forced.cached is False
    assert len(fake.calls) == 2

    detail = service.get_document(document_id)
    assert detail.knowledge_extracted is True
    assert detail.concept_count == 3
    assert detail.claim_count == 2
    assert {concept.name for concept in detail.concepts} == {
        "Pump",
        "Coolant Flow",
        "Peak Cell Temperature",
    }
    pump = next(concept for concept in detail.concepts if concept.name == "Pump")
    assert pump.evidence_quotes
    assert {claim.predicate for claim in detail.claims} == {"causes", "affects"}
    causes_claim = next(claim for claim in detail.claims if claim.predicate == "causes")
    assert causes_claim.claim_key
    assert causes_claim.polarity == "positive"
    assert len(causes_claim.evidence) == 1
    span = causes_claim.evidence[0]
    assert span.document_id == document_id
    assert span.chunk_index == 0
    assert span.verified is True
    assert span.start_char is not None and span.end_char is not None
    assert span.quote == "Pump forces coolant flow"
    evidence_text = detail.chunks[span.chunk_index].text
    assert evidence_text[span.start_char : span.end_char] == span.quote
    assert any("knowledge_extraction" in item.parsed_metadata for item in service.list_jobs())

    with pytest.raises(LookupError, match="not found"):
        service.extract_document_knowledge(999)


def test_extract_document_knowledge_cache_invalidates_on_content_hash(
    tmp_path: Path, engine: Engine
) -> None:
    service, fake = _service(
        tmp_path,
        engine,
        completion=_FakeCompletion(knowledge_fn=_doc1_knowledge),
    )
    processed = service.process_job(
        service.enqueue_upload(
            "cooling.md",
            b"# Battery Cooling\n\nPump forces coolant flow through the cold plate. Coolant flow lowers peak cell temperature.",
        ).job_id
    )
    document_id = processed.document_id
    assert document_id is not None
    first = service.extract_document_knowledge(document_id)
    assert first.cached is False
    assert len(fake.calls) == 1

    with session_scope(engine) as session:
        job = IngestionRepository(session).get_completed_by_document_id(document_id)
        assert job is not None
        metadata = dict(job.parsed_metadata or {})
        marker = dict(metadata["knowledge_extraction"])
        marker["content_sha256"] = "stale-content-hash"
        metadata["knowledge_extraction"] = marker
        job.parsed_metadata = metadata
        session.flush()

    refreshed = service.extract_document_knowledge(document_id)
    assert refreshed.cached is False
    assert len(fake.calls) == 2


def test_extract_document_knowledge_persists_multiple_verified_spans(
    tmp_path: Path, engine: Engine
) -> None:
    def knowledge_fn(content: str) -> DocumentKnowledge:
        return DocumentKnowledge(
            concepts=[
                ExtractedConcept(
                    name="Pump",
                    concept_type="COMPONENT",
                    confidence=0.9,
                    chunk_index=0,
                    evidence_quote="Pump forces coolant flow",
                )
            ],
            claims=[
                ExtractedClaim(
                    subject="Pump",
                    predicate="causes",
                    object="Coolant Flow",
                    confidence=0.9,
                    chunk_index=0,
                    evidence_quote="Pump forces coolant flow",
                    polarity="positive",
                    qualifiers=["steady state", "low noise"],
                    evidence=[
                        EvidenceSpan(chunk_index=0, quote="Pump forces coolant flow"),
                        EvidenceSpan(
                            chunk_index=0,
                            quote="coolant flow\n lowers peak cell temperature",
                        ),
                    ],
                )
            ],
        )

    service, _ = _service(
        tmp_path,
        engine,
        completion=_FakeCompletion(knowledge_fn=knowledge_fn),
    )
    processed = service.process_job(
        service.enqueue_upload(
            "cooling.md",
            b"# Battery Cooling\n\nPump forces coolant flow. Coolant flow lowers peak cell temperature.",
        ).job_id
    )
    document_id = processed.document_id
    assert document_id is not None

    result = service.extract_document_knowledge(document_id)
    assert result.claim_count == 1
    detail = service.get_document(document_id)
    claim = detail.claims[0]
    assert claim.qualifiers == ["low noise", "steady state"]
    assert len(claim.evidence) == 2
    first, second = claim.evidence
    assert first.verification_method == "exact"
    assert first.quote == "Pump forces coolant flow"
    assert second.verification_method == "normalized_whitespace"
    assert second.quote == "Coolant flow lowers peak cell temperature"
    chunk = detail.chunks[0]
    assert chunk.text[first.start_char or 0 : first.end_char or 0] == first.quote
    assert chunk.text[second.start_char or 0 : second.end_char or 0] == second.quote
    assert second.document_start_offset is not None
    assert second.document_end_offset is not None


def test_extract_document_knowledge_respects_max_claims_per_document(
    tmp_path: Path, engine: Engine
) -> None:
    def knowledge_fn(content: str) -> DocumentKnowledge:
        return DocumentKnowledge(
            concepts=[
                ExtractedConcept(
                    name="Pump",
                    concept_type="COMPONENT",
                    confidence=0.9,
                    chunk_index=0,
                    evidence_quote="Pump forces coolant flow",
                )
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
                    predicate="affects",
                    object="Peak Cell Temperature",
                    confidence=0.8,
                    chunk_index=0,
                    evidence_quote="Coolant flow lowers peak cell temperature",
                ),
            ],
        )

    service, _ = _service(
        tmp_path,
        engine,
        completion=_FakeCompletion(knowledge_fn=knowledge_fn),
        ingestion=IngestionSettings(
            upload_dir=tmp_path / "uploads",
            max_claims_per_document=1,
        ),
    )
    processed = service.process_job(
        service.enqueue_upload(
            "cooling.md",
            b"# Battery Cooling\n\nPump forces coolant flow. Coolant flow lowers peak cell temperature.",
        ).job_id
    )
    document_id = processed.document_id
    assert document_id is not None

    result = service.extract_document_knowledge(document_id)
    assert result.claim_count == 1
    assert "claims_truncated:2->1" in result.warnings
    detail = service.get_document(document_id)
    assert len(detail.claims) == 1


def test_run_discovery_creates_grounded_report_artifacts_and_caches_extraction(
    tmp_path: Path, engine: Engine
) -> None:
    completion = _FakeCompletion(
        knowledge_fn=_discovery_knowledge,
        draft_fn=_grounded_draft,
    )
    service, fake = _service(tmp_path, engine, completion=completion)
    doc1 = service.process_job(
        service.enqueue_upload(
            "battery_cooling.md",
            b"# Battery Cooling\n\nPump forces coolant flow through the cold plate. Coolant flow lowers peak cell temperature.",
        ).job_id
    )
    doc2 = service.process_job(
        service.enqueue_upload(
            "pack_safety.md",
            b"# Pack Safety\n\nCoolant flow prevents thermal runaway in lithium-ion packs. Thermal runaway degrades pack safety.",
        ).job_id
    )
    assert doc1.document_id == 1
    assert doc2.document_id == 2

    detail = service.run_discovery("Can coolant flow prevent thermal runaway?")

    assert detail.status == "completed"
    assert detail.error is None
    assert detail.domain_profile == "engineering"
    assert detail.document_ids == [1, 2]
    assert detail.hypothesis_count == 1
    assert detail.warning_count == 0
    assert detail.warnings == []
    report = detail.report
    assert report is not None
    assert report.run_id == detail.run_id
    assert report.query == "Can coolant flow prevent thermal runaway?"
    assert report.summary == "The uploaded reports support a coolant-flow mechanism."
    assert len(report.hypotheses) == 1
    hypothesis = report.hypotheses[0]
    assert hypothesis.mechanism_chain == [
        "Coolant Flow",
        "Peak Cell Temperature",
        "Thermal Runaway",
    ]
    assert len(hypothesis.evidence) == 2
    assert report.relevant_concepts[0] in {"Coolant Flow", "Thermal Runaway"}
    bridge_names = {bridge.normalized_name for bridge in report.bridges}
    assert "coolant flow" in bridge_names
    coolant_bridge = next(
        bridge for bridge in report.bridges if bridge.normalized_name == "coolant flow"
    )
    assert coolant_bridge.document_count == 2
    assert coolant_bridge.document_ids == [1, 2]
    assert coolant_bridge.supporting_claims
    assert report.graph.document_count == 2
    assert report.graph.concept_count == 4
    assert report.graph.claim_count == 3
    assert report.graph.community_count == len(report.communities) > 0
    assert report.patterns
    assert report.pattern_version == "pattern-v1"
    assert report.domain_profile_version == "1"
    assert report.validation_template == "engineering-validation-plan:engineering-validation-v1"
    assert len(report.scoring_profile_hash) == 64
    assert detail.pattern_count == len(report.patterns)
    assert report.bridge_paths
    assert any(
        "concept:coolant flow" in path.nodes and "concept:thermal runaway" in path.nodes
        for path in report.bridge_paths
    )
    assert any(path.supporting_documents for path in report.bridge_paths)
    assert len(report.evidence_chunks) == 2
    assert {chunk.document_id for chunk in report.evidence_chunks} == {1, 2}

    json_path = Path(detail.report_json_path or "")
    markdown_path = Path(detail.report_markdown_path or "")
    assert json_path == tmp_path / "reports" / "local" / detail.run_id / "report.json"
    assert markdown_path == tmp_path / "reports" / "local" / detail.run_id / "report.md"
    assert json_path.is_file()
    assert markdown_path.is_file()
    assert LocalDiscoveryReport.model_validate_json(json_path.read_text(encoding="utf-8")) == report
    markdown_text = markdown_path.read_text(encoding="utf-8")
    assert "# Synapse Local Corpus Discovery Report" in markdown_text
    assert "## Communities" in markdown_text
    assert "## Bridge Paths" in markdown_text
    assert "## Detected Patterns" in markdown_text
    assert service.get_local_run_report_json(detail.run_id) == json_path.read_text(encoding="utf-8")
    assert service.get_local_run_report_markdown(detail.run_id) == markdown_path.read_text(
        encoding="utf-8"
    )

    assert [item.run_id for item in service.list_local_runs()] == [detail.run_id]
    assert service.get_local_run(detail.run_id).report == report
    assert fake.schema_calls == [
        "DocumentKnowledge",
        "DocumentKnowledge",
        "LocalDiscoveryDraft",
    ]
    assert "Research query: Can coolant flow prevent thermal runaway?" in "\n".join(
        str(message["content"]) for message in fake.calls[-1]["messages"]
    )

    # A second run reuses extracted knowledge and only calls synthesis again.
    second = service.run_discovery("Can coolant flow prevent thermal runaway?")
    assert second.status == "completed"
    assert fake.schema_calls == [
        "DocumentKnowledge",
        "DocumentKnowledge",
        "LocalDiscoveryDraft",
        "LocalDiscoveryDraft",
    ]

    # Force extraction re-runs knowledge extraction for both documents.
    forced = service.run_discovery(
        "Can coolant flow prevent thermal runaway?",
        document_ids=[1, 2],
        force_extract=True,
    )
    assert forced.status == "completed"
    assert fake.schema_calls[-3:] == [
        "DocumentKnowledge",
        "DocumentKnowledge",
        "LocalDiscoveryDraft",
    ]
    assert len(service.list_local_runs()) == 3

    # Artifact getters fall back to the stored report when files are removed.
    json_path.unlink()
    markdown_path.unlink()
    assert (
        LocalDiscoveryReport.model_validate_json(service.get_local_run_report_json(detail.run_id))
        == report
    )
    assert "# Synapse Local Corpus Discovery Report" in service.get_local_run_report_markdown(
        detail.run_id
    )


def test_run_discovery_writes_and_verifies_audit_bundle(tmp_path: Path, engine: Engine) -> None:
    completion = _FakeCompletion(
        knowledge_fn=_discovery_knowledge,
        draft_fn=_grounded_draft,
    )
    service, _ = _service(tmp_path, engine, completion=completion)
    service.process_job(
        service.enqueue_upload(
            "battery_cooling.md",
            b"# Battery Cooling\n\nPump forces coolant flow through the cold plate. "
            b"Coolant flow lowers peak cell temperature.",
        ).job_id
    )
    service.process_job(
        service.enqueue_upload(
            "pack_safety.md",
            b"# Pack Safety\n\nCoolant flow prevents thermal runaway in lithium-ion packs. "
            b"Thermal runaway degrades pack safety.",
        ).job_id
    )

    detail = service.run_discovery("Can coolant flow prevent thermal runaway?")

    assert detail.status == "completed"
    report_dir = tmp_path / "reports" / "local" / detail.run_id
    bundle_path = report_dir / AUDIT_BUNDLE_FILENAME
    assert bundle_path.is_file()
    assert detail.audit_bundle_path == str(bundle_path.resolve())
    assert detail.audit_bundle_hash is not None and len(detail.audit_bundle_hash) == 64
    assert detail.audit_bundle_schema_version == "audit-bundle-v1"
    bundle = load_audit_bundle(bundle_path)
    assert bundle.subject.kind == "local_run"
    assert bundle.subject.id == detail.run_id
    assert bundle.subject.status == "completed"
    assert bundle.config.hash_source == "canonical_sanitized_config"
    assert "upload_dir" not in bundle.config.sanitized_config
    assert [item.id for item in bundle.inputs.items] == ["1", "2"]
    assert bundle.evidence.by_kind["hypothesis_evidence"] == 2
    assert bundle.evidence.by_kind["pattern_evidence"] >= 2
    assert bundle.inputs.query == "Can coolant flow prevent thermal runaway?"
    report = verify_local_run_audit(engine, detail.run_id)
    assert report.verified is True
    assert "db_consistency" in report.checks

    report_json = Path(detail.report_json_path or "")
    original_json = report_json.read_bytes()
    tampered_json = original_json.replace(b"coolant", b"COOLANT", 1)
    assert len(tampered_json) == len(original_json)
    report_json.write_bytes(tampered_json)
    tampered = verify_audit_bundle_file(bundle_path, artifact_root=report_dir, engine=engine)
    assert tampered.verified is False
    assert "artifact_hash_mismatch" in tampered.error_codes
    report_json.write_bytes(original_json)
    assert verify_local_run_audit(engine, detail.run_id).verified is True

    forged = bundle.model_copy(deep=True)
    forged.summary.warnings.append("tampered")
    write_audit_bundle(bundle_path, forged)
    report = verify_local_run_audit(engine, detail.run_id)
    assert "bundle_hash_mismatch" in report.error_codes

    rehashed = bundle.model_copy(deep=True)
    rehashed.summary.warnings.append("tampered")
    rehashed.bundle_hash = compute_bundle_hash(rehashed)
    write_audit_bundle(bundle_path, rehashed)
    report = verify_local_run_audit(engine, detail.run_id)
    assert "db_bundle_metadata_mismatch" in report.error_codes

    write_audit_bundle(bundle_path, bundle)
    assert verify_local_run_audit(engine, detail.run_id).verified is True


def test_run_discovery_detects_contradictions_gaps_and_transfers(
    tmp_path: Path, engine: Engine
) -> None:
    completion = _FakeCompletion(
        knowledge_fn=_pattern_knowledge,
        draft_fn=_pattern_draft,
    )
    service, fake = _service(tmp_path, engine, completion=completion)
    service.process_job(
        service.enqueue_upload(
            "battery_cooling.md",
            b"# Battery Cooling\n\nPump forces coolant flow. "
            b"Coolant flow improves thermal stability.",
        ).job_id
    )
    service.process_job(
        service.enqueue_upload(
            "pack_safety.md",
            b"# Pack Safety\n\nCoolant flow degrades thermal stability. "
            b"Coolant flow prevents thermal runaway.",
        ).job_id
    )

    detail = service.run_discovery(
        "How does coolant flow affect thermal stability and thermal runaway?"
    )

    assert detail.status == "completed"
    report = detail.report
    assert report is not None
    kinds = {pattern.kind for pattern in report.patterns}
    assert {"contradiction", "gap", "cross_domain_transfer"} <= kinds
    contradiction = next(pattern for pattern in report.patterns if pattern.kind == "contradiction")
    assert contradiction.subject == "Coolant Flow"
    assert contradiction.object == "Thermal Stability"
    assert contradiction.document_ids == [1, 2]
    assert {evidence.document_id for evidence in contradiction.evidence} == {1, 2}
    transfer = next(
        pattern
        for pattern in report.patterns
        if pattern.kind == "cross_domain_transfer"
        and pattern.subject == "Pump"
        and pattern.object == "Thermal Runaway"
    )
    assert transfer.metadata["bridge_concept"] == "Coolant Flow"
    assert transfer.document_ids == [1, 2]
    assert all(pattern.evidence for pattern in report.patterns)
    assert detail.pattern_count == len(report.patterns)
    assert report.pattern_version == "pattern-v1"

    markdown = service.get_local_run_report_markdown(detail.run_id)
    assert "## Detected Patterns" in markdown
    assert "Contradiction: Coolant Flow / Thermal Stability" in markdown
    assert "Cross-domain transfer: Pump → Coolant Flow → Thermal Runaway" in markdown
    assert "Detected patterns:" in "\n".join(
        str(message["content"]) for message in fake.calls[-1]["messages"]
    )


def _evidence_trail_plan() -> StructuredValidationPlan:
    template = get_domain_profile("engineering").validation
    return StructuredValidationPlan(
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


def _evidence_trail_draft(content: str) -> LocalDiscoveryDraft:
    assert "Detected patterns:" in content
    return LocalDiscoveryDraft(
        summary="Coolant flow evidence supports a traceable mechanism.",
        hypotheses=[
            LocalHypothesis(
                statement="Coolant flow may prevent thermal runaway.",
                mechanism_chain=["Pump", "Coolant Flow", "Thermal Runaway"],
                rationale="Grounded in both uploaded reports.",
                confidence=0.8,
                structured_plan=_evidence_trail_plan(),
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


def test_local_evidence_trail_resolves_structured_plan_patterns_bridge_paths_and_claims(
    tmp_path: Path, engine: Engine
) -> None:
    completion = _FakeCompletion(
        knowledge_fn=_pattern_knowledge,
        draft_fn=_evidence_trail_draft,
    )
    service, _ = _service(tmp_path, engine, completion=completion)
    service.process_job(
        service.enqueue_upload(
            "battery_cooling.md",
            b"# Battery Cooling\n\nPump forces coolant flow. "
            b"Coolant flow improves thermal stability.",
        ).job_id
    )
    service.process_job(
        service.enqueue_upload(
            "pack_safety.md",
            b"# Pack Safety\n\nCoolant flow degrades thermal stability. "
            b"Coolant flow prevents thermal runaway.",
        ).job_id
    )

    detail = service.run_discovery(
        "How does coolant flow affect thermal stability and thermal runaway?"
    )
    assert detail.status == "completed"

    view = service.get_evidence_trail(detail.run_id)

    assert view.schema_version == "evidence-trail-v1"
    assert view.subject_kind == "local_run"
    assert view.subject_id == detail.run_id
    assert view.integrity_ok is True
    assert view.counts.dangling == 0
    root_kinds = {root.root_kind for root in view.roots}
    assert {
        "hypothesis",
        "structured_plan_item",
        "pattern",
        "bridge",
        "bridge_path",
        "claim",
    } <= root_kinds

    plan_roots = [root for root in view.roots if root.root_kind == "structured_plan_item"]
    assert plan_roots
    plan_record = next(
        record for root in plan_roots for record in root.records if record.status == "verified"
    )
    assert plan_record.quote is not None
    assert plan_record.quote.verified is True
    assert plan_record.quote.chunk_index == 0
    assert plan_record.quote.source_locator.startswith("hypotheses[0].structured_plan.")
    assert plan_record.document is not None
    assert plan_record.document.title == "Battery Cooling"
    assert plan_record.document.filename == "battery_cooling.md"
    assert plan_record.document.kind == "document"
    assert plan_record.graph is not None
    assert "concept:pump" in plan_record.graph.node_ids

    contradiction_root = next(
        root
        for root in view.roots
        if root.root_kind == "pattern" and root.attributes.get("kind") == "contradiction"
    )
    assert contradiction_root.status == "verified"
    roles = {record.attributes.get("role") for record in contradiction_root.records}
    assert {"positive", "negative"} <= roles
    assert any(
        record.attributes.get("effective_polarity") == "negative"
        for record in contradiction_root.records
    )
    assert contradiction_root.graph is not None
    assert contradiction_root.graph.edge is not None
    assert contradiction_root.graph.edge.kind == "pattern:contradiction"
    assert any(
        record.document is not None and record.document.title in {"Battery Cooling", "Pack Safety"}
        for record in contradiction_root.records
    )

    path_roots = [root for root in view.roots if root.root_kind == "bridge_path"]
    assert path_roots
    assert any(
        record.relation == "path_claim" and record.status == "verified"
        for root in path_roots
        for record in root.records
    )
    assert all(root.status != "dangling_reference" for root in path_roots)
    path_root = next(
        root
        for root in path_roots
        if any(record.relation == "path_claim" for record in root.records)
    )
    assert path_root.graph is not None
    assert path_root.graph.path_hash
    assert path_root.graph.community_ids

    claim_roots = [root for root in view.roots if root.root_kind == "claim"]
    assert claim_roots
    assert any(
        record.status == "verified" and record.quote is not None
        for root in claim_roots
        for record in root.records
    )

    focused = service.get_evidence_trail(
        detail.run_id,
        query=EvidenceTrailQuery(focus="pattern", focus_id=contradiction_root.root_id),
    )
    assert [root.root_id for root in focused.roots] == [contradiction_root.root_id]
    assert view.model_dump(mode="json") == service.get_evidence_trail(detail.run_id).model_dump(
        mode="json"
    )


def test_local_evidence_trail_bounds_quote_truncation_and_graph_warning(
    tmp_path: Path, engine: Engine
) -> None:
    ingestion = IngestionSettings(
        upload_dir=tmp_path / "uploads",
        chunk_chars=4000,
        chunk_overlap=0,
    )
    service, _ = _service(tmp_path, engine, ingestion=ingestion)
    long_quote = "Coolant flow " + "maintains stable thermal conditions " * 16 + "in the pack."
    assert 500 < len(long_quote) < 1000
    job = service.enqueue_upload(
        "long_cooling.md",
        f"# Long Cooling\n\n{long_quote}".encode(),
    )
    processed = service.process_job(job.job_id)
    document_id = processed.document_id
    assert document_id is not None
    with session_scope(engine) as session:
        repo = LocalRunRepository(session)
        run = repo.create_run(
            query="Long quote trace",
            domain_profile="engineering",
            document_ids=[document_id],
        )
        run_id = run.id
        report = LocalDiscoveryReport(
            run_id=run_id,
            query="Long quote trace",
            domain_profile="engineering",
            document_ids=[document_id],
            generated_at=utcnow().isoformat(),
            summary="Long quote summary",
            hypotheses=[
                LocalHypothesis(
                    statement="Coolant flow may maintain stable thermal conditions.",
                    mechanism_chain=["Coolant Flow", "Thermal Runaway"],
                    rationale="Grounded in the long quote.",
                    confidence=0.8,
                    validation_plan=["Run a long-duration thermal test."],
                    evidence=[
                        LocalEvidenceReference(
                            document_id=document_id,
                            chunk_index=0,
                            quote=long_quote,
                        )
                        for _ in range(3)
                    ],
                )
            ],
            graph=LocalGraphSummary(
                document_count=1,
                concept_count=1,
                claim_count=0,
                graph_nodes=1,
                graph_edges=0,
            ),
        )
        repo.mark_completed(
            run_id,
            report=report.model_dump(mode="json"),
            report_json_path="",
            report_markdown_path="",
            warnings=[],
        )

    full = service.get_evidence_trail(run_id)
    assert len(full.roots) == 1
    root = full.roots[0]
    assert root.root_kind == "hypothesis"
    assert len(root.records) == 3
    assert full.counts.quote_chars == 3 * len(long_quote)
    assert any(issue.code == "graph_unavailable" for issue in full.issues)

    truncated = service.get_evidence_trail(
        run_id,
        query=EvidenceTrailQuery(max_quote_chars=100),
    )
    truncated_records = truncated.roots[0].records
    assert len(truncated_records) == 3
    assert all(record.quote is not None for record in truncated_records)
    assert all(record.quote.truncated for record in truncated_records if record.quote)
    assert all(len(record.quote.text) == 100 for record in truncated_records if record.quote)
    assert all(
        record.quote.quote_sha256 == quote_hash(long_quote)
        for record in truncated_records
        if record.quote
    )
    assert truncated.counts.quote_chars == 300

    char_bounded = service.get_evidence_trail(
        run_id,
        query=EvidenceTrailQuery(max_quote_chars=5_000, max_total_chars=1_000),
    )
    assert char_bounded.truncated is True
    assert "max_total_chars" in char_bounded.truncation_reasons
    assert len(char_bounded.roots[0].records) == 1
    assert char_bounded.counts.quote_chars == len(long_quote)
    assert char_bounded.counts.quote_chars <= 1_000

    record_bounded = service.get_evidence_trail(
        run_id,
        query=EvidenceTrailQuery(max_quote_chars=5_000, max_total_records=2),
    )
    assert record_bounded.truncated is True
    assert "max_total_records" in record_bounded.truncation_reasons
    assert len(record_bounded.roots[0].records) == 2
    assert record_bounded.counts.records == 2


def test_run_discovery_verifies_structured_plans_and_profile_overrides(
    tmp_path: Path, engine: Engine
) -> None:
    completion = _FakeCompletion(
        knowledge_fn=_discovery_knowledge,
        draft_fn=_structured_plan_draft,
    )
    service, _ = _service(tmp_path, engine, completion=completion)
    service.process_job(
        service.enqueue_upload(
            "battery_cooling.md",
            b"# Battery Cooling\n\nPump forces coolant flow through the cold plate. "
            b"Coolant flow lowers peak cell temperature.",
        ).job_id
    )
    service.process_job(
        service.enqueue_upload(
            "pack_safety.md",
            b"# Pack Safety\n\nCoolant flow prevents thermal runaway in lithium-ion packs. "
            b"Thermal runaway degrades pack safety.",
        ).job_id
    )

    detail = service.run_discovery(
        "Can coolant flow prevent thermal runaway?",
        domain_profile_overrides={
            "validation": {"version": "custom-validation-v2"},
            "scoring": {"thresholds": {"novel_threshold": 85.0, "semi_novel_threshold": 45.0}},
        },
    )

    assert detail.status == "completed"
    report = detail.report
    assert report is not None
    assert report.validation_template == ("engineering-validation-plan:custom-validation-v2")
    assert report.scoring_profile_hash
    hypothesis = report.hypotheses[0]
    assert hypothesis.structured_plan is not None
    assert hypothesis.structured_plan.objective == ("Validate coolant flow effects on pack safety.")
    assert hypothesis.validation_plan
    assert hypothesis.validation_plan[0].startswith("Objective:")
    markdown = service.get_local_run_report_markdown(detail.run_id)
    assert "#### Experimental Design" in markdown
    assert "**Experimental Design test**" in markdown
    assert 'Document 1, chunk 0: "Coolant flow lowers peak cell temperature."' in markdown


def test_run_discovery_uses_cached_hybrid_retrieval_and_semantic_edges(
    tmp_path: Path, engine: Engine
) -> None:
    calls: list[list[str]] = []

    def fake_embed(texts: list[str]) -> list[list[float]]:
        calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            if "prevents thermal runaway" in text:
                vectors.append([0.9, 0.1])
            elif "coolant" in text.lower() and "pump" in text.lower():
                vectors.append([1.0, 0.0])
            elif "coolant" in text.lower():
                vectors.append([0.95, 0.05])
            else:
                vectors.append([0.0, 1.0])
        return vectors

    completion = _FakeCompletion(
        knowledge_fn=_discovery_knowledge,
        draft_fn=_grounded_draft,
    )
    service, _ = _service(
        tmp_path,
        engine,
        completion=completion,
        embedding_service=CachedEmbeddingService(
            embedder=fake_embed,
            engine=engine,
            model="embed-local",
        ),
    )
    service.process_job(
        service.enqueue_upload(
            "battery_cooling.md",
            b"# Battery Cooling\n\nPump forces coolant flow through the cold plate. "
            b"Coolant flow lowers peak cell temperature.",
        ).job_id
    )
    service.process_job(
        service.enqueue_upload(
            "pack_safety.md",
            b"# Pack Safety\n\nCoolant flow prevents thermal runaway in lithium-ion packs. "
            b"Thermal runaway degrades pack safety.",
        ).job_id
    )

    detail = service.run_discovery("Can coolant flow prevent thermal runaway?")
    report = detail.report
    assert report is not None
    assert report.graph.semantic_edge_count == 1
    assert len(report.semantic_edges) == 1
    assert report.semantic_edges[0].model == "embed-local"
    assert all(chunk.semantic_score is not None for chunk in report.evidence_chunks)
    assert any(
        chunk.embedding_model == "embed-local" and chunk.semantic_score is not None
        for chunk in report.evidence_chunks
    )
    assert "Semantic Edges" in service.get_local_run_report_markdown(detail.run_id)
    provider_calls_after_first = len(calls)
    assert provider_calls_after_first == 2

    second = service.run_discovery("Can coolant flow prevent thermal runaway?")
    assert second.report is not None
    assert second.report.semantic_edges == report.semantic_edges
    assert len(calls) == provider_calls_after_first


def test_run_discovery_gracefully_falls_back_when_embeddings_fail(
    tmp_path: Path, engine: Engine
) -> None:
    completion = _FakeCompletion(
        knowledge_fn=_discovery_knowledge,
        draft_fn=_grounded_draft,
    )
    failing = CachedEmbeddingService(
        embedder=lambda texts: (_ for _ in ()).throw(RuntimeError("embedding down")),
        engine=engine,
        model="embed-failing",
    )
    service, _ = _service(tmp_path, engine, completion=completion, embedding_service=failing)
    service.process_job(
        service.enqueue_upload(
            "battery_cooling.md",
            b"# Battery Cooling\n\nPump forces coolant flow through the cold plate. "
            b"Coolant flow lowers peak cell temperature.",
        ).job_id
    )
    service.process_job(
        service.enqueue_upload(
            "pack_safety.md",
            b"# Pack Safety\n\nCoolant flow prevents thermal runaway in lithium-ion packs. "
            b"Thermal runaway degrades pack safety.",
        ).job_id
    )

    detail = service.run_discovery("Can coolant flow prevent thermal runaway?")

    report = detail.report
    assert report is not None
    assert report.evidence_chunks
    assert all(chunk.semantic_score is None for chunk in report.evidence_chunks)
    assert report.semantic_edges == []
    assert report.graph.semantic_edge_count == 0
    assert any("semantic_retrieval:embedding:embedding down" in w for w in report.warnings)
    assert any("semantic_graph:embedding:embedding down" in w for w in report.warnings)


def test_run_discovery_validation_and_failed_grounding_marks_run_failed(
    tmp_path: Path, engine: Engine
) -> None:
    def ungrounded_draft(content: str) -> LocalDiscoveryDraft:
        return LocalDiscoveryDraft(
            summary="Fabricated.",
            hypotheses=[
                LocalHypothesis(
                    statement="Coolant flow prevents thermal runaway.",
                    mechanism_chain=["Coolant Flow", "Thermal Runaway"],
                    rationale="Fabricated evidence.",
                    confidence=0.9,
                    validation_plan=["Check it."],
                    evidence=[
                        LocalEvidenceReference(
                            document_id=1,
                            chunk_index=0,
                            quote="this quote is not in the document",
                        )
                    ],
                )
            ],
        )

    service, fake = _service(
        tmp_path,
        engine,
        completion=_FakeCompletion(
            knowledge_fn=_discovery_knowledge,
            draft_fn=ungrounded_draft,
        ),
    )
    with pytest.raises(LocalCorpusError, match="no uploaded documents"):
        service.run_discovery("anything?")
    with pytest.raises(LocalCorpusError, match="empty"):
        service.run_discovery("   ")
    with pytest.raises(LookupError, match="unknown domain profile"):
        service.run_discovery("anything?", domain_profile="not-a-profile")

    processed = service.process_job(
        service.enqueue_upload(
            "battery.md",
            b"# Battery Cooling\n\nPump forces coolant flow. Coolant flow prevents thermal runaway.",
        ).job_id
    )
    document_id = processed.document_id
    assert document_id is not None
    with pytest.raises(LocalCorpusError, match="documents not found"):
        service.run_discovery("query", document_ids=[document_id, 999])
    with pytest.raises(LocalCorpusError, match="no documents selected"):
        service.run_discovery("query", document_ids=[])

    with pytest.raises(LocalCorpusError, match="no grounded hypotheses"):
        service.run_discovery("Can coolant flow prevent thermal runaway?")

    runs = service.list_local_runs()
    assert len(runs) == 1
    failed = runs[0]
    assert failed.status == "failed"
    assert failed.error is not None
    assert "no grounded hypotheses" in failed.error
    failed_detail = service.get_local_run(failed.run_id)
    assert failed_detail.report is None
    assert failed_detail.error == failed.error
    assert not (tmp_path / "reports" / "local" / failed.run_id / "report.json").exists()
    with pytest.raises(LocalCorpusError, match="no report"):
        service.get_local_run_report_json(failed.run_id)
    assert fake.schema_calls.count("DocumentKnowledge") == 1
    assert fake.schema_calls.count("LocalDiscoveryDraft") == 1


def test_parse_profile_overrides_validates_json_objects() -> None:
    assert parse_profile_overrides(None) is None
    assert parse_profile_overrides("   ") is None
    assert parse_profile_overrides('{"scoring":{"thresholds":{"novel_threshold":85}}}') == {
        "scoring": {"thresholds": {"novel_threshold": 85}}
    }
    with pytest.raises(LocalCorpusError, match="invalid profile overrides JSON"):
        parse_profile_overrides("{not json")
    with pytest.raises(LocalCorpusError, match="must be a JSON object"):
        parse_profile_overrides("[1, 2]")
