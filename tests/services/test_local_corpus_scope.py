"""Opt-in collection/project scope for local corpus discovery."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from synapse.clients.llm import LLMClient
from synapse.config import IngestionSettings, LLMSettings, Settings
from synapse.core.audit import verify_local_run_audit
from synapse.core.local_corpus import (
    LocalDiscoveryDraft,
    LocalDiscoveryReport,
    LocalEvidenceReference,
    LocalHypothesis,
    render_local_report_markdown,
)
from synapse.db.base import CollectionKind, PaperSource
from synapse.db.engine import session_scope
from synapse.db.repositories import PaperRepository
from synapse.domains.base import (
    DocumentKnowledge,
    ExtractedClaim,
    ExtractedConcept,
)
from synapse.services import (
    CollectionCreate,
    LibraryService,
    LocalCorpusError,
    LocalCorpusService,
    resolve_collection_scope,
)


class _FakeCompletion:
    def __init__(self, document_id: int) -> None:
        self.document_id = document_id
        self.calls = 0

    def __call__(self, **kwargs: Any) -> Any:
        self.calls += 1
        schema = kwargs["response_format"]
        assert isinstance(schema, type) and issubclass(schema, BaseModel)
        messages = kwargs["messages"]
        content = "\n".join(str(message["content"]) for message in messages)
        quote = (
            "Coolant flow prevents thermal runaway."
            if "prevents thermal runaway" in content
            else "Coolant flow lowers peak temperature."
        )
        if schema is DocumentKnowledge:
            payload: BaseModel = DocumentKnowledge(
                concepts=[
                    ExtractedConcept(
                        name="Coolant Flow",
                        concept_type="PROCESS",
                        confidence=0.95,
                        chunk_index=0,
                        evidence_quote=quote,
                    ),
                    ExtractedConcept(
                        name="Thermal Runaway",
                        concept_type="FAILURE_MODE",
                        confidence=0.9,
                        chunk_index=0,
                        evidence_quote=quote,
                    ),
                ],
                claims=[
                    ExtractedClaim(
                        subject="Coolant Flow",
                        predicate="affects",
                        object="Thermal Runaway",
                        confidence=0.9,
                        chunk_index=0,
                        evidence_quote=quote,
                    )
                ],
            )
        elif schema is LocalDiscoveryDraft:
            payload = LocalDiscoveryDraft(
                summary="Coolant flow affects thermal runaway.",
                hypotheses=[
                    LocalHypothesis(
                        statement="Coolant flow affects thermal runaway.",
                        mechanism_chain=["Coolant Flow", "Thermal Runaway"],
                        rationale="Grounded in the uploaded document.",
                        confidence=0.8,
                        validation_plan=["Measure thermal runaway under coolant flow."],
                        evidence=[
                            LocalEvidenceReference(
                                document_id=self.document_id,
                                chunk_index=0,
                                quote="Coolant flow prevents thermal runaway",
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


def _service(tmp_path: Path, engine: Any, document_id: int) -> LocalCorpusService:
    settings = Settings(
        _env_file=None,
        db={"url": str(engine.url)},
        report_dir=tmp_path / "reports",
        raw_cache_dir=tmp_path / "raw",
        ingestion=IngestionSettings(
            upload_dir=tmp_path / "uploads",
            chunk_chars=4000,
            chunk_overlap=0,
        ),
    )
    llm = LLMClient(
        settings=LLMSettings(api_key="test-key"),
        engine=engine,
        completion_fn=_FakeCompletion(document_id),
        cost_fn=lambda **_: 0.001,
        supports_schema_fn=lambda _model: True,
        sleep=lambda _: None,
        rng=lambda: 0.0,
    )
    return LocalCorpusService(engine=engine, settings=settings, llm=llm)


def test_local_discovery_collection_scope_selects_documents_and_provenance(
    tmp_path: Path, engine: Any
) -> None:
    library = LibraryService(engine=engine)
    project = library.create_collection(
        CollectionCreate(name="Local Project", kind=CollectionKind.PROJECT)
    )
    service = _service(tmp_path, engine, document_id=1)
    job1 = service.enqueue_upload(
        "cooling.md",
        b"# Cooling\n\nCoolant flow prevents thermal runaway.\n",
    )
    processed1 = service.process_job(job1.job_id)
    assert processed1.document_id is not None
    doc1_id = processed1.document_id
    job2 = service.enqueue_upload(
        "temperature.md",
        b"# Temperature\n\nCoolant flow lowers peak temperature.\n",
    )
    processed2 = service.process_job(job2.job_id)
    assert processed2.document_id is not None
    doc2_id = processed2.document_id

    with session_scope(engine) as session:
        p = PaperRepository(session).upsert(
            source=PaperSource.PUBMED,
            source_id="101",
            pmid="101",
            title="PubMed Paper",
        )
        pubmed_id = p.id
    library.add_paper_to_collection(project.id, doc1_id)
    library.add_paper_to_collection(project.id, pubmed_id)

    detail = service.run_discovery(
        "How does coolant flow affect thermal runaway?",
        collection_id=project.id,
    )
    assert detail.document_ids == [doc1_id]
    assert detail.collection_scope is not None
    assert detail.collection_scope.collection_id == project.id
    assert detail.collection_scope.local_document_ids == [doc1_id]
    assert "collection_scope_non_local_papers_ignored:1" in detail.collection_scope.warnings
    assert detail.report is not None
    assert detail.report.collection_scope is not None
    assert detail.report.collection_scope.scope_fingerprint == (
        detail.collection_scope.scope_fingerprint
    )

    report_path = Path(str(detail.report_json_path))
    report_payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_payload["collection_scope"]["collection_id"] == project.id
    markdown = Path(str(detail.report_markdown_path)).read_text(encoding="utf-8")
    assert "Scope collection" in markdown
    assert "Local Project" in markdown
    assert detail.audit_bundle_hash is not None
    audit_report = verify_local_run_audit(engine, detail.run_id)
    assert audit_report.verified is True

    collection_detail = library.get_collection(project.id)
    assert [run.run_id for run in collection_detail.runs] == [detail.run_id]
    assert collection_detail.runs[0].run_kind == "local"

    # Explicit document IDs are intersected/fail closed against the scope.
    with pytest.raises(LocalCorpusError, match="outside collection scope"):
        service.run_discovery(
            "Coolant flow",
            document_ids=[doc2_id],
            collection_id=project.id,
        )

    # Empty-scope collection fails before creating a run.
    empty = library.create_collection(CollectionCreate(name="No Local Docs"))
    with pytest.raises(LocalCorpusError, match="no completed uploaded documents"):
        service.run_discovery("Coolant flow", collection_id=empty.id)

    # Membership changes alter the resolved scope fingerprint.
    before = resolve_collection_scope(engine, collection_id=project.id, purpose="local")
    library.add_paper_to_collection(project.id, doc2_id)
    after = resolve_collection_scope(engine, collection_id=project.id, purpose="local")
    assert after.scope_fingerprint != before.scope_fingerprint
    assert after.local_document_ids == [doc1_id, doc2_id]

    # Legacy reports without scope remain valid and render unchanged.
    legacy_payload = dict(report_payload)
    legacy_payload.pop("collection_scope")
    legacy_report = LocalDiscoveryReport.model_validate(legacy_payload)
    assert legacy_report.collection_scope is None
    rendered = render_local_report_markdown(legacy_report)
    assert "Scope collection" not in rendered
