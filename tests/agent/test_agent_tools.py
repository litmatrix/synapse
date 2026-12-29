"""Bounded tool and fake-provider integration tests."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.engine import Engine

from synapse.agent import AgentRuntime
from synapse.config import Settings
from synapse.core.bridge_paths import BridgePath
from synapse.core.communities import Community
from synapse.core.local_corpus import (
    LocalDiscoveryReport,
    LocalEvidenceReference,
    LocalGraphSummary,
    LocalHypothesis,
)
from synapse.core.patterns import DiscoveryPattern, PatternEvidence
from synapse.core.validation import (
    StructuredValidationPlan,
    ValidationPlanItem,
    ValidationPlanSection,
)
from synapse.db.base import PaperSource
from synapse.db.engine import session_scope
from synapse.db.repositories import (
    DocumentRepository,
    IngestionRepository,
    LocalKnowledgeRepository,
    LocalRunRepository,
    PaperRepository,
    RunRepository,
)
from synapse.domains.base import (
    DocumentChunk,
    DocumentSection,
    EvidenceSpan,
    StoredClaim,
    StoredConcept,
)
from synapse.domains.registry import get_domain_profile
from synapse.services.local_corpus import LocalCorpusService


def _seed_documents(agent_context: Any, tmp_path: Path) -> dict[str, Any]:
    engine: Engine = agent_context.engine
    with session_scope(engine) as session:
        papers = PaperRepository(session)
        paper1 = papers.upsert(
            source=PaperSource.PUBMED,
            source_id="101",
            pmid="101",
            title="Coolant Flow Study",
            abstract="Coolant flow improves thermal stability.",
            pub_year=2024,
        )
        paper2 = papers.upsert(
            source=PaperSource.MANUAL,
            source_id="upload-1",
            title="Local Cooling Note",
            abstract="Coolant flow prevents thermal runaway.",
        )
        paper3 = papers.upsert(
            source=PaperSource.PUBMED,
            source_id="102",
            pmid="102",
            title="Another Coolant Paper",
        )
        ingestion = IngestionRepository(session)
        job = ingestion.create_job(
            filename="cooling.md",
            media_type="text/markdown",
            content_sha256="a" * 64,
            byte_size=100,
            file_path=str(tmp_path / "cooling.md"),
        )
        ingestion.mark_completed(
            job.id,
            document_id=paper2.id,
            parsed_metadata={},
            warnings=[],
            pages_processed=1,
            total_pages=1,
            ocr_used=False,
        )
        DocumentRepository(session).replace_structure(
            paper2.id,
            sections=[
                DocumentSection(
                    section_index=0,
                    title="Cooling",
                    level=1,
                    text="Coolant flow prevents thermal runaway in cells.",
                )
            ],
            chunks=[
                DocumentChunk(
                    chunk_index=0,
                    section_index=0,
                    text="Coolant flow prevents thermal runaway in cells.",
                    start_offset=0,
                    end_offset=45,
                    page=1,
                ),
                DocumentChunk(
                    chunk_index=1,
                    section_index=0,
                    text="Coolant is pumped through channels.",
                    start_offset=46,
                    end_offset=80,
                    page=1,
                ),
            ],
        )
        knowledge = LocalKnowledgeRepository(session)
        knowledge.replace_concepts(
            paper2.id,
            [
                StoredConcept(
                    document_id=paper2.id,
                    normalized_name="coolant flow",
                    name="Coolant Flow",
                    concept_type="parameter",
                    mention_count=1,
                    confidence=0.9,
                    evidence_quotes=[{"quote": "Coolant flow prevents thermal runaway."}],
                )
            ],
        )
        knowledge.replace_claims(
            paper2.id,
            [
                StoredClaim(
                    document_id=paper2.id,
                    subject="coolant flow",
                    predicate="prevents",
                    object="thermal runaway",
                    subject_normalized="coolant flow",
                    object_normalized="thermal runaway",
                    confidence=0.9,
                    chunk_index=0,
                    evidence_quote="Coolant flow prevents thermal runaway in cells.",
                    polarity="positive",
                    evidence=[
                        EvidenceSpan(
                            document_id=paper2.id,
                            chunk_index=0,
                            page=1,
                            quote="Coolant flow prevents thermal runaway in cells.",
                            quote_hash="b" * 64,
                            start_char=0,
                            end_char=45,
                            verification_method="exact",
                            verified=True,
                        )
                    ],
                )
            ],
        )
    return {"paper1_id": paper1.id, "paper2_id": paper2.id, "paper3_id": paper3.id}


def _seed_local_run(agent_context: Any, tmp_path: Path, paper_id: int) -> str:
    engine: Engine = agent_context.engine
    profile = get_domain_profile("engineering")
    plan_sections: list[ValidationPlanSection] = []
    for section in profile.validation.sections:
        item_count = max(1, section.min_items)
        plan_sections.append(
            ValidationPlanSection(
                name=section.name,
                title=section.title,
                items=[
                    ValidationPlanItem(
                        title=f"{section.title} item {index + 1}",
                        description="Concrete bounded validation step.",
                        linked_steps=[1],
                        evidence=[
                            {
                                "document_id": paper_id,
                                "chunk_index": 0,
                                "quote": "Coolant flow prevents thermal runaway in cells.",
                            }
                        ],
                    )
                    for index in range(item_count)
                ],
            )
        )
    structured_plan = StructuredValidationPlan(
        objective="Validate coolant flow against thermal runaway.",
        sections=plan_sections,
    )
    hypothesis = LocalHypothesis(
        statement="Coolant flow reduces thermal runaway.",
        mechanism_chain=["Coolant flow", "Thermal runaway"],
        rationale="Grounded local evidence.",
        confidence=0.75,
        validation_plan=["Measure thermal runaway under coolant flow"],
        structured_plan=structured_plan,
        evidence=[
            LocalEvidenceReference(
                document_id=paper_id,
                chunk_index=0,
                quote="Coolant flow prevents thermal runaway in cells.",
            )
        ],
    )
    pattern = DiscoveryPattern(
        pattern_id="contradiction:test",
        kind="contradiction",
        title="Conflicting coolant evidence",
        summary="Two claims conflict.",
        score=0.6,
        confidence=0.7,
        subject="coolant flow",
        object="thermal runaway",
        evidence=[
            PatternEvidence(
                document_id=paper_id,
                chunk_index=0,
                quote="Coolant flow prevents thermal runaway in cells.",
            )
        ],
    )
    path = BridgePath(
        path_hash="c" * 64,
        rank=1,
        nodes=["coolant flow", "thermal runaway"],
        labels=["Coolant Flow", "Thermal Runaway"],
        hops=1,
        score=0.8,
    )
    community = Community(
        id="C01", label="Community C01", members=["coolant flow", "thermal runaway"]
    )
    with session_scope(engine) as session:
        run = LocalRunRepository(session).create_run(
            query="How does coolant flow prevent thermal runaway?",
            domain_profile="engineering",
            document_ids=[paper_id],
        )
        run_id = run.id
        report = LocalDiscoveryReport(
            run_id=run_id,
            query=run.query,
            domain_profile="engineering",
            document_ids=[paper_id],
            generated_at=datetime.now(UTC).isoformat(),
            summary="Local discovery summary.",
            hypotheses=[hypothesis],
            communities=[community],
            bridge_paths=[path],
            patterns=[pattern],
            graph=LocalGraphSummary(
                document_count=1,
                concept_count=1,
                claim_count=1,
                graph_nodes=2,
                graph_edges=1,
                community_count=1,
            ),
        )
        LocalRunRepository(session).mark_completed(
            run_id,
            report=report.model_dump(mode="json"),
            report_json_path=str(tmp_path / "local-report.json"),
            report_markdown_path=str(tmp_path / "local-report.md"),
            warnings=["sample warning"],
        )
    return run_id


def test_paper_local_document_claim_and_local_run_tools(
    agent_context: Any, tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    ids = _seed_documents(agent_context, tmp_path)
    local_run_id = _seed_local_run(agent_context, tmp_path, ids["paper2_id"])
    runtime = agent_context.runtime
    token = agent_context.token

    page1 = runtime.invoke("search_papers", {"query": "coolant", "limit": 1}, token=token)
    assert page1.ok and page1.error is None and page1.data is not None
    assert len(page1.data["items"]) == 1
    assert page1.data["next_cursor"]
    assert page1.data["truncated"] is True
    page2 = runtime.invoke(
        "search_papers",
        {"query": "coolant", "limit": 1, "cursor": page1.data["next_cursor"]},
        token=token,
    )
    assert page2.ok and page2.error is None and page2.data is not None
    assert len(page2.data["items"]) == 1
    assert page2.data["items"][0]["id"] != page1.data["items"][0]["id"]
    bad_cursor = runtime.invoke(
        "search_papers",
        {"query": "different", "cursor": page1.data["next_cursor"]},
        token=token,
    )
    assert bad_cursor.ok is False and bad_cursor.error is not None
    assert bad_cursor.error.code == "invalid_cursor"

    paper = runtime.invoke(
        "get_paper",
        {"paper_id": ids["paper2_id"], "include_chunks": True, "max_chunks": 1},
        token=token,
    )
    assert paper.ok and paper.data is not None
    assert len(paper.data["chunks"]) == 1
    assert paper.data["truncated"] is True

    documents = runtime.invoke("list_local_documents", {"limit": 1}, token=token)
    assert documents.ok and documents.data is not None and len(documents.data["items"]) == 1
    document = runtime.invoke(
        "get_local_document",
        {"document_id": ids["paper2_id"], "max_chunks": 1, "max_text_chars": 100},
        token=token,
    )
    assert document.ok and document.data is not None
    assert len(document.data["chunks"]) == 1
    assert document.data["truncated"] is True
    assert len(document.data["claims"]) == 1

    claims = runtime.invoke("list_claims", {"query": "coolant"}, token=token)
    assert claims.ok and claims.data is not None and len(claims.data["items"]) == 1
    claim_id = claims.data["items"][0]["claim_id"]
    evidence = runtime.invoke("get_claim_evidence", {"claim_id": claim_id}, token=token)
    assert evidence.ok and evidence.data is not None
    assert evidence.data["all_verified"] is True
    assert evidence.data["evidence"][0]["quote_hash"] == "b" * 64

    run_view = runtime.invoke("get_run", {"run_id": local_run_id}, token=token)
    assert run_view.ok and run_view.data is not None
    assert run_view.data["kind"] == "local"
    assert run_view.data["pattern_count"] == 1
    assert run_view.data["hypothesis_count"] == 1
    dossier = runtime.invoke(
        "get_dossier", {"run_id": local_run_id, "max_chars": 2000}, token=token
    )
    assert dossier.ok and dossier.data is not None
    assert "Coolant flow" in dossier.data["content"]

    patterns = runtime.invoke("find_patterns", {"run_id": local_run_id}, token=token)
    assert patterns.ok and patterns.data is not None
    assert patterns.data["items"][0]["kind"] == "contradiction"
    paths = runtime.invoke("get_bridge_paths", {"run_id": local_run_id, "local": True}, token=token)
    assert paths.ok and paths.data is not None and len(paths.data["items"]) == 1
    communities = runtime.invoke("get_communities", {"run_id": local_run_id}, token=token)
    assert communities.ok and communities.data is not None
    assert communities.data["items"][0]["id"] == "C01"

    plan = runtime.invoke("get_validation_plan", {"run_id": local_run_id}, token=token)
    assert plan.ok and plan.data is not None
    assert plan.data["plan_kind"] == "structured"
    verification = runtime.invoke(
        "verify_validation_plan",
        {
            "plan": plan.data["plan"],
            "domain_profile": "engineering",
            "chain_length": 2,
            "allowed_pmids": [],
            "known_pmids": [],
        },
        token=token,
    )
    assert verification.ok and verification.data is not None
    assert verification.data["passed"] is True

    trail = runtime.invoke(
        "get_evidence_trail",
        {"run_id": local_run_id, "local": True, "max_roots": 2, "max_total_records": 20},
        token=token,
    )
    assert trail.ok, trail.error


def test_library_write_read_and_link_tools(agent_context: Any, tmp_path: Path) -> None:
    ids = _seed_documents(agent_context, tmp_path)
    runtime = agent_context.runtime
    token = agent_context.token
    with session_scope(agent_context.engine) as session:
        run = RunRepository(session).create_run("fish oil", "raynaud")
        run_id = run.id

    collection = runtime.invoke("create_collection", {"name": "Cooling"}, token=token)
    assert collection.ok and collection.data is not None
    collection_id = collection.data["id"]
    updated = runtime.invoke(
        "update_collection",
        {"collection_id": collection_id, "description": "Cooling project"},
        token=token,
    )
    assert updated.ok and updated.data["description"] == "Cooling project"
    saved = runtime.invoke("save_paper", {"paper_id": ids["paper1_id"]}, token=token)
    assert saved.ok and saved.data is not None
    saved_id = saved.data["id"]
    membership = runtime.invoke(
        "add_paper_to_collection",
        {"collection_id": collection_id, "paper_id": ids["paper1_id"]},
        token=token,
    )
    assert membership.ok and membership.data["position"] == 0
    tag = runtime.invoke("create_tag", {"name": "Thermal"}, token=token)
    assert tag.ok and tag.data["normalized_name"] == "thermal"
    assert runtime.invoke(
        "tag_saved_paper", {"saved_paper_id": saved_id, "tag_name": "Thermal"}, token=token
    ).ok
    assert runtime.invoke(
        "tag_collection", {"collection_id": collection_id, "tag_name": "Thermal"}, token=token
    ).ok
    note = runtime.invoke(
        "create_note",
        {"collection_id": collection_id, "title": "Plan", "body": "Run validation."},
        token=token,
    )
    assert note.ok and note.data is not None
    note_id = note.data["id"]
    updated_note = runtime.invoke(
        "update_note", {"note_id": note_id, "body": "Updated validation."}, token=token
    )
    assert updated_note.ok and updated_note.data["body"] == "Updated validation."
    linked = runtime.invoke(
        "link_run_to_collection",
        {"collection_id": collection_id, "run_id": run_id},
        token=token,
    )
    assert linked.ok and linked.data["run_kind"] == "pipeline"

    detail = runtime.invoke(
        "get_collection", {"collection_id": collection_id, "max_notes": 1}, token=token
    )
    assert detail.ok and detail.data is not None
    assert len(detail.data["notes"]) == 1
    assert len(detail.data["runs"]) == 1
    collections = runtime.invoke(
        "list_collections", {"include_archived": False, "limit": 10}, token=token
    )
    assert collections.ok and len(collections.data["items"]) == 1
    saved_list = runtime.invoke("list_saved_papers", {"limit": 10}, token=token)
    assert saved_list.ok and len(saved_list.data["items"]) == 1
    tags = runtime.invoke("list_tags", {"limit": 10}, token=token)
    assert tags.ok and len(tags.data["items"]) == 1
    notes = runtime.invoke("list_notes", {"collection_id": collection_id, "limit": 10}, token=token)
    assert notes.ok and len(notes.data["items"]) == 1
    unlinked = runtime.invoke(
        "unlink_run_from_collection",
        {"collection_id": collection_id, "run_id": run_id},
        token=token,
    )
    assert unlinked.ok and unlinked.data["action"] == "unlink"


def test_fake_provider_pipeline_research_loop(agent_context: Any, pipeline_fakes: Any) -> None:
    fakes = pipeline_fakes()
    runtime = AgentRuntime(
        settings=agent_context.settings,
        engine=agent_context.engine,
        clients_factory=fakes.factory,
    )
    token = agent_context.token
    try:
        launched = runtime.invoke(
            "run_pipeline",
            {
                "entity_a": "fish oil",
                "entity_c": "raynaud",
                "domain_profile": "biomedical",
                "before_year": 1986,
                "max_llm_calls": 10,
                "max_cost_usd": 1.0,
            },
            token=token,
        )
        assert launched.ok, launched.error
        assert launched.data is not None
        assert launched.data["success"] is True
        assert launched.data["status"] == "completed"
        assert launched.data["hypothesis_count"] == 1
        run_id = launched.data["run_id"]

        runs = runtime.invoke("list_runs", {"kind": "pipeline"}, token=token)
        assert runs.ok and runs.data is not None
        assert any(item["run_id"] == run_id for item in runs.data["items"])
        detail = runtime.invoke(
            "get_run",
            {"run_id": run_id, "include_dossier": True, "max_dossier_chars": 5000},
            token=token,
        )
        assert detail.ok and detail.data is not None
        assert detail.data["has_dossier"] is True
        dossier = runtime.invoke("get_dossier", {"run_id": run_id, "max_chars": 2000}, token=token)
        assert dossier.ok and dossier.data is not None
        assert "fish oil" in dossier.data["content"].lower()
        trail = runtime.invoke(
            "get_evidence_trail",
            {"run_id": run_id, "max_roots": 5, "max_total_records": 50},
            token=token,
        )
        assert trail.ok, trail.error
        plan = runtime.invoke("get_validation_plan", {"run_id": run_id}, token=token)
        assert plan.ok and plan.data is not None
        assert plan.data["plan_kind"] == "experimental_protocol"
        audit = runtime.invoke("verify_run_audit", {"run_id": run_id, "local": False}, token=token)
        assert audit.ok, audit.error
        assert audit.data["verified"] is True
        diff = runtime.invoke(
            "diff_runs", {"left_run_id": run_id, "right_run_id": run_id}, token=token
        )
        assert diff.ok, diff.error
        assert diff.data["report"]["reproducibility"]["status"] == "identical"
        # Missing required explicit budgets are rejected as strict input errors.
        no_budget = runtime.invoke(
            "run_pipeline",
            {"entity_a": "fish oil", "entity_c": "raynaud"},
            token=token,
        )
        assert no_budget.ok is False and no_budget.error is not None
        assert no_budget.error.code == "invalid_tool_input"
        assert "max_llm_calls" in json.dumps(no_budget.error.model_dump(mode="json"))
    finally:
        runtime.close()
        _ = (Settings, LocalCorpusService)
