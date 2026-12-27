"""Tests for read-only pipeline and local evidence trail views."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.engine import Engine

from synapse.config import Settings
from synapse.core.bridge_paths import (
    BridgePath,
    BridgePathStep,
    compute_bridge_path_hash,
)
from synapse.core.evidence import quote_hash
from synapse.db.base import RunPaperSide
from synapse.db.engine import session_scope
from synapse.db.repositories import (
    BridgePathRepository,
    LocalKnowledgeRepository,
    PaperRepository,
    RunRepository,
)
from synapse.domains.base import EvidenceSpan, StoredClaim
from synapse.services import (
    EVIDENCE_TRAIL_SCHEMA_VERSION,
    DashboardService,
    EvidenceTrailError,
    EvidenceTrailQuery,
    RunRequest,
)


def _settings(tmp_path: Path, engine: Engine) -> Settings:
    return Settings(
        _env_file=None,
        db={"url": str(engine.url)},  # type: ignore[arg-type]
        report_dir=tmp_path / "reports",
    )


def _seed_pipeline(
    tmp_path: Path,
    engine: Engine,
    pipeline_fakes: Any,
) -> tuple[DashboardService, str]:
    settings = _settings(tmp_path, engine)
    fakes = pipeline_fakes()
    service = DashboardService(
        engine=engine,
        settings=settings,
        clients_factory=fakes.factory,
    )
    outcome = service.run_pipeline(
        RunRequest(entity_a="fish oil", entity_c="raynaud", before_year=1986)
    )
    assert outcome.success is True
    assert outcome.run_id is not None
    return service, outcome.run_id


def _read_only_service(tmp_path: Path, engine: Engine) -> DashboardService:
    def fail_factory(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("evidence trail read path must not build pipeline clients")

    return DashboardService(
        engine=engine,
        settings=_settings(tmp_path, engine),
        clients_factory=fail_factory,
    )


def _seed_claim_and_path(engine: Engine, run_id: str) -> tuple[str, str]:
    quote = "This study measured the bridge."
    with session_scope(engine) as session:
        run_repo = RunRepository(session)
        paper_rows = run_repo.get_papers(run_id)
        paper_row = next(row for row in paper_rows if row.side is RunPaperSide.A)
        paper = PaperRepository(session).get(paper_row.paper_id)
        assert paper is not None
        claim_key = "claim-test-bridge"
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
            score_components={"edge_support": 0.9, "evidence_coverage": 0.5},
            source_anchors=["MESH:A0"],
            target_anchors=["MESH:C0"],
            steps=[
                BridgePathStep(
                    source="MESH:A0",
                    target="MESH:D013931",
                    kind="claim",
                    weight=1.5,
                    evidence=[quote],
                ),
                BridgePathStep(
                    source="MESH:D013931",
                    target="MESH:C0",
                    kind="co_mention",
                    weight=1.0,
                ),
            ],
            supporting_pmids=["101", "201"],
            supporting_documents=[str(paper.id)],
            supporting_claims=[claim_key],
            supporting_evidence=[quote],
        )
        BridgePathRepository(session).replace_paths(run_id, [path])
        return claim_key, path.path_hash


def test_pipeline_evidence_trail_resolves_claims_quotes_documents_and_graph(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    _, run_id = _seed_pipeline(tmp_path, engine, pipeline_fakes)
    claim_key, path_hash = _seed_claim_and_path(engine, run_id)
    service = _read_only_service(tmp_path, engine)

    view = service.get_evidence_trail(run_id)

    assert view.schema_version == EVIDENCE_TRAIL_SCHEMA_VERSION
    assert view.subject_kind == "pipeline_run"
    assert view.subject_id == run_id
    assert view.integrity_ok is True
    assert view.counts.dangling == 0
    assert view.counts.verified > 0
    assert view.counts.documents >= 2
    roots = {root.root_id: root for root in view.roots}

    step_root = roots["chain_step:1"]
    assert step_root.status == "verified"
    step_record = step_root.records[0]
    assert step_record.status == "verified"
    assert step_record.quote is not None
    assert step_record.quote.text == "This study measured the bridge."
    assert step_record.quote.verified is True
    assert step_record.quote.grounding_status in {"verified_exact", "verified_normalized"}
    assert step_record.quote.chunk_index == 0
    assert step_record.document is not None
    assert step_record.document.id == "pmid:101"
    assert step_record.document.title == "Paper 101"
    assert step_record.document.side == "A"
    assert step_record.graph is not None
    assert step_record.graph.bridge_entity_id == "MESH:D013931"
    assert "C02" in step_record.graph.community_ids

    protocol_roots = [root for root in view.roots if root.root_kind == "protocol_item"]
    assert protocol_roots
    protocol_record = next(
        record
        for root in protocol_roots
        for record in root.records
        if record.status == "missing_quote"
    )
    assert protocol_record.quote is None
    assert protocol_record.document is not None
    assert protocol_record.document.title in {"Paper 101", "Paper 201"}
    assert any(issue.code == "missing_quote" for issue in protocol_record.issues)

    claim_root = roots[f"claim:{claim_key}"]
    assert claim_root.status == "verified"
    claim_record = claim_root.records[0]
    assert claim_record.status == "verified"
    assert claim_record.claim is not None
    assert claim_record.claim.claim_key == claim_key
    assert claim_record.quote is not None and claim_record.quote.verified
    assert claim_record.document is not None and claim_record.document.pmid == "101"
    assert claim_record.graph is not None and claim_record.graph.edge is not None
    assert claim_record.graph.edge.kind == "claim"
    assert claim_record.graph.edge.predicate == "associated_with"

    bridge_root = roots["bridge:MESH:D013931"]
    assert bridge_root.title == "Bridge Thromboxane (MESH:D013931)"
    assert bridge_root.graph is not None
    assert bridge_root.graph.node_ids == ["MESH:D013931"]
    assert any(
        record.relation == "bridge_claim" and record.status == "verified"
        for record in bridge_root.records
    )
    assert any(
        record.relation == "bridge_pmid" and record.status == "missing_quote"
        for record in bridge_root.records
    )

    path_root = roots[f"bridge_path:{path_hash}"]
    assert path_root.status == "verified"
    assert path_root.graph is not None
    assert path_root.graph.path_hash == path_hash
    assert path_root.graph.community_ids == ["C01", "C02"]
    path_claim_record = next(
        record
        for record in path_root.records
        if record.relation == "path_claim" and record.status == "verified"
    )
    assert path_claim_record.quote is not None
    assert path_claim_record.document is not None
    assert path_claim_record.document.pmid == "101"
    assert any(
        record.relation == "path_pmid"
        and record.status == "missing_quote"
        and record.document is not None
        and record.document.pmid == "201"
        for record in path_root.records
    )
    step_evidence = next(
        record for record in path_root.records if record.relation == "path_step_evidence"
    )
    assert step_evidence.status == "verified"
    assert step_evidence.graph is not None
    assert step_evidence.graph.step_index == 0

    focused = service.get_evidence_trail(
        run_id,
        query=EvidenceTrailQuery(focus="bridge_path", focus_id=path_root.root_id),
    )
    assert [root.root_id for root in focused.roots] == [path_root.root_id]
    missing_focus = service.get_evidence_trail(
        run_id,
        query=EvidenceTrailQuery(focus="bridge_path", focus_id="missing-root"),
    )
    assert missing_focus.roots == []
    assert any(issue.code == "focus_not_found" for issue in missing_focus.issues)


def test_pipeline_evidence_trail_contract_determinism_and_query_validation(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    _, run_id = _seed_pipeline(tmp_path, engine, pipeline_fakes)
    service = _read_only_service(tmp_path, engine)

    first = service.get_evidence_trail(run_id)
    second = service.get_evidence_trail(run_id)
    assert first.model_dump(mode="json") == second.model_dump(mode="json")
    payload = json.dumps(first.model_dump(mode="json"))
    assert str(tmp_path) not in payload
    assert "generated_at" not in payload
    assert first.schema_version == EVIDENCE_TRAIL_SCHEMA_VERSION

    with pytest.raises(ValidationError):
        EvidenceTrailQuery(focus="not-a-focus")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        EvidenceTrailQuery(max_roots=0)
    with pytest.raises(ValidationError):
        EvidenceTrailQuery(max_quote_chars=5)
    with pytest.raises(ValidationError):
        EvidenceTrailQuery(unknown_field=True)  # type: ignore[call-arg]

    root_capped = service.get_evidence_trail(
        run_id,
        query=EvidenceTrailQuery(max_roots=1),
    )
    assert len(root_capped.roots) == 1
    assert root_capped.truncated is True
    assert "max_roots" in root_capped.truncation_reasons
    assert root_capped.counts.roots_available > 1

    evidence_capped = service.get_evidence_trail(
        run_id,
        query=EvidenceTrailQuery(
            max_roots=100,
            max_evidence_per_root=1,
            max_total_records=1000,
        ),
    )
    assert all(len(root.records) <= 1 for root in evidence_capped.roots)
    assert "max_evidence_per_root" in evidence_capped.truncation_reasons

    record_capped = service.get_evidence_trail(
        run_id,
        query=EvidenceTrailQuery(
            max_roots=100,
            max_evidence_per_root=100,
            max_total_records=1,
        ),
    )
    assert record_capped.counts.records == 1
    assert "max_total_records" in record_capped.truncation_reasons


def test_pipeline_evidence_trail_surfaces_dangling_references_and_strict_mode(
    tmp_path: Path, engine: Engine, pipeline_fakes: Any
) -> None:
    service, run_id = _seed_pipeline(tmp_path, engine, pipeline_fakes)
    nodes = ["MESH:A0", "MESH:B1", "MESH:C0"]
    path = BridgePath(
        path_hash=compute_bridge_path_hash(nodes),
        path_kind="multi_hop",
        rank=1,
        nodes=nodes,
        labels=["A", "Bridge", "C"],
        hops=2,
        score=0.4,
        steps=[
            BridgePathStep(
                source="MESH:A0",
                target="MESH:B1",
                kind="claim",
                weight=1.0,
                evidence=["quote not present anywhere"],
            )
        ],
        supporting_pmids=["999"],
        supporting_documents=["9999"],
        supporting_claims=["missing-claim"],
        supporting_evidence=["quote not present anywhere"],
    )
    with session_scope(engine) as session:
        BridgePathRepository(session).replace_paths(run_id, [path])

    view = service.get_evidence_trail(
        run_id,
        query=EvidenceTrailQuery(focus="bridge_path"),
    )
    assert len(view.roots) == 1
    root = view.roots[0]
    assert root.status == "dangling_reference"
    assert view.integrity_ok is False
    assert view.counts.dangling >= 2
    statuses = {record.status for record in root.records}
    assert "dangling_reference" in statuses
    assert "missing_document" in statuses
    assert "unverified" in statuses
    issue_codes = {issue.code for issue in view.issues}
    assert {"dangling_claim", "dangling_document"} <= issue_codes
    assert "quote_not_found" in issue_codes

    with pytest.raises(EvidenceTrailError) as exc_info:
        service.get_evidence_trail(
            run_id,
            query=EvidenceTrailQuery(focus="bridge_path", strict_dangling=True),
        )
    assert any(issue.code == "dangling_claim" for issue in exc_info.value.issues)
