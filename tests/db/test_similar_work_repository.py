"""Tests for persisted Similar Work candidates and embedding cache."""

from __future__ import annotations

from sqlalchemy.orm import Session

from synapse.core.similar_work import SimilarWorkCandidate
from synapse.db.models import PaperEmbedding
from synapse.db.models import SimilarWorkCandidate as SimilarWorkCandidateRow
from synapse.db.repositories import (
    PaperEmbeddingRepository,
    RunRepository,
    SimilarWorkRepository,
)


def _candidate(
    candidate_pmid: str,
    *,
    side: str = "A",
    method: str = "bibliographic_coupling",
    score: float = 0.5,
    status: str = "included",
) -> SimilarWorkCandidate:
    return SimilarWorkCandidate(
        side=side,  # type: ignore[arg-type]
        anchor_pmid="101",
        anchor_pmids=["101"],
        candidate_pmid=candidate_pmid,
        method=method,  # type: ignore[arg-type]
        score=score,
        rank=1,
        shared_neighbor_count=2,
        shared_neighbors=["201", "202"],
        component_scores={"overlap": score, "raw_shared": 2.0},
        status=status,
        details={"note": "test"},
    )


def test_similar_work_repository_replace_query_and_dedupe(
    session: Session, run_repo: RunRepository
) -> None:
    run = run_repo.create_run("fish oil", "raynaud")
    repo = SimilarWorkRepository(session)
    candidates = [
        _candidate("103", score=0.9),
        _candidate("103", score=0.4),
        _candidate("104", method="co_citation", score=0.7, status="excluded_date"),
        _candidate("201", side="C", score=0.8),
    ]

    repo.replace_run_candidates(run.id, candidates)
    session.flush()

    stored = repo.get_candidates(run.id)
    assert len(stored) == 3
    assert stored[0].candidate_pmid == "103"
    assert stored[0].score == 0.9
    assert stored[0].anchor_pmids == ["101"]
    assert stored[0].component_scores == {"overlap": 0.9, "raw_shared": 2.0}
    assert stored[0].details == {"note": "test"}

    assert [row.candidate_pmid for row in repo.get_candidates(run.id, side="A")] == [
        "103",
        "104",
    ]
    assert [row.candidate_pmid for row in repo.get_candidates(run.id, method="co_citation")] == [
        "104"
    ]
    assert [row.candidate_pmid for row in repo.get_candidates(run.id, status="excluded_date")] == [
        "104"
    ]
    assert [row.candidate_pmid for row in repo.get_candidates(run.id, candidate_pmid="201")] == [
        "201"
    ]
    assert len(repo.get_candidates(run.id, limit=1)) == 1
    assert repo.count_candidates(run.id) == 3
    assert repo.count_candidates(run.id, side="C") == 1
    assert repo.count_candidates(run.id, status="included") == 2
    assert repo.count_candidates(run.id, status="included", side="A") == 1

    repo.replace_run_candidates(run.id, [_candidate("105")])
    session.flush()
    assert session.query(SimilarWorkCandidateRow).filter_by(run_id=run.id).count() == 1
    assert repo.get_candidates(run.id)[0].candidate_pmid == "105"

    repo.replace_run_candidates(run.id, [])
    session.flush()
    assert repo.get_candidates(run.id) == []


def test_paper_embedding_repository_upserts_by_paper_and_model(
    session: Session, make_paper: object
) -> None:
    paper = make_paper("101")  # type: ignore[operator]
    paper2 = make_paper("102")  # type: ignore[operator]
    repo = PaperEmbeddingRepository(session)

    created = repo.upsert(
        paper_id=paper.id,
        model="embed-v1",
        vector=[1.0, 0.0],
        content_hash="hash-1",
    )
    session.flush()
    assert created.dimensions == 2
    assert created.vector == [1.0, 0.0]

    updated = repo.upsert(
        paper_id=paper.id,
        model="embed-v1",
        vector=[0.5, 0.5, 0.5],
        content_hash="hash-2",
    )
    session.flush()
    assert updated.id == created.id
    assert updated.dimensions == 3
    assert updated.vector == [0.5, 0.5, 0.5]
    assert updated.content_hash == "hash-2"

    repo.upsert(
        paper_id=paper.id,
        model="embed-v2",
        vector=[0.1, 0.2],
        content_hash="hash-2",
    )
    repo.upsert(
        paper_id=paper2.id,
        model="embed-v1",
        vector=[0.9, 0.1],
        content_hash="hash-3",
    )
    session.flush()

    assert repo.get(paper.id, "embed-v1") is not None
    assert repo.get(paper.id, "missing") is None
    many = repo.get_many([paper.id, paper2.id], "embed-v1")
    assert set(many) == {paper.id, paper2.id}
    assert repo.get_many([], "embed-v1") == {}
    assert session.query(PaperEmbedding).count() == 3
    assert repo.delete(paper.id, "embed-v2") is True
    assert repo.delete(paper.id, "embed-v2") is False
