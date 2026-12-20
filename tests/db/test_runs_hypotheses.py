"""Tests for run, bridge, and hypothesis persistence."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from synapse.db.base import NoveltyStatus, RunPaperSide, RunStatus
from synapse.db.models import Entity, Hypothesis, Paper, RunBridge, RunPaper
from synapse.db.repositories import (
    BridgeRecord,
    BridgeRepository,
    HypothesisRepository,
    RunRepository,
)


def test_create_run_defaults(run_repo: RunRepository) -> None:
    run = run_repo.create_run(
        "fish oil",
        "Raynaud's syndrome",
        constraints={"before_year": 1986},
        config_snapshot={"model": "gpt-4o-mini", "prompt_version": "v1"},
    )

    UUID(run.id)
    assert run.status is RunStatus.PENDING
    assert run.constraints == {"before_year": 1986}
    assert run.config_snapshot == {"model": "gpt-4o-mini", "prompt_version": "v1"}
    assert run.manifest == {}
    assert run.created_at.tzinfo is not None
    assert run.created_at.utcoffset() == timedelta(0)
    assert run.started_at is None
    assert run.finished_at is None
    assert run_repo.get(run.id) is run


def test_set_manifest_roundtrip(session: Session, run_repo: RunRepository) -> None:
    run = run_repo.create_run("fish oil", "Raynaud's syndrome")
    manifest = {
        "stage": "retrieval",
        "disjointness": {"status": "disjoint", "direct_cooccurrence_count": 0},
    }

    updated = run_repo.set_manifest(run.id, manifest)
    assert updated is run
    session.expire_all()

    loaded = run_repo.get(run.id)
    assert loaded is not None
    assert loaded.manifest == manifest

    with pytest.raises(LookupError):
        run_repo.set_manifest("missing", {})


def test_list_runs_orders_newest_first(session: Session, run_repo: RunRepository) -> None:
    older = run_repo.create_run("a", "c")
    newer = run_repo.create_run("b", "d")
    older.created_at = datetime(2020, 1, 1, tzinfo=UTC)
    newer.created_at = datetime(2021, 1, 1, tzinfo=UTC)
    session.flush()

    assert [run.id for run in run_repo.list_runs()] == [newer.id, older.id]
    assert [run.id for run in run_repo.list_runs(limit=1)] == [newer.id]


def test_run_status_transitions(run_repo: RunRepository) -> None:
    run = run_repo.create_run("fish oil", "Raynaud's syndrome")

    with pytest.raises(ValueError):
        run_repo.update_status(run.id, RunStatus.COMPLETED)
    with pytest.raises(LookupError):
        run_repo.update_status("missing", RunStatus.RUNNING)

    run_repo.update_status(run.id, RunStatus.RUNNING)
    assert run.status is RunStatus.RUNNING
    assert run.started_at is not None
    assert run.finished_at is None

    run_repo.update_status(run.id, RunStatus.COMPLETED)
    assert run.status is RunStatus.COMPLETED
    assert run.finished_at is not None
    assert run.error is None

    with pytest.raises(ValueError):
        run_repo.update_status(run.id, RunStatus.RUNNING)


def test_failed_run_records_error(run_repo: RunRepository) -> None:
    run = run_repo.create_run("fish oil", "Raynaud's syndrome")

    run_repo.update_status(run.id, RunStatus.FAILED, error="API unavailable")

    assert run.status is RunStatus.FAILED
    assert run.error == "API unavailable"
    assert run.finished_at is not None


def test_cancelled_run_records_error_and_is_terminal(run_repo: RunRepository) -> None:
    run = run_repo.create_run("fish oil", "Raynaud's syndrome")
    run_repo.update_status(run.id, RunStatus.RUNNING)

    run_repo.update_status(run.id, RunStatus.CANCELLED, error="Cancelled by user")

    assert run.status is RunStatus.CANCELLED
    assert run.error == "Cancelled by user"
    assert run.finished_at is not None
    with pytest.raises(ValueError):
        run_repo.update_status(run.id, RunStatus.RUNNING)


def test_add_run_papers_updates_sides(
    run_repo: RunRepository, make_paper: Callable[..., Paper]
) -> None:
    run = run_repo.create_run("fish oil", "Raynaud's syndrome")
    first = make_paper("1")
    second = make_paper("2")
    third = make_paper("3")

    assert run_repo.add_papers(run.id, [first.id, second.id], RunPaperSide.A) == 2
    assert run_repo.add_papers(run.id, [third.id], RunPaperSide.C) == 1
    assert run_repo.add_papers(run.id, [first.id], RunPaperSide.C) == 1
    assert run_repo.add_papers(run.id, [second.id, second.id], RunPaperSide.A) == 1

    assert run_repo.get_paper_ids(run.id, RunPaperSide.A) == [second.id]
    assert run_repo.get_paper_ids(run.id, RunPaperSide.C) == [first.id, third.id]
    assert run_repo.get_paper_ids(run.id) == [first.id, second.id, third.id]

    with pytest.raises(LookupError):
        run_repo.add_papers("missing", [first.id], RunPaperSide.A)


def test_replace_bridges(
    bridge_repo: BridgeRepository,
    run_repo: RunRepository,
    make_entity: Callable[..., Entity],
) -> None:
    run = run_repo.create_run("fish oil", "Raynaud's syndrome")
    for index in range(1, 4):
        make_entity(f"MESH:D{index}")

    stored = bridge_repo.replace_bridges(
        run.id,
        [
            BridgeRecord(
                entity_id="MESH:D2",
                rank=2,
                score=0.4,
                paper_count_a=1,
                paper_count_c=2,
                novelty_flag=True,
                details={"pmids": ["1", "2"]},
            ),
            BridgeRecord(
                entity_id="MESH:D1",
                rank=1,
                score=0.9,
                paper_count_a=3,
                paper_count_c=4,
                novelty_flag=False,
            ),
        ],
    )

    assert [(row.rank, row.entity_id) for row in stored] == [
        (1, "MESH:D1"),
        (2, "MESH:D2"),
    ]
    assert stored[0].details is None
    assert stored[1].details == {"pmids": ["1", "2"]}
    assert stored[1].novelty_flag is True

    replaced = bridge_repo.replace_bridges(
        run.id,
        [
            BridgeRecord(
                entity_id="MESH:D3",
                rank=1,
                score=0.8,
                paper_count_a=2,
                paper_count_c=2,
                novelty_flag=True,
            )
        ],
    )
    assert [row.entity_id for row in replaced] == ["MESH:D3"]

    with pytest.raises(LookupError):
        bridge_repo.replace_bridges("missing", [])


def test_bridge_rank_must_be_unique(
    session: Session,
    bridge_repo: BridgeRepository,
    run_repo: RunRepository,
    make_entity: Callable[..., Entity],
) -> None:
    run = run_repo.create_run("fish oil", "Raynaud's syndrome")
    make_entity("MESH:D1")
    make_entity("MESH:D2")
    duplicate = BridgeRecord(
        entity_id="MESH:D2",
        rank=1,
        score=0.1,
        paper_count_a=1,
        paper_count_c=1,
        novelty_flag=True,
    )
    first = BridgeRecord(
        entity_id="MESH:D1",
        rank=1,
        score=0.2,
        paper_count_a=1,
        paper_count_c=1,
        novelty_flag=True,
    )

    with pytest.raises(IntegrityError):
        bridge_repo.replace_bridges(run.id, [first, duplicate])
    session.rollback()


def test_save_and_list_hypotheses(
    hypothesis_repo: HypothesisRepository, run_repo: RunRepository
) -> None:
    run = run_repo.create_run("fish oil", "Raynaud's syndrome")
    chain = [
        {
            "step": 1,
            "from": "fish oil",
            "to": "blood viscosity",
            "effect": "decreases",
            "pmids": ["123", "456"],
            "meta": {"direction": "down", "label": "viscosité"},
        }
    ]

    hypothesis = hypothesis_repo.save(
        run_id=run.id,
        hypothesis_text="Fish oil may improve Raynaud's syndrome by reducing blood viscosity.",
        causal_chain=chain,
        experimental_protocol={"model": "murine", "readout": "laser Doppler"},
        confidence_score=0.72,
        novelty_score=0.88,
        novelty_status=NoveltyStatus.NOVEL,
        model="gpt-4o-mini",
        prompt_template_version="synth-v1",
        pipeline_version="0.1.0",
        dossier={"title": "Fish oil to Raynaud's"},
    )

    UUID(hypothesis.id)
    loaded = hypothesis_repo.get(hypothesis.id)
    assert loaded is hypothesis
    assert loaded.causal_chain == chain
    assert loaded.experimental_protocol == {"model": "murine", "readout": "laser Doppler"}
    assert loaded.novelty_status is NoveltyStatus.NOVEL
    assert loaded.confidence_score == pytest.approx(0.72)
    assert loaded.dossier == {"title": "Fish oil to Raynaud's"}
    assert hypothesis_repo.list_for_run(run.id) == [hypothesis]
    assert hypothesis_repo.list_for_run("missing") == []

    with pytest.raises(LookupError):
        hypothesis_repo.save(
            run_id="missing",
            hypothesis_text="x",
            causal_chain=[],
            model="gpt-4o-mini",
            prompt_template_version="v1",
            pipeline_version="0.1.0",
        )


def test_deleting_run_cascades_children(
    session: Session,
    run_repo: RunRepository,
    bridge_repo: BridgeRepository,
    hypothesis_repo: HypothesisRepository,
    make_paper: Callable[..., Paper],
    make_entity: Callable[..., Entity],
) -> None:
    run = run_repo.create_run("fish oil", "Raynaud's syndrome")
    paper = make_paper("1")
    make_entity("MESH:D1")
    run_repo.add_papers(run.id, [paper.id], RunPaperSide.A)
    bridge_repo.replace_bridges(
        run.id,
        [
            BridgeRecord(
                entity_id="MESH:D1",
                rank=1,
                score=1.0,
                paper_count_a=1,
                paper_count_c=1,
                novelty_flag=True,
            )
        ],
    )
    hypothesis_repo.save(
        run_id=run.id,
        hypothesis_text="x",
        causal_chain=[],
        model="gpt-4o-mini",
        prompt_template_version="v1",
        pipeline_version="0.1.0",
    )

    session.delete(run)
    session.flush()

    for model in (RunPaper, RunBridge, Hypothesis):
        count = session.scalar(
            select(func.count()).select_from(model).where(model.run_id == run.id)
        )
        assert count == 0


def test_save_for_run_replaces_existing_hypotheses(
    hypothesis_repo: HypothesisRepository, run_repo: RunRepository
) -> None:
    run = run_repo.create_run("fish oil", "Raynaud's syndrome")
    first = hypothesis_repo.save(
        run_id=run.id,
        hypothesis_text="Old draft",
        causal_chain=[],
        model="gpt-4o-mini",
        prompt_template_version="v1",
        pipeline_version="0.1.0",
    )

    second = hypothesis_repo.save_for_run(
        run_id=run.id,
        hypothesis_text="New verified draft",
        causal_chain=[{"step": 1, "pmids": ["101"]}],
        model="gpt-4o-mini",
        prompt_template_version="v2",
        pipeline_version="0.1.0",
        dossier={"verification": {"passed": True}},
    )

    assert hypothesis_repo.get(first.id) is None
    rows = hypothesis_repo.list_for_run(run.id)
    assert rows == [second]
    assert second.hypothesis_text == "New verified draft"
    assert second.causal_chain == [{"step": 1, "pmids": ["101"]}]
    assert second.dossier == {"verification": {"passed": True}}

    with pytest.raises(LookupError):
        hypothesis_repo.save_for_run(
            run_id="missing",
            hypothesis_text="x",
            causal_chain=[],
            model="gpt-4o-mini",
            prompt_template_version="v1",
            pipeline_version="0.1.0",
        )


def test_update_final_output_updates_row_in_place(
    hypothesis_repo: HypothesisRepository, run_repo: RunRepository
) -> None:
    run = run_repo.create_run("fish oil", "Raynaud's syndrome")
    hypothesis = hypothesis_repo.save_for_run(
        run_id=run.id,
        hypothesis_text="Fish oil may improve Raynaud's syndrome.",
        causal_chain=[{"step": 1, "pmids": ["101"]}],
        model="gpt-4o-mini",
        prompt_template_version="synthesis-v1",
        pipeline_version="0.1.0",
        dossier={"synthesis": {"hypothesis": "x"}},
    )

    updated = hypothesis_repo.update_final_output(
        hypothesis.id,
        confidence_score=72.5,
        novelty_score=88.0,
        novelty_status=NoveltyStatus.NOVEL,
        experimental_protocol={"models": [{"name": "mouse"}]},
        dossier={"schema_version": "dossier-v1"},
    )

    assert updated.id == hypothesis.id
    loaded = hypothesis_repo.get(hypothesis.id)
    assert loaded is updated
    assert loaded.confidence_score == pytest.approx(72.5)
    assert loaded.novelty_score == pytest.approx(88.0)
    assert loaded.novelty_status is NoveltyStatus.NOVEL
    assert loaded.experimental_protocol == {"models": [{"name": "mouse"}]}
    assert loaded.dossier == {"schema_version": "dossier-v1"}
    assert loaded.hypothesis_text == "Fish oil may improve Raynaud's syndrome."
    assert loaded.model == "gpt-4o-mini"
    assert loaded.prompt_template_version == "synthesis-v1"

    with pytest.raises(LookupError):
        hypothesis_repo.update_final_output(
            "missing",
            confidence_score=1.0,
            novelty_score=1.0,
            novelty_status=NoveltyStatus.KNOWN,
            experimental_protocol={},
            dossier={},
        )


def test_config_hash_lookup_orders_newest_first(session: Session, run_repo: RunRepository) -> None:
    older = run_repo.create_run("fish oil", "raynaud", config_hash="abc")
    newer = run_repo.create_run("fish oil", "raynaud", config_hash="abc")
    other = run_repo.create_run("curcumin", "migraine", config_hash="xyz")
    older.created_at = datetime(2020, 1, 1, tzinfo=UTC)
    newer.created_at = datetime(2021, 1, 1, tzinfo=UTC)
    session.flush()

    found = run_repo.find_by_config_hash("abc")
    assert [run.id for run in found] == [newer.id, older.id]
    assert older.config_hash == "abc"
    assert other.config_hash == "xyz"
    assert run_repo.find_by_config_hash("missing") == []


def test_reopen_run_allows_resume(run_repo: RunRepository) -> None:
    run = run_repo.create_run("fish oil", "raynaud")
    run_repo.update_status(run.id, RunStatus.FAILED, error="provider down")
    assert run.status is RunStatus.FAILED
    assert run.finished_at is not None

    reopened = run_repo.reopen_run(run.id)

    assert reopened is run
    assert run.status is RunStatus.RUNNING
    assert run.error is None
    assert run.finished_at is None
    assert run.started_at is not None

    run_repo.update_status(run.id, RunStatus.COMPLETED)
    with pytest.raises(ValueError):
        run_repo.reopen_run(run.id)
    with pytest.raises(LookupError):
        run_repo.reopen_run("missing")
