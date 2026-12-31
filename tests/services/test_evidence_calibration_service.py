"""Service tests for evidence calibration persistence, conflicts, falsification, and export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from synapse.db.base import PaperSource
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import (
    ConflictSeverityAssessment,
    EvidenceQualityAssessment,
    FalsificationSummary,
)
from synapse.db.repositories import (
    IngestionRepository,
    LocalRunRepository,
    PaperRepository,
)
from synapse.services import (
    CalibrationError,
    CalibrationService,
    LibraryService,
    StudyMetadataService,
    export_library,
    import_export,
)


def _seed_paper(
    engine: Engine,
    *,
    source_id: str,
    title: str,
    abstract: str,
    pub_year: int = 2024,
    doi: str | None = None,
    retracted: bool = False,
) -> int:
    with session_scope(engine) as session:
        paper = PaperRepository(session).upsert(
            source=PaperSource.PUBMED,
            source_id=source_id,
            pmid=source_id,
            title=title,
            abstract=abstract,
            pub_year=pub_year,
            doi=doi,
        )
        job_repo = IngestionRepository(session)
        job = job_repo.create_job(
            filename=f"{source_id}.txt",
            media_type="text",
            content_sha256=(source_id * 64)[:64],
            byte_size=len(abstract),
            file_path=f"/tmp/{source_id}.txt",
        )
        job_repo.mark_completed(
            job.id,
            document_id=paper.id,
            parsed_metadata={
                "title": title,
                "format": "text",
                "retracted": retracted,
                "retraction_reason": "Publisher notice" if retracted else None,
            },
            warnings=[],
            pages_processed=1,
            total_pages=1,
            ocr_used=False,
        )
        return int(paper.id)


def _count(engine: Engine, model: Any) -> int:
    with session_scope(engine) as session:
        return int(session.scalar(select(func.count()).select_from(model)) or 0)


def test_quality_assessment_persists_caches_and_penalizes_retraction(engine: Engine) -> None:
    raw_id = _seed_paper(
        engine,
        source_id="101",
        title="Fish Oil RCT",
        abstract=(
            "We conducted a randomized controlled trial with n = 24 participants. "
            "Primary endpoints were pain score."
        ),
        doi="10.1000/quality.1",
    )
    retracted_id = _seed_paper(
        engine,
        source_id="102",
        title="Retracted Study",
        abstract="A cohort study with n = 24 participants.",
        pub_year=2010,
        retracted=True,
    )
    study_service = StudyMetadataService(engine=engine)
    study_service.extract_paper_metadata(raw_id, domain_profile="biomedical")
    study_service.extract_paper_metadata(retracted_id, domain_profile="biomedical")

    service = CalibrationService(engine=engine)
    quality = service.assess_paper_quality(raw_id, domain_profile="biomedical")
    assert quality.paper_id == raw_id
    assert quality.profile_name == "biomedical"
    assert quality.score > 0.0
    assert quality.reliability_level in {"high", "moderate", "low", "unknown"}
    assert [component.name for component in quality.components] == [
        "study_metadata",
        "source_type",
        "recency",
        "retraction_status",
        "citation_context",
    ]
    assert quality.inputs["retraction_status"] == "none"
    assert "citation_context" in quality.missing_inputs
    assert quality.score == pytest.approx(
        sum(component.contribution for component in quality.components), abs=0.2
    )
    assert _count(engine, EvidenceQualityAssessment) == 1
    repeated = service.assess_paper_quality(raw_id, domain_profile="biomedical")
    assert repeated.inputs_hash == quality.inputs_hash
    assert _count(engine, EvidenceQualityAssessment) == 1
    assert service.get_paper_quality(raw_id).score == quality.score

    retracted = service.assess_paper_quality(retracted_id, domain_profile="biomedical")
    assert retracted.inputs["retraction_status"] == "retracted"
    assert retracted.score < quality.score
    retraction_component = next(
        component for component in retracted.components if component.name == "retraction_status"
    )
    assert retraction_component.value == pytest.approx(0.15)

    with pytest.raises(CalibrationError) as missing:
        service.get_paper_quality(9999)
    assert missing.value.code == "paper_not_found"


def test_local_run_conflicts_falsification_persistence_and_archive(
    engine: Engine, tmp_path: Path
) -> None:
    paper1 = _seed_paper(
        engine,
        source_id="201",
        title="Positive Cooling Study",
        abstract="A randomized controlled trial with n = 40 participants.",
    )
    paper2 = _seed_paper(
        engine,
        source_id="202",
        title="Negative Cooling Study",
        abstract="A case report with n = 2 participants.",
        pub_year=2005,
    )
    with session_scope(engine) as session:
        local_run = LocalRunRepository(session).create_run(
            query="Does coolant prevent runaway?",
            domain_profile="biomedical",
            document_ids=[paper1, paper2],
        )
        run_id = local_run.id
        local_run.status = "completed"
        local_run.report = {
            "query": "Does coolant prevent runaway?",
            "hypotheses": [
                {
                    "statement": "Coolant flow prevents thermal runaway.",
                    "validation_plan": ["A failing bench test would refute the mechanism."],
                }
            ],
            "patterns": [
                {
                    "pattern_id": "contradiction:fixture",
                    "kind": "contradiction",
                    "subject": "Coolant Flow",
                    "object": "Thermal Runaway",
                    "evidence": [
                        {
                            "document_id": paper1,
                            "chunk_index": 0,
                            "quote": "Coolant flow prevents thermal runaway.",
                            "role": "positive",
                            "effective_polarity": "positive",
                            "claim_key": "claim-pos",
                        },
                        {
                            "document_id": paper2,
                            "chunk_index": 0,
                            "quote": "Coolant flow did not prevent thermal runaway.",
                            "role": "negative",
                            "effective_polarity": "negative",
                            "claim_key": "claim-neg",
                        },
                    ],
                }
            ],
        }
    study_service = StudyMetadataService(engine=engine)
    study_service.extract_paper_metadata(paper1, domain_profile="biomedical")
    study_service.extract_paper_metadata(paper2, domain_profile="biomedical")

    service = CalibrationService(engine=engine)
    conflicts = service.assess_conflicts(run_id, local=True, domain_profile="biomedical")
    assert len(conflicts) == 1
    conflict = conflicts[0]
    assert conflict.target_kind == "pattern"
    assert conflict.target_id == "contradiction:fixture"
    assert conflict.subject_key == "Coolant Flow|Thermal Runaway"
    assert conflict.support_score > conflict.oppose_score
    assert conflict.severity in {"none", "low", "moderate", "high", "critical"}
    assert conflict.disagreement_summary["supporting_count"] == 1
    assert conflict.disagreement_summary["opposing_count"] == 1
    assert conflict.disagreement_summary["strongest_supporting"]["reference"]["paper_id"] == paper1
    assert conflict.disagreement_summary["strongest_opposing"]["reference"]["paper_id"] == paper2
    assert _count(engine, ConflictSeverityAssessment) == 1
    repeated = service.assess_conflicts(run_id, local=True, domain_profile="biomedical")
    assert repeated[0].inputs_hash == conflict.inputs_hash
    assert _count(engine, ConflictSeverityAssessment) == 1

    falsification = service.falsification_for_run(run_id, local=True, domain_profile="biomedical")
    assert falsification.subject_kind == "hypothesis"
    assert falsification.subject_id == run_id
    assert falsification.scope_key == f"local_run:{run_id}"
    assert falsification.signals
    assert any(
        signal.code == "additional_high_quality_opposing_evidence"
        or signal.code == "resolve_high_severity_conflict"
        for signal in falsification.signals
    )
    assert any(
        signal.code == "validation_falsification_criterion" for signal in falsification.signals
    )
    service.falsification_for_run(run_id, local=True, domain_profile="biomedical")
    assert _count(engine, FalsificationSummary) == 1

    paper_falsification = service.falsification_for_paper(paper1, domain_profile="biomedical")
    assert paper_falsification.subject_kind == "paper"
    assert paper_falsification.conclusion == "Positive Cooling Study"
    assert (
        any(signal.code == "confidence_drop_threshold" for signal in paper_falsification.signals)
        is False
    )
    assert any(
        signal.code == "resolve_missing_quality_inputs" for signal in paper_falsification.signals
    )

    library = LibraryService(engine=engine)
    library.save_paper(paper1)
    library.save_paper(paper2)
    archive = tmp_path / "calibration-library.zip"
    exported = export_library(engine, archive)
    assert exported.manifest.counts["evidence_quality_assessments"] == 2
    assert exported.manifest.counts["conflict_severity_assessments"] == 1
    assert exported.manifest.counts["falsification_summaries"] == 2

    fresh_url = f"sqlite:///{tmp_path / 'calibration-target.db'}"
    run_migrations(fresh_url)
    fresh_engine = create_db_engine(fresh_url)
    try:
        imported = import_export(fresh_engine, archive)
        assert imported.imported_counts["evidence_quality_assessments"] == 2
        assert imported.imported_counts["conflict_severity_assessments"] == 1
        assert imported.imported_counts["falsification_summaries"] == 2
        assert _count(fresh_engine, ConflictSeverityAssessment) == 1
    finally:
        fresh_engine.dispose()

    with pytest.raises(CalibrationError) as missing_run:
        service.assess_conflicts("missing-run", local=True)
    assert missing_run.value.code == "run_not_found"
