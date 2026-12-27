"""CLI integration tests for `synapse run`."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_runner import _FakeCompletion, _make_factory, _Tracker
from typer.testing import CliRunner

from synapse.cli import app
from synapse.config import get_settings
from synapse.core.synthesis import SynthesisOutput
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.repositories import RunRepository
from synapse.pipeline import runner as runner_module

cli_runner = CliRunner()


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("SYNAPSE_DB__URL", f"sqlite:///{tmp_path / 'cli.db'}")
    monkeypatch.setenv("SYNAPSE_REPORT_DIR", str(tmp_path / "reports"))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def _patch_clients(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    completion: _FakeCompletion,
    tracker: _Tracker,
) -> None:
    monkeypatch.setattr(
        runner_module,
        "build_pipeline_clients",
        _make_factory(completion, tracker),
    )


def _run_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "run",
        "--a",
        "fish oil",
        "--c",
        "raynaud",
        "--before-year",
        "1986",
        "--citation-check-limit",
        "0",
        "--max-llm-calls",
        "10",
        "--output-dir",
        str(tmp_path / "reports"),
        *extra,
    ]


def test_diff_cli_compares_pipeline_runs_and_reports_reproducibility(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)

    first = cli_runner.invoke(app, _run_args(cli_env))
    assert first.exit_code == 0, first.output
    second = cli_runner.invoke(app, _run_args(cli_env, "--force"))
    assert second.exit_code == 0, second.output
    override = cli_runner.invoke(
        app,
        _run_args(
            cli_env,
            "--force",
            "--domain-profile-override",
            '{"scoring":{"thresholds":{"novel_threshold":85}}}',
        ),
    )
    assert override.exit_code == 0, override.output

    engine = create_db_engine(f"sqlite:///{cli_env / 'cli.db'}")
    try:
        with session_scope(engine) as session:
            runs = sorted(RunRepository(session).list_runs(), key=lambda item: item.created_at)
            assert len(runs) == 3
            first_id = runs[0].id
            second_id = runs[1].id
            override_id = runs[2].id
    finally:
        engine.dispose()

    identical = cli_runner.invoke(app, ["diff", first_id, second_id])
    assert identical.exit_code == 0, identical.output
    assert f"Diff pipeline_run: {first_id} -> {second_id}" in identical.output
    assert "Reproducibility: identical" in identical.output
    assert "deterministic_reproducible=True" in identical.output
    assert "Config changes" in identical.output
    assert "Evidence changes" in identical.output
    assert "Model output changes" in identical.output
    assert identical.output.count("- (none)") == 3
    assert "Informational artifact changes" in identical.output

    config_diff = cli_runner.invoke(
        app,
        ["diff", first_id, override_id, "--max-entries", "10", "--max-value-chars", "80"],
    )
    assert config_diff.exit_code == 0, config_diff.output
    assert "Reproducibility: expected_config_change" in config_diff.output
    assert "config.domain_profile_overrides.scoring" in config_diff.output
    assert "Config changes" in config_diff.output
    assert "Warning: diff truncated" not in config_diff.output

    missing = cli_runner.invoke(app, ["diff", "missing-left", "missing-right"])
    assert missing.exit_code == 1
    assert "Error (run_not_found)" in missing.output


def test_audit_cli_exports_and_verifies_pipeline_run(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)

    result = cli_runner.invoke(app, _run_args(cli_env))
    assert result.exit_code == 0, result.output
    engine = create_db_engine(f"sqlite:///{cli_env / 'cli.db'}")
    try:
        with session_scope(engine) as session:
            run = RunRepository(session).list_runs()[0]
            run_id = run.id
            run_audit_path = Path(run.audit_bundle_path or "")
    finally:
        engine.dispose()
    assert run_audit_path.is_file()

    # Simulate a legacy completed run created before audit bundles existed.
    run_audit_path.unlink()
    engine = create_db_engine(f"sqlite:///{cli_env / 'cli.db'}")
    try:
        with session_scope(engine) as session:
            legacy_run = RunRepository(session).get(run_id)
            assert legacy_run is not None
            legacy_run.audit_bundle_path = None
            legacy_run.audit_bundle_hash = None
            legacy_run.audit_bundle_schema_version = None
    finally:
        engine.dispose()
    missing_bundle = cli_runner.invoke(app, ["audit", "verify", run_id])
    assert missing_bundle.exit_code == 1
    assert "db_bundle_metadata_mismatch" in missing_bundle.output

    exported = cli_runner.invoke(app, ["audit", "export", run_id])
    assert exported.exit_code == 0, exported.output
    assert "Exported pipeline_run audit bundle:" in exported.output
    assert run_audit_path.is_file()

    verified = cli_runner.invoke(app, ["audit", "verify", run_id])
    assert verified.exit_code == 0, verified.output
    assert "Audit bundle verified" in verified.output
    assert "db_consistency" in verified.output

    standalone = cli_runner.invoke(app, ["audit", "verify-bundle", str(run_audit_path)])
    assert standalone.exit_code == 0, standalone.output

    dossier_md = cli_env / "reports" / run_id / "dossier.md"
    original = dossier_md.read_bytes()
    dossier_md.write_bytes(original.replace(b"Fish oil", b"Tamper!"))
    tampered = cli_runner.invoke(app, ["audit", "verify", run_id])
    assert tampered.exit_code == 1
    assert "artifact_hash_mismatch" in tampered.output
    dossier_md.write_bytes(original)

    missing = cli_runner.invoke(app, ["audit", "verify", "missing-run"])
    assert missing.exit_code == 1
    assert "run_not_found" in missing.output


def test_run_cli_full_and_cached_rerun(cli_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)

    result = cli_runner.invoke(app, _run_args(cli_env))

    assert result.exit_code == 0, result.output
    assert "Run " in result.output
    assert "completed" in result.output
    assert "Fish oil may improve Raynaud disease" in result.output
    assert "Confidence:" in result.output
    assert "JSON dossier:" in result.output
    assert "Markdown dossier:" in result.output
    assert tracker.client_builds == 1
    assert len(completion.calls) == 3

    engine = create_db_engine(f"sqlite:///{cli_env / 'cli.db'}")
    try:
        with session_scope(engine) as session:
            runs = RunRepository(session).list_runs()
            assert len(runs) == 1
            run_id = runs[0].id
            assert runs[0].status.value == "completed"
    finally:
        engine.dispose()
    json_path = cli_env / "reports" / run_id / "dossier.json"
    markdown_path = cli_env / "reports" / run_id / "dossier.md"
    assert json_path.exists()
    assert markdown_path.exists()
    json_bytes = json_path.read_bytes()
    markdown_bytes = markdown_path.read_bytes()

    cached = cli_runner.invoke(app, _run_args(cli_env))

    assert cached.exit_code == 0, cached.output
    assert "reused cached" in cached.output
    assert json_path.read_bytes() == json_bytes
    assert markdown_path.read_bytes() == markdown_bytes
    assert tracker.client_builds == 1
    assert len(completion.calls) == 3

    explicit_json = cli_env / "explicit" / "out.json"
    explicit_md = cli_env / "explicit" / "out.md"
    copied = cli_runner.invoke(
        app,
        _run_args(
            cli_env,
            "--json-out",
            str(explicit_json),
            "--markdown-out",
            str(explicit_md),
        ),
    )
    assert copied.exit_code == 0, copied.output
    assert explicit_json.read_bytes() == json_bytes
    assert explicit_md.read_bytes() == markdown_bytes
    assert f"JSON output: {explicit_json}" in copied.output
    assert f"Markdown output: {explicit_md}" in copied.output


def test_run_cli_failure_exit_code_and_resume(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completion = _FakeCompletion()
    completion.fail_once_formats.add(
        __import__("synapse.core.synthesis", fromlist=["SynthesisOutput"]).SynthesisOutput
    )
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)

    failed = cli_runner.invoke(app, _run_args(cli_env))

    assert failed.exit_code == 1
    assert "Pipeline failed at stage synthesis" in failed.output
    assert "Resume with: synapse run --resume" in failed.output
    engine = create_db_engine(f"sqlite:///{cli_env / 'cli.db'}")
    try:
        with session_scope(engine) as session:
            runs = RunRepository(session).list_runs()
            assert len(runs) == 1
            failed_run_id = runs[0].id
            assert runs[0].status.value == "failed"
    finally:
        engine.dispose()
    search_calls = tracker.pubmed_search_calls
    pubtator_calls = tracker.pubtator_calls
    assert not (cli_env / "reports" / failed_run_id / "dossier.json").exists()

    resumed = cli_runner.invoke(
        app,
        [
            "run",
            "--resume",
            failed_run_id,
            "--output-dir",
            str(cli_env / "reports"),
        ],
    )

    assert resumed.exit_code == 0, resumed.output
    assert "completed (resumed)" in resumed.output
    assert tracker.pubmed_search_calls == search_calls
    assert tracker.pubtator_calls == pubtator_calls
    assert (cli_env / "reports" / failed_run_id / "dossier.json").exists()
    with session_scope(engine) as session:
        run = RunRepository(session).get(failed_run_id)
        assert run is not None
        assert run.status.value == "completed"


def test_run_cli_budget_failure_resume_with_higher_budget(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)
    args = [
        "run",
        "--a",
        "fish oil",
        "--c",
        "raynaud",
        "--before-year",
        "1986",
        "--citation-check-limit",
        "0",
        "--max-llm-calls",
        "1",
        "--output-dir",
        str(cli_env / "reports"),
    ]

    failed = cli_runner.invoke(app, args)

    assert failed.exit_code == 1
    assert "budget" in failed.output.lower()
    engine = create_db_engine(f"sqlite:///{cli_env / 'cli.db'}")
    try:
        with session_scope(engine) as session:
            run = RunRepository(session).list_runs()[0]
            run_id = run.id
            assert run.status.value == "failed"
    finally:
        engine.dispose()

    resumed = cli_runner.invoke(
        app,
        [
            "run",
            "--resume",
            run_id,
            "--max-llm-calls",
            "10",
            "--output-dir",
            str(cli_env / "reports"),
        ],
    )

    assert resumed.exit_code == 0, resumed.output
    assert "completed (resumed)" in resumed.output
    assert (cli_env / "reports" / run_id / "dossier.json").exists()


def test_run_cli_claim_extraction_options(cli_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)

    result = cli_runner.invoke(
        app,
        [
            *_run_args(cli_env),
            "--claim-extraction",
            "--max-claims-per-document",
            "5",
            "--claim-max-batches-per-document",
            "2",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(completion.calls) == 7
    engine = create_db_engine(f"sqlite:///{cli_env / 'cli.db'}")
    try:
        with session_scope(engine) as session:
            run = RunRepository(session).list_runs()[0]
            claims_config = run.config_snapshot["config"]["claims"]
            assert claims_config == {
                "enabled": True,
                "max_claims_per_document": 5,
                "max_batches_per_document": 2,
                "batch_chars": 6000,
                "batch_chunks": 8,
            }
            section = run.manifest["claim_extraction"]
            assert section["enabled"] is True
            assert section["schema_version"] == "claims-v2"
            assert section["constraints"]["max_claims_per_document"] == 5
            assert section["counts"]["llm_calls"] == 4
    finally:
        engine.dispose()

    conflict = cli_runner.invoke(
        app,
        [*_run_args(cli_env), "--claim-extraction", "--no-claim-extraction"],
    )
    assert conflict.exit_code != 0
    assert "cannot be combined" in conflict.output


def test_run_cli_seed_and_hybrid_modes(cli_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)

    seeded = cli_runner.invoke(
        app,
        [
            "run",
            "--retrieval-mode",
            "seed-papers",
            "--seed-a",
            "PMID:101",
            "--seed-c",
            "201",
            "--seed-expansion",
            "none",
            "--citation-check-limit",
            "0",
            "--output-dir",
            str(cli_env / "reports"),
        ],
    )

    assert seeded.exit_code == 0, seeded.output
    assert "completed" in seeded.output
    assert "Hypothesis:" in seeded.output

    hybrid = cli_runner.invoke(
        app,
        [
            "run",
            "--a",
            "fish oil",
            "--c",
            "raynaud",
            "--seed-a",
            "102",
            "--seed-c",
            "202",
            "--seed-expansion",
            "references",
            "--citation-check-limit",
            "0",
            "--output-dir",
            str(cli_env / "reports"),
        ],
    )

    assert hybrid.exit_code == 0, hybrid.output
    engine = create_db_engine(f"sqlite:///{cli_env / 'cli.db'}")
    try:
        with session_scope(engine) as session:
            runs = RunRepository(session).list_runs()
            assert len(runs) == 2
            by_mode = {run.config_snapshot["config"]["retrieval_mode"]: run for run in runs}
            assert set(by_mode) == {"seed_papers", "hybrid"}
            assert by_mode["seed_papers"].entity_a_text == "Seed literature A"
            assert by_mode["seed_papers"].manifest["retrieval_mode"] == "seed_papers"
            assert by_mode["seed_papers"].manifest["entity_a"]["included_pmids"] == ["101"]
            assert by_mode["hybrid"].manifest["retrieval_mode"] == "hybrid"
            assert by_mode["hybrid"].manifest["entity_a"]["seed_pmids"] == ["102"]
            assert by_mode["hybrid"].config_snapshot["config"]["seed_papers_c"][0]["value"] == "202"
    finally:
        engine.dispose()
    assert tracker.client_builds == 2


def test_run_cli_seed_resume_uses_stored_config(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completion = _FakeCompletion()
    completion.fail_once_formats.add(SynthesisOutput)
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)
    args = [
        "run",
        "--retrieval-mode",
        "seed_papers",
        "--seed-a",
        "101",
        "--seed-c",
        "201",
        "--seed-expansion",
        "none",
        "--citation-check-limit",
        "0",
        "--output-dir",
        str(cli_env / "reports"),
    ]

    failed = cli_runner.invoke(app, args)

    assert failed.exit_code == 1
    engine = create_db_engine(f"sqlite:///{cli_env / 'cli.db'}")
    try:
        with session_scope(engine) as session:
            run = RunRepository(session).list_runs()[0]
            run_id = run.id
            assert run.status.value == "failed"
            assert run.manifest["retrieval_mode"] == "seed_papers"
        resumed = cli_runner.invoke(
            app,
            ["run", "--resume", run_id, "--output-dir", str(cli_env / "reports")],
        )
        assert resumed.exit_code == 0, resumed.output
        assert "completed (resumed)" in resumed.output
        with session_scope(engine) as session:
            run = RunRepository(session).get(run_id)
            assert run is not None
            assert run.status.value == "completed"
            assert run.config_snapshot["config"]["retrieval_mode"] == "seed_papers"
            assert run.manifest["retrieval_mode"] == "seed_papers"
    finally:
        engine.dispose()
    assert tracker.pubmed_search_calls == 0


def test_run_cli_citation_chase_bounds_and_entity_roots(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)

    seeded = cli_runner.invoke(
        app,
        [
            "run",
            "--retrieval-mode",
            "seed-papers",
            "--seed-a",
            "101",
            "--seed-c",
            "201",
            "--seed-expansion",
            "references",
            "--citation-max-depth",
            "2",
            "--citation-max-frontier",
            "7",
            "--citation-max-nodes",
            "70",
            "--citation-max-edges",
            "700",
            "--citation-max-paths",
            "70",
            "--citation-max-paths-per-target",
            "3",
            "--citation-max-lookups",
            "50",
            "--citation-check-limit",
            "0",
            "--output-dir",
            str(cli_env / "reports"),
        ],
    )
    assert seeded.exit_code == 0, seeded.output

    chased = cli_runner.invoke(
        app,
        [
            "run",
            "--a",
            "fish oil",
            "--c",
            "raynaud",
            "--before-year",
            "1986",
            "--citation-chase-entity-roots",
            "--citation-max-depth",
            "2",
            "--citation-max-frontier",
            "5",
            "--citation-max-nodes",
            "50",
            "--citation-check-limit",
            "0",
            "--max-llm-calls",
            "10",
            "--output-dir",
            str(cli_env / "reports"),
        ],
    )
    assert chased.exit_code == 0, chased.output

    engine = create_db_engine(f"sqlite:///{cli_env / 'cli.db'}")
    try:
        with session_scope(engine) as session:
            runs = RunRepository(session).list_runs()
            assert len(runs) == 2
            by_mode = {run.manifest["retrieval_mode"]: run for run in runs}
            seed_config = by_mode["seed_papers"].config_snapshot["config"]["seed_expansion"]
            assert seed_config["max_hops"] == 2
            assert seed_config["max_nodes_per_hop"] == 7
            assert seed_config["max_nodes_total"] == 70
            assert seed_config["max_edges_total"] == 700
            assert seed_config["max_paths_total"] == 70
            assert seed_config["max_paths_per_target"] == 3
            assert seed_config["max_lookups_total"] == 50
            assert by_mode["seed_papers"].manifest["expansion"]["max_nodes_total"] == 70
            assert by_mode["seed_papers"].manifest["citation_graph"]["persisted"] is True

            entity_config = by_mode["entity_pair"].config_snapshot["config"]["seed_expansion"]
            assert entity_config["chase_entity_roots"] is True
            assert entity_config["max_hops"] == 2
            assert entity_config["max_nodes_per_hop"] == 5
            assert entity_config["max_nodes_total"] == 50
            assert by_mode["entity_pair"].manifest["citation_graph"]["persisted"] is True
    finally:
        engine.dispose()


def test_run_cli_similar_work_options(cli_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)

    enabled = cli_runner.invoke(
        app,
        [
            "run",
            "--retrieval-mode",
            "seed-papers",
            "--seed-a",
            "101",
            "--seed-c",
            "201",
            "--seed-expansion",
            "none",
            "--similar-work",
            "--similar-methods",
            "bibliographic-coupling,co-citation",
            "--similar-max-anchors",
            "4",
            "--similar-max-neighbors",
            "12",
            "--similar-max-lookups",
            "30",
            "--similar-max-candidates",
            "15",
            "--similar-max-candidates-total",
            "25",
            "--similar-min-shared",
            "2",
            "--similar-min-score",
            "0.1",
            "--similar-bibliographic-weight",
            "1.5",
            "--similar-co-citation-weight",
            "0.5",
            "--similar-embedding-weight",
            "0.25",
            "--no-similar-include-query-anchors",
            "--citation-check-limit",
            "0",
            "--output-dir",
            str(cli_env / "reports"),
        ],
    )
    assert enabled.exit_code == 0, enabled.output

    disabled = cli_runner.invoke(
        app,
        [
            "run",
            "--retrieval-mode",
            "seed-papers",
            "--seed-a",
            "101",
            "--seed-c",
            "201",
            "--seed-expansion",
            "none",
            "--no-similar-work",
            "--citation-check-limit",
            "0",
            "--output-dir",
            str(cli_env / "reports"),
        ],
    )
    assert disabled.exit_code == 0, disabled.output

    engine = create_db_engine(f"sqlite:///{cli_env / 'cli.db'}")
    try:
        with session_scope(engine) as session:
            runs = RunRepository(session).list_runs()
            assert len(runs) == 2
            enabled_run = next(
                run
                for run in runs
                if run.config_snapshot["config"]["similar_work"]["enabled"] is True
            )
            disabled_run = next(
                run
                for run in runs
                if run.config_snapshot["config"]["similar_work"]["enabled"] is False
            )
            enabled_config = enabled_run.config_snapshot["config"]["similar_work"]
            assert enabled_config["enabled"] is True
            assert set(enabled_config["methods"]) == {
                "bibliographic_coupling",
                "co_citation",
            }
            assert enabled_config["max_anchors_per_side"] == 4
            assert enabled_config["max_neighbors_per_anchor"] == 12
            assert enabled_config["max_two_hop_lookups_per_side"] == 30
            assert enabled_config["max_candidates_per_side"] == 15
            assert enabled_config["max_candidates_total"] == 25
            assert enabled_config["min_shared_neighbors"] == 2
            assert enabled_config["min_similarity_score"] == pytest.approx(0.1)
            assert enabled_config["bibliographic_coupling_weight"] == pytest.approx(1.5)
            assert enabled_config["co_citation_weight"] == pytest.approx(0.5)
            assert enabled_config["embedding_weight"] == pytest.approx(0.25)
            assert enabled_config["include_query_hits_as_anchors"] is False
            enabled_manifest = enabled_run.manifest["similar_work"]
            assert enabled_manifest["enabled"] is True
            assert enabled_manifest["persisted"] is True
            assert enabled_manifest["methods"] == [
                "bibliographic_coupling",
                "co_citation",
            ]

            disabled_config = disabled_run.config_snapshot["config"]["similar_work"]
            assert disabled_config["enabled"] is False
            assert disabled_run.manifest["similar_work"]["enabled"] is False
    finally:
        engine.dispose()


def test_run_cli_rejects_unknown_domain_profile(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)

    result = cli_runner.invoke(
        app,
        [
            "run",
            "--a",
            "fish oil",
            "--c",
            "raynaud",
            "--domain-profile",
            "missing-domain",
        ],
    )

    assert result.exit_code == 1
    assert "unknown domain profile" in result.output
    assert tracker.client_builds == 0


def test_run_cli_requires_entities_or_resume(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    completion = _FakeCompletion()
    tracker = _Tracker()
    _patch_clients(monkeypatch, cli_env, completion, tracker)

    result = cli_runner.invoke(app, ["run"])

    assert result.exit_code == 1
    assert "--a and --c are required" in result.output
    assert tracker.client_builds == 0
