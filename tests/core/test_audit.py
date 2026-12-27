"""Tests for canonical audit bundle hashing, evidence, and verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from synapse.core.audit import (
    AUDIT_BUNDLE_SCHEMA_VERSION,
    AuditArtifact,
    AuditBundle,
    AuditInputRef,
    AuditInputs,
    artifact_from_bytes,
    build_evidence_record,
    build_local_audit_bundle,
    build_local_sanitized_config,
    build_pipeline_audit_bundle,
    canonical_json,
    compute_bundle_hash,
    extract_local_evidence,
    extract_pipeline_evidence,
    load_audit_bundle,
    sanitize_config,
    sha256_json,
    verify_audit_bundle,
    verify_audit_bundle_file,
    write_audit_bundle,
)

PIPELINE_GOLDEN_HASH = "2d4524fbc785870336a811fb01317695d022c3dfa7443c7613c6292d5f8994b7"
LOCAL_GOLDEN_HASH = "5dd0a1171461c129b2be2dace1fd53785c5040c3f84182f62dca646a96dadc5d"


def _pipeline_dossier() -> dict[str, Any]:
    return {
        "schema_version": "dossier-v1",
        "generated_at": "2026-01-01T00:01:00+00:00",
        "pipeline_version": "0.1.0",
        "run_id": "run-fixed",
        "hypothesis_id": "hyp-fixed",
        "query": {
            "entity_a": "fish oil",
            "entity_c": "raynaud",
            "constraints": {"before_year": 1986},
            "corpus": {"scope_key": "scope-fixed", "corpus_hash": "c" * 64},
            "disjointness": {"status": "disjoint"},
        },
        "hypothesis": {
            "statement": "Fish oil may improve Raynaud disease via Bridge Molecule.",
            "bridge": {
                "rank": 1,
                "entity_id": "MESH:B1",
                "name": "Bridge Molecule",
                "entity_type": "CHEMICAL",
                "score": 0.9,
                "paper_count_a": 1,
                "paper_count_c": 1,
                "pmids_a": ["101"],
                "pmids_c": ["201"],
                "novelty_flag": True,
            },
            "chain": [
                {
                    "step": 1,
                    "role": "A_to_B",
                    "from_entity": "fish oil",
                    "to_entity": "Bridge Molecule",
                    "direction": "decreases",
                    "mechanism": "Fish oil reduces Bridge Molecule.",
                    "pmids": ["101"],
                    "confidence": 0.7,
                    "confidence_rationale": "Grounded in PMID 101.",
                    "evidence_quotes": [
                        {"pmid": "101", "quote": "Bridge Molecule reduces blood viscosity"}
                    ],
                },
                {
                    "step": 2,
                    "role": "B_to_C",
                    "from_entity": "Bridge Molecule",
                    "to_entity": "Raynaud disease",
                    "direction": "increases",
                    "mechanism": "Bridge Molecule is elevated in disease.",
                    "pmids": ["201"],
                    "confidence": 0.6,
                    "confidence_rationale": "Grounded in PMID 201.",
                    "evidence_quotes": [
                        {
                            "pmid": "201",
                            "quote": "Bridge Molecule is elevated in Raynaud disease",
                        }
                    ],
                },
            ],
            "rationale": "Traceable chain.",
            "assumptions": ["Causal mediator."],
            "limitations": ["Small corpus."],
        },
        "bridge_network": [
            {
                "rank": 1,
                "entity_id": "MESH:B1",
                "name": "Bridge Molecule",
                "entity_type": "CHEMICAL",
                "score": 0.9,
                "paper_count_a": 1,
                "paper_count_c": 1,
                "pmids_a": ["101"],
                "pmids_c": ["201"],
                "novelty_flag": True,
            }
        ],
        "scores": {
            "confidence": {
                "score": 82.0,
                "rubric_version": "confidence-rubric-v1",
                "components": [],
            },
            "novelty": {
                "score": 91.0,
                "status": "novel",
                "rubric_version": "novelty-rubric-v1",
                "components": [],
                "thresholds": {"novel": 70.0, "semi_novel": 40.0},
            },
        },
        "experimental_protocol": {
            "objective": "Test the chain.",
            "models": [
                {
                    "kind": "in_vivo",
                    "name": "Mouse model",
                    "rationale": "Test.",
                    "linked_steps": [1, 2],
                    "pmids": ["101"],
                }
            ],
            "cell_lines": [
                {
                    "name": "Endothelial cells",
                    "rationale": "Test.",
                    "linked_steps": [1],
                    "pmids": [],
                }
            ],
            "doses": [],
            "controls": [],
            "readouts": [
                {
                    "name": "Plasma level",
                    "method": "ELISA",
                    "timepoint": "day 28",
                    "expected_effect": "decrease",
                    "primary": True,
                    "rationale": "Test.",
                    "linked_steps": [1],
                    "pmids": ["101"],
                }
            ],
            "falsification_criteria": [],
            "timeline": [],
            "limitations": [],
        },
        "citations": [
            {
                "pmid": "101",
                "title": "Paper 101",
                "authors": ["Ada Lovelace"],
                "side": "A",
                "used_in": ["chain"],
            },
            {
                "pmid": "201",
                "title": "Paper 201",
                "authors": ["Ada Lovelace"],
                "side": "C",
                "used_in": ["chain"],
            },
        ],
        "provenance": {
            "models": {
                "synthesis": "fake-synthesis",
                "critic": "fake-critic",
                "protocol": "fake-protocol",
            },
            "prompt_versions": {
                "synthesis": "synthesis-v1",
                "critic": "critic-v1",
                "protocol": "protocol-v1",
            },
            "rubrics": {
                "confidence": "confidence-rubric-v1",
                "novelty": "novelty-rubric-v1",
                "bridge_scoring": "scoring-v1",
            },
            "verification": {
                "synthesis": {"passed": True, "checked_pmids": ["101"], "errors": []},
                "critic": {"passed": True, "checked_pmids": [], "errors": []},
                "protocol": {"passed": True, "checked_pmids": [], "errors": []},
            },
            "critic": {
                "verdict": "accept",
                "summary": "Grounded.",
                "strengths": [],
                "issues": [],
                "referenced_pmids": [],
                "confidence": 0.8,
            },
            "stage_statuses": {"dossier": "completed"},
            "manifest_keys": ["corpus", "dossier"],
            "corpus_scope_key": "scope-fixed",
            "corpus_hash": "c" * 64,
            "domain_profile": "biomedical",
            "domain_profile_version": "1",
            "concept_schema": "biomedical-concepts:1",
            "claim_schema": "biomedical-claims:1",
            "validation_template": "biomedical-experimental-protocol:protocol-v1",
            "scoring_profile_hash": "d" * 64,
            "scoring_thresholds": {"novel": 70.0, "semi_novel": 40.0},
        },
        "warnings": ["example warning"],
    }


def _local_report() -> dict[str, Any]:
    return {
        "schema_version": "local-discovery-v1",
        "run_id": "local-fixed",
        "query": "Can coolant flow prevent thermal runaway?",
        "domain_profile": "engineering",
        "document_ids": [1, 2],
        "generated_at": "2026-01-01T00:01:00+00:00",
        "summary": "Grounded local summary.",
        "hypotheses": [
            {
                "statement": "Coolant flow may prevent thermal runaway.",
                "mechanism_chain": ["Coolant Flow", "Thermal Runaway"],
                "rationale": "Grounded.",
                "confidence": 0.8,
                "assumptions": [],
                "limitations": [],
                "validation_plan": ["Run a pack test."],
                "structured_plan": {
                    "objective": "Validate mechanism.",
                    "sections": [
                        {
                            "name": "experiment",
                            "title": "Experiment",
                            "items": [
                                {
                                    "title": "Thermal test",
                                    "description": "Run cell pack test.",
                                    "linked_steps": [1],
                                    "pmids": [],
                                    "evidence": [
                                        {
                                            "document_id": 1,
                                            "chunk_index": 0,
                                            "pmid": None,
                                            "quote": "Coolant flow prevents thermal runaway",
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                },
                "evidence": [
                    {
                        "document_id": 1,
                        "chunk_index": 0,
                        "quote": "Coolant flow prevents thermal runaway",
                    }
                ],
            }
        ],
        "relevant_concepts": ["Coolant Flow", "Thermal Runaway"],
        "bridges": [
            {
                "concept": "Coolant Flow",
                "normalized_name": "coolant flow",
                "concept_type": "PROCESS",
                "score": 0.85,
                "document_count": 2,
                "document_ids": [1, 2],
                "mention_count": 3,
                "claim_count": 1,
                "supporting_claims": [
                    {
                        "document_id": 1,
                        "subject": "Coolant Flow",
                        "predicate": "prevents",
                        "object": "Thermal Runaway",
                        "confidence": 0.9,
                        "chunk_index": 0,
                        "evidence_quote": "Coolant flow prevents thermal runaway",
                        "polarity": "positive",
                        "qualifiers": [],
                        "evidence": [],
                    }
                ],
            }
        ],
        "evidence_chunks": [],
        "semantic_edges": [],
        "communities": [],
        "bridge_paths": [
            {
                "path_hash": "p" * 64,
                "path_kind": "direct",
                "rank": 0,
                "nodes": ["concept:coolant flow", "concept:thermal runaway"],
                "labels": [],
                "community_ids": [],
                "crosses_communities": False,
                "hops": 1,
                "score": 0.7,
                "score_components": {},
                "source_anchors": [],
                "target_anchors": [],
                "steps": [],
                "supporting_pmids": [],
                "supporting_documents": ["1", "2"],
                "supporting_claims": [],
                "supporting_evidence": ["1", "2"],
            }
        ],
        "patterns": [
            {
                "pattern_id": "contradiction:abc",
                "kind": "contradiction",
                "title": "Contradiction example",
                "summary": "Opposing evidence.",
                "score": 0.75,
                "confidence": 0.7,
                "subject": "Coolant Flow",
                "object": "Thermal Stability",
                "relation": None,
                "concepts": ["Coolant Flow"],
                "document_ids": [1, 2],
                "claim_keys": [],
                "evidence": [
                    {
                        "document_id": 2,
                        "chunk_index": 0,
                        "quote": "Coolant flow degrades thermal stability",
                        "role": "oppose",
                        "claim_key": None,
                        "subject": "Coolant Flow",
                        "predicate": "degrades",
                        "object": "Thermal Stability",
                        "claim_polarity": "positive",
                        "relation_polarity": "negative",
                        "effective_polarity": "negative",
                        "confidence": 0.9,
                    }
                ],
                "metadata": {},
            }
        ],
        "graph": {
            "document_count": 2,
            "concept_count": 4,
            "claim_count": 3,
            "graph_nodes": 6,
            "graph_edges": 5,
            "semantic_edge_count": 0,
            "community_count": 1,
        },
        "warnings": [],
        "graph_version": "local-graph-v1",
        "pattern_version": "pattern-v1",
        "domain_profile_version": "1",
        "validation_template": "engineering-validation-plan:engineering-validation-v1",
        "scoring_profile_hash": "e" * 64,
        "validation_plan_version": "validation-plan-v1",
    }


def _fixed_pipeline_bundle(tmp_path: Path) -> tuple[AuditBundle, bytes, bytes]:
    dossier = _pipeline_dossier()
    json_bytes = (json.dumps(dossier, indent=2, sort_keys=True) + "\n").encode("utf-8")
    markdown_bytes = b"# Dossier\n\nGrounded dossier.\n"
    bundle = build_pipeline_audit_bundle(
        subject_id="run-fixed",
        created_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:01:00+00:00",
        status="completed",
        config_hash="f" * 64,
        config_snapshot={
            "config": {
                "entity_a_text": "fish oil",
                "entity_c_text": "raynaud",
                "output_dir": str(tmp_path / "reports"),
                "domain_profile_file": str(tmp_path / "profile.json"),
                "llm": {"api_key": "super-secret", "max_tokens": 100, "model": "fake"},
            }
        },
        manifest={
            "corpus": {"scope_key": "scope-fixed", "corpus_hash": "c" * 64},
            "dossier": {"artifacts": {}},
        },
        dossier_json=dossier,
        artifacts=[
            artifact_from_bytes("dossier_json", "dossier.json", json_bytes),
            artifact_from_bytes("dossier_markdown", "dossier.md", markdown_bytes),
        ],
        inputs=AuditInputs(
            scope_key="scope-fixed",
            corpus_hash="c" * 64,
            items=[
                AuditInputRef(
                    kind="paper",
                    id="101",
                    side="A",
                    title="Paper 101",
                    content_hash="a" * 64,
                    source_id="101",
                )
            ],
            source_hashes={"paper:101:A": "a" * 64},
        ),
        llm_usage={"calls": 1, "input_tokens": 10, "output_tokens": 5, "cost_usd": 0.01},
    )
    return bundle, json_bytes, markdown_bytes


def _fixed_local_bundle() -> tuple[AuditBundle, bytes, bytes]:
    report = _local_report()
    json_bytes = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
    markdown_bytes = b"# Local report\n\nGrounded.\n"
    sanitized_config = build_local_sanitized_config(
        report,
        {
            "upload_dir": "/tmp/machine/uploads",
            "chunk_chars": 1200,
            "max_evidence_chunks": 8,
        },
    )
    bundle = build_local_audit_bundle(
        subject_id="local-fixed",
        created_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:01:00+00:00",
        status="completed",
        query="Can coolant flow prevent thermal runaway?",
        report_json=report,
        artifacts=[
            artifact_from_bytes("local_report_json", "report.json", json_bytes),
            artifact_from_bytes("local_report_markdown", "report.md", markdown_bytes),
        ],
        inputs=AuditInputs(
            scope_key="local-documents:fixed",
            query="Can coolant flow prevent thermal runaway?",
            corpus_hash="b" * 64,
            items=[
                AuditInputRef(
                    kind="document",
                    id="1",
                    title="Cooling",
                    content_hash="1" * 64,
                    filename="cooling.md",
                )
            ],
            source_hashes={"document:1": "1" * 64},
        ),
        sanitized_config=sanitized_config,
    )
    return bundle, json_bytes, markdown_bytes


def _write_bundle_fixture(
    tmp_path: Path,
    bundle: AuditBundle,
    json_bytes: bytes,
    markdown_bytes: bytes,
    *,
    directory: str = "bundle",
) -> tuple[Path, Path]:
    root = tmp_path / directory
    root.mkdir(parents=True, exist_ok=True)
    if bundle.subject.kind == "pipeline_run":
        json_name, markdown_name = "dossier.json", "dossier.md"
    else:
        json_name, markdown_name = "report.json", "report.md"
    (root / json_name).write_bytes(json_bytes)
    (root / markdown_name).write_bytes(markdown_bytes)
    bundle_path = write_audit_bundle(root / "audit_bundle.json", bundle)
    return bundle_path, root


def _rehash(bundle: AuditBundle) -> AuditBundle:
    updated = bundle.model_copy(deep=True)
    updated.bundle_hash = compute_bundle_hash(updated)
    return updated


def test_canonical_json_and_config_sanitization() -> None:
    assert canonical_json({"b": 1, "a": [3, 2]}) == '{"a":[3,2],"b":1}'
    assert sha256_json({"a": 1}) == hashlib.sha256(b'{"a":1}').hexdigest()
    sanitized = sanitize_config(
        {
            "output_dir": "/tmp/out",
            "domain_profile_file": "/tmp/profile.json",
            "upload_dir": "/tmp/uploads",
            "llm": {
                "api_key": "secret",
                "client_secret": "secret-2",
                "max_tokens": 123,
                "max_tokens_per_call": 50,
            },
            "nested": {"password": "pw", "keep": "yes"},
        }
    )
    assert "output_dir" not in sanitized
    assert "domain_profile_file" not in sanitized
    assert "upload_dir" not in sanitized
    assert sanitized["llm"]["api_key"] == "<redacted>"
    assert sanitized["llm"]["client_secret"] == "<redacted>"
    assert sanitized["llm"]["max_tokens"] == 123
    assert sanitized["llm"]["max_tokens_per_call"] == 50
    assert sanitized["nested"]["password"] == "<redacted>"
    assert sanitized["nested"]["keep"] == "yes"
    assert sanitized["llm"]["api_key"] != "secret"


def test_pipeline_bundle_golden_hash_evidence_and_roundtrip(tmp_path: Path) -> None:
    bundle, json_bytes, markdown_bytes = _fixed_pipeline_bundle(tmp_path)
    assert bundle.schema_version == AUDIT_BUNDLE_SCHEMA_VERSION
    assert bundle.bundle_hash == PIPELINE_GOLDEN_HASH
    assert bundle.config.sanitized_config["llm"]["api_key"] == "<redacted>"
    assert "output_dir" not in bundle.config.sanitized_config
    assert "domain_profile_file" not in bundle.config.sanitized_config
    assert str(tmp_path) not in canonical_json(bundle.model_dump(mode="json"))

    refs = extract_pipeline_evidence(_pipeline_dossier())
    kinds = bundle.evidence.by_kind
    assert kinds["chain_quote"] == 2
    assert kinds["chain_pmid"] == 2
    assert kinds["protocol_pmid"] == 2
    assert kinds["citation"] == 2
    assert bundle.evidence.count == len(refs) == 8
    assert bundle.evidence.digest == build_evidence_record(refs).digest
    assert bundle.summary.counts["bridges"] == 1
    assert bundle.summary.validation == {
        "synthesis": True,
        "critic": True,
        "protocol": True,
    }
    assert bundle.provenance.domain_profile == "biomedical"
    assert bundle.provenance.models["synthesis"] == "fake-synthesis"
    assert bundle.provenance.llm_usage["calls"] == 1

    bundle_path, root = _write_bundle_fixture(tmp_path, bundle, json_bytes, markdown_bytes)
    loaded = load_audit_bundle(bundle_path)
    assert loaded == bundle
    report = verify_audit_bundle_file(bundle_path, artifact_root=root)
    assert report.verified is True
    assert report.error_codes == []
    assert report.bundle_hash == bundle.bundle_hash
    assert report.checks == [
        "bundle_hash",
        "subject_completed",
        "artifacts",
        "evidence_and_content",
        "config_hash",
    ]

    other_bundle, _, _ = _fixed_pipeline_bundle(tmp_path / "different-machine")
    assert other_bundle.bundle_hash == bundle.bundle_hash


def test_local_bundle_golden_hash_evidence_and_config_hash() -> None:
    bundle, _, _ = _fixed_local_bundle()
    assert bundle.bundle_hash == LOCAL_GOLDEN_HASH
    assert bundle.config.hash_source == "canonical_sanitized_config"
    assert bundle.config.config_hash == sha256_json(bundle.config.sanitized_config)
    assert "upload_dir" not in bundle.config.sanitized_config
    assert bundle.inputs.scope_key == "local-documents:fixed"
    assert bundle.inputs.query == "Can coolant flow prevent thermal runaway?"
    assert bundle.inputs.source_hashes == {"document:1": "1" * 64}
    kinds = bundle.evidence.by_kind
    assert kinds["hypothesis_evidence"] == 1
    assert kinds["structured_plan_evidence"] == 1
    assert kinds["pattern_evidence"] == 1
    assert kinds["bridge_claim_quote"] == 1
    assert kinds["bridge_path_support"] == 2
    assert bundle.evidence.count == len(extract_local_evidence(_local_report())) == 6
    assert bundle.summary.pattern_counts == {"contradiction": 1}
    assert bundle.summary.counts["hypotheses"] == 1
    assert bundle.provenance.domain_profile == "engineering"
    assert bundle.provenance.code_versions["graph"] == "local-graph-v1"


def test_verifier_tamper_cases(tmp_path: Path) -> None:
    bundle, json_bytes, markdown_bytes = _fixed_pipeline_bundle(tmp_path)
    bundle_path, root = _write_bundle_fixture(tmp_path, bundle, json_bytes, markdown_bytes)

    mutated = bundle.model_copy(deep=True)
    mutated.summary.warnings.append("tampered")
    report = verify_audit_bundle(mutated, artifact_root=root)
    assert report.verified is False
    assert "bundle_hash_mismatch" in report.error_codes

    missing_hash = bundle.model_copy(deep=True)
    missing_hash.bundle_hash = ""
    report = verify_audit_bundle(missing_hash, artifact_root=root)
    assert "bundle_hash_missing" in report.error_codes

    unsupported = bundle.model_dump(mode="json")
    unsupported["schema_version"] = "audit-bundle-v999"
    report = verify_audit_bundle(unsupported, artifact_root=root)
    assert report.error_codes == ["unsupported_schema_version"]

    failed_subject = bundle.model_copy(deep=True)
    failed_subject.subject.status = "failed"
    report = verify_audit_bundle(_rehash(failed_subject), artifact_root=root)
    assert report.error_codes == ["subject_not_completed"]

    extra_artifact = bundle.model_copy(deep=True)
    extra_artifact.artifacts.append(
        AuditArtifact(role="extra", filename="extra.txt", sha256="0" * 64, bytes=0)
    )
    report = verify_audit_bundle(_rehash(extra_artifact), artifact_root=root)
    assert "unexpected_artifact" in report.error_codes

    wrong_name = bundle.model_copy(deep=True)
    wrong_name.artifacts[0].filename = "wrong.json"
    report = verify_audit_bundle(_rehash(wrong_name), artifact_root=root)
    assert "artifact_role_mismatch" in report.error_codes

    missing_artifact = bundle.model_copy(deep=True)
    missing_artifact.artifacts = [
        artifact for artifact in missing_artifact.artifacts if artifact.role != "dossier_markdown"
    ]
    report = verify_audit_bundle(_rehash(missing_artifact), artifact_root=root)
    assert "missing_required_artifact" in report.error_codes

    evidence_digest = bundle.model_copy(deep=True)
    evidence_digest.evidence.digest = "0" * 64
    report = verify_audit_bundle(_rehash(evidence_digest), artifact_root=root)
    assert "evidence_digest_mismatch" in report.error_codes

    quote_hash = bundle.model_copy(deep=True)
    quote_ref = next(ref for ref in quote_hash.evidence.refs if ref.kind == "chain_quote")
    quote_ref.quote_sha256 = "0" * 64
    report = verify_audit_bundle(_rehash(quote_hash), artifact_root=root)
    assert "evidence_quote_hash_mismatch" in report.error_codes

    profile_tamper = bundle.model_copy(deep=True)
    profile_tamper.provenance.domain_profile_version = "999"
    report = verify_audit_bundle(_rehash(profile_tamper), artifact_root=root)
    assert report.error_codes == ["provenance_mismatch"]

    # Forge both the artifact hash and bundle hash after altering a score.
    score_tamper_json = json_bytes.replace(b'"score": 82.0', b'"score": 99.0')
    score_root = tmp_path / "score-forged"
    score_root.mkdir()
    (score_root / "dossier.json").write_bytes(score_tamper_json)
    (score_root / "dossier.md").write_bytes(markdown_bytes)
    forged_score = bundle.model_copy(deep=True)
    for artifact in forged_score.artifacts:
        if artifact.role == "dossier_json":
            artifact.sha256 = hashlib.sha256(score_tamper_json).hexdigest()
            artifact.bytes = len(score_tamper_json)
    report = verify_audit_bundle(_rehash(forged_score), artifact_root=score_root)
    assert "summary_mismatch" in report.error_codes

    assert verify_audit_bundle_file(
        bundle_path,
        artifact_root=root,
        expected_bundle_hash="0" * 64,
    ).error_codes == ["bundle_hash_mismatch"]

    # Same-size artifact tamper triggers hash mismatch without size mismatch.
    markdown_path = root / "dossier.md"
    markdown_path.write_bytes(markdown_bytes.replace(b"Grounded", b"Tampered"))
    report = verify_audit_bundle_file(bundle_path, artifact_root=root)
    assert "artifact_hash_mismatch" in report.error_codes
    assert "artifact_size_mismatch" not in report.error_codes

    # Different-size tamper triggers both size and hash mismatch.
    markdown_path.write_bytes(markdown_bytes + b"extra")
    report = verify_audit_bundle_file(bundle_path, artifact_root=root)
    assert "artifact_size_mismatch" in report.error_codes
    assert "artifact_hash_mismatch" in report.error_codes

    markdown_path.unlink()
    report = verify_audit_bundle_file(bundle_path, artifact_root=root)
    assert "artifact_missing" in report.error_codes

    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text("{not valid json", encoding="utf-8")
    report = verify_audit_bundle_file(invalid_path)
    assert report.error_codes == ["bundle_file_invalid_json"]


def test_local_bundle_verification_and_artifact_evidence_tamper(tmp_path: Path) -> None:
    bundle, json_bytes, markdown_bytes = _fixed_local_bundle()
    bundle_path, root = _write_bundle_fixture(tmp_path, bundle, json_bytes, markdown_bytes)
    report = verify_audit_bundle_file(bundle_path, artifact_root=root)
    assert report.verified is True

    # Tamper artifact and update the bundle's artifact record to simulate a forged bundle.
    tampered_json = json_bytes.replace(
        b"Coolant flow prevents thermal runaway",
        b"Coolant flow prevents thermal runawayX",
    )
    (root / "report.json").write_bytes(tampered_json)
    forged = bundle.model_copy(deep=True)
    for artifact in forged.artifacts:
        if artifact.role == "local_report_json":
            artifact.sha256 = hashlib.sha256(tampered_json).hexdigest()
            artifact.bytes = len(tampered_json)
    report = verify_audit_bundle(_rehash(forged), artifact_root=root)
    assert report.verified is False
    assert "evidence_digest_mismatch" in report.error_codes

    bad_config = bundle.model_copy(deep=True)
    bad_config.config.config_hash = "0" * 64
    report = verify_audit_bundle(_rehash(bad_config), artifact_root=root)
    assert "config_hash_mismatch" in report.error_codes


def test_evidence_refs_are_stable_and_quote_hashed() -> None:
    refs = extract_pipeline_evidence(_pipeline_dossier())
    assert refs == extract_pipeline_evidence(_pipeline_dossier())
    quote_refs = [ref for ref in refs if ref.kind == "chain_quote"]
    assert all(
        ref.quote_sha256 == hashlib.sha256(ref_quote.encode()).hexdigest()
        for ref, ref_quote in zip(
            quote_refs,
            [
                "Bridge Molecule reduces blood viscosity",
                "Bridge Molecule is elevated in Raynaud disease",
            ],
            strict=True,
        )
    )
    local_refs = extract_local_evidence(_local_report())
    assert local_refs == extract_local_evidence(_local_report())
    assert all(
        ref.quote_sha256 is not None for ref in local_refs if ref.kind != "bridge_path_support"
    )
