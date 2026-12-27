"""Read-only loading and comparison of pipeline runs and local reports."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sqlalchemy.engine import Engine

from synapse.core.audit import (
    extract_local_evidence,
    extract_pipeline_evidence,
    sanitize_config,
    sha256_file,
    sha256_json,
)
from synapse.core.communities import Community
from synapse.core.diff import (
    CanonicalSnapshot,
    DiffError,
    DiffQuery,
    DiffReport,
    diff_snapshots,
)
from synapse.core.dossier import Dossier
from synapse.core.evidence import quote_hash
from synapse.core.local_corpus import LocalDiscoveryReport
from synapse.db.base import RunStatus
from synapse.db.engine import session_scope
from synapse.db.models import Paper
from synapse.db.repositories import (
    BridgePathRepository,
    BridgeRepository,
    EntityRepository,
    HypothesisRepository,
    IngestionRepository,
    LocalKnowledgeRepository,
    LocalRunRepository,
    PaperRepository,
    RunRepository,
)
from synapse.domains.base import StoredClaim


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _string_list(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple, set, frozenset)):
        return []
    return sorted(str(item) for item in values if item is not None and str(item))


def _claim_evidence_mapping(claim: StoredClaim) -> dict[str, Any]:
    evidence: dict[str, Any] = {}
    for index, span in enumerate(claim.evidence):
        key = f"{span.chunk_index}:{span.quote_hash or quote_hash(span.quote)[:16]}:{index}"
        evidence[key] = {
            "document_id": span.document_id or claim.document_id,
            "chunk_index": span.chunk_index,
            "section_index": span.section_index,
            "page": span.page,
            "quote": span.quote,
            "quote_sha256": span.quote_hash or quote_hash(span.quote),
            "start_char": span.start_char,
            "end_char": span.end_char,
            "document_start_offset": span.document_start_offset,
            "document_end_offset": span.document_end_offset,
            "verification_method": span.verification_method,
            "verified": span.verified,
        }
    if not evidence:
        evidence["primary"] = {
            "document_id": claim.document_id,
            "chunk_index": claim.chunk_index,
            "quote": claim.evidence_quote,
            "quote_sha256": quote_hash(claim.evidence_quote),
        }
    return evidence


def _claim_payload(claim: StoredClaim) -> dict[str, Any]:
    claim_key = (
        claim.claim_key or f"{claim.subject_normalized}|{claim.predicate}|{claim.object_normalized}"
    )
    return {
        "document_id": claim.document_id,
        "claim_key": claim_key,
        "subject": claim.subject,
        "predicate": claim.predicate,
        "object": claim.object,
        "subject_normalized": claim.subject_normalized,
        "object_normalized": claim.object_normalized,
        "subject_canonical": claim.subject_canonical or claim.subject_normalized,
        "object_canonical": claim.object_canonical or claim.object_normalized,
        "polarity": claim.polarity,
        "qualifiers": list(claim.qualifiers or []),
        "confidence": float(claim.confidence),
        "chunk_index": claim.chunk_index,
        "evidence": _claim_evidence_mapping(claim),
    }


def _evidence_refs_mapping(refs: Sequence[Any]) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    for ref in refs:
        key = f"{ref.kind}:{ref.locator}"
        mapping[key] = {
            "kind": ref.kind,
            "locator": ref.locator,
            "source": ref.source,
            "quote_sha256": ref.quote_sha256,
            "verified": ref.verified,
            "detail": dict(ref.detail),
        }
    return mapping


def _sanitized_diff_config(config: Mapping[str, Any]) -> dict[str, Any]:
    sanitized = sanitize_config(copy.deepcopy(dict(config)))
    if not isinstance(sanitized, Mapping):
        return {}
    result = copy.deepcopy(dict(sanitized))
    llm = result.get("llm")
    if isinstance(llm, dict):
        for key in ("max_calls", "max_tokens", "max_cost_usd"):
            llm.pop(key, None)
    return result


def _artifact_entry(
    path: Path | None, *, expected_sha256: str | None = None
) -> dict[str, Any] | None:
    if path is not None and path.is_file():
        return {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    if expected_sha256:
        return {"sha256": expected_sha256, "bytes": None}
    return None


def _pipeline_artifacts(run: Any, manifest: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    artifacts: dict[str, Any] = {}
    warnings: list[str] = []
    dossier_manifest = _as_mapping(manifest.get("dossier"))
    manifest_artifacts = _as_mapping(dossier_manifest.get("artifacts"))
    json_path_raw = manifest_artifacts.get("json_path")
    markdown_path_raw = manifest_artifacts.get("markdown_path")
    json_expected = manifest_artifacts.get("json_sha256")
    markdown_expected = manifest_artifacts.get("markdown_sha256")
    json_entry = _artifact_entry(
        Path(str(json_path_raw)) if json_path_raw else None,
        expected_sha256=str(json_expected) if json_expected else None,
    )
    markdown_entry = _artifact_entry(
        Path(str(markdown_path_raw)) if markdown_path_raw else None,
        expected_sha256=str(markdown_expected) if markdown_expected else None,
    )
    if json_entry is not None:
        artifacts["dossier_json"] = json_entry
    if markdown_entry is not None:
        artifacts["dossier_markdown"] = markdown_entry
    if not artifacts:
        warnings.append("pipeline artifact checksums unavailable")
    audit_path = getattr(run, "audit_bundle_path", None)
    audit_hash = getattr(run, "audit_bundle_hash", None)
    audit_entry = _artifact_entry(
        Path(str(audit_path)) if audit_path else None,
        expected_sha256=str(audit_hash) if audit_hash else None,
    )
    if audit_entry is not None:
        artifacts["audit_bundle_json"] = audit_entry
    return artifacts, warnings


def _pipeline_profile(dossier: Dossier) -> dict[str, Any]:
    provenance = dossier.provenance
    prompt_versions = provenance.prompt_versions.model_dump(mode="json")
    rubrics = provenance.rubrics.model_dump(mode="json")
    models = provenance.models.model_dump(mode="json")
    return {
        "pipeline_version": dossier.pipeline_version,
        "domain_profile": provenance.domain_profile,
        "domain_profile_version": provenance.domain_profile_version,
        "concept_schema": provenance.concept_schema,
        "claim_schema": provenance.claim_schema,
        "validation_template": provenance.validation_template,
        "scoring_profile_hash": provenance.scoring_profile_hash,
        "scoring_thresholds": {
            str(key): float(value) for key, value in sorted(provenance.scoring_thresholds.items())
        },
        "models": {str(key): str(value) for key, value in sorted(models.items())},
        "prompt_versions": {str(key): str(value) for key, value in sorted(prompt_versions.items())},
        "rubrics": {str(key): str(value) for key, value in sorted(rubrics.items())},
        "code_versions": {
            "scoring": str(rubrics.get("bridge_scoring", "")),
            "synthesis_prompt": str(prompt_versions.get("synthesis", "")),
            "critic_prompt": str(prompt_versions.get("critic", "")),
            "protocol_prompt": str(prompt_versions.get("protocol", "")),
            "confidence_rubric": str(rubrics.get("confidence", "")),
            "novelty_rubric": str(rubrics.get("novelty", "")),
        },
    }


def _pipeline_scores(dossier: Dossier) -> dict[str, Any]:
    confidence = dossier.scores.confidence
    novelty = dossier.scores.novelty

    def _components(bound: Any) -> dict[str, Any]:
        return {
            component.name: {
                "value": component.value,
                "weight": component.weight,
                "contribution": component.contribution,
                "inputs": dict(component.inputs),
                "explanation": component.explanation,
            }
            for component in bound.components
        }

    return {
        "confidence": {
            "score": confidence.score,
            "rubric_version": confidence.rubric_version,
            "components": _components(confidence),
        },
        "novelty": {
            "score": novelty.score,
            "status": novelty.status.value,
            "rubric_version": novelty.rubric_version,
            "thresholds": {
                str(key): float(value) for key, value in sorted(novelty.thresholds.items())
            },
            "components": _components(novelty),
        },
    }


def _canonical_papers(
    run_papers: Sequence[Any],
    papers: Sequence[Paper],
) -> dict[str, Any]:
    papers_by_id = {paper.id: paper for paper in papers}
    mapped: dict[str, Any] = {}
    for row in sorted(run_papers, key=lambda item: (item.side.value, item.paper_id)):
        paper = papers_by_id.get(row.paper_id)
        if paper is None:
            continue
        external_id = (paper.pmid or paper.source_id).strip()
        key = f"{row.side.value}:{external_id}"
        mapped[key] = {
            "side": row.side.value,
            "pmid": paper.pmid,
            "source_id": paper.source_id,
            "title": paper.title,
            "doi": paper.doi,
            "journal": paper.journal,
            "year": paper.pub_year,
            "content_hash": paper.content_hash,
        }
    return mapped


def _canonical_claims(
    claims: Sequence[StoredClaim],
    paper_key_by_id: Mapping[int, str],
) -> dict[str, Any]:
    mapped: dict[str, Any] = {}
    for claim in sorted(
        claims,
        key=lambda item: (
            paper_key_by_id.get(item.document_id, str(item.document_id)),
            item.claim_key,
            item.chunk_index,
            item.subject,
            item.predicate,
            item.object,
        ),
    ):
        payload = _claim_payload(claim)
        paper_key = paper_key_by_id.get(claim.document_id, f"paper:{claim.document_id}")
        payload["document_id"] = paper_key
        claim_key = payload["claim_key"]
        mapped[f"{paper_key}:{claim_key}:{claim.chunk_index}"] = payload
    return mapped


def _canonical_verification(dossier: Dossier) -> dict[str, Any]:
    verification = dossier.provenance.verification
    mapped: dict[str, Any] = {}
    for name in ("synthesis", "critic", "protocol"):
        report = getattr(verification, name)
        mapped[name] = {
            "passed": report.passed,
            "checked_pmids": sorted(report.checked_pmids),
            "errors": sorted(
                (
                    {
                        "code": error.code,
                        "message": error.message,
                        "step": error.step,
                        "pmid": error.pmid,
                    }
                    for error in report.errors
                ),
                key=lambda item: (
                    str(item["code"]),
                    item["step"] if item["step"] is not None else -1,
                    str(item["pmid"] or ""),
                    str(item["message"]),
                ),
            ),
        }
    return mapped


def _canonical_pipeline_hypothesis(dossier: Dossier) -> dict[str, Any]:
    hypothesis = dossier.hypothesis
    chain: dict[str, Any] = {}
    for step in sorted(hypothesis.chain, key=lambda item: item.step):
        chain[str(step.step)] = {
            "role": step.role,
            "from_entity": step.from_entity,
            "to_entity": step.to_entity,
            "direction": step.direction,
            "mechanism": step.mechanism,
            "pmids": sorted(step.pmids),
            "confidence": step.confidence,
            "confidence_rationale": step.confidence_rationale,
        }
    return {
        "statement": hypothesis.statement,
        "rationale": hypothesis.rationale,
        "assumptions": list(hypothesis.assumptions),
        "limitations": list(hypothesis.limitations),
        "chain": chain,
    }


def _canonical_protocol(dossier: Dossier) -> dict[str, Any]:
    protocol = dossier.experimental_protocol

    def _linked_item(item: Any) -> dict[str, Any]:
        payload = item.model_dump(mode="json", exclude={"linked_steps", "pmids"})
        payload["linked_steps"] = sorted(int(step) for step in item.linked_steps)
        payload["pmids"] = sorted(str(pmid) for pmid in item.pmids)
        return dict(payload)

    return {
        "objective": protocol.objective,
        "models": {item.name: _linked_item(item) for item in protocol.models},
        "cell_lines": {item.name: _linked_item(item) for item in protocol.cell_lines},
        "doses": {
            f"{item.context}:{item.agent}:{item.dose}": _linked_item(item)
            for item in protocol.doses
        },
        "controls": {item.name: _linked_item(item) for item in protocol.controls},
        "readouts": {item.name: _linked_item(item) for item in protocol.readouts},
        "falsification_criteria": {
            item.criterion: _linked_item(item) for item in protocol.falsification_criteria
        },
        "timeline": list(protocol.timeline),
        "limitations": list(protocol.limitations),
    }


def _canonical_communities(raw_communities: Any) -> dict[str, Any]:
    mapped: dict[str, Any] = {}
    if not isinstance(raw_communities, list):
        return mapped
    for item in raw_communities:
        if not isinstance(item, Mapping):
            continue
        community: Community | None
        try:
            community = Community.model_validate(dict(item))
        except Exception:
            community = None
        if community is not None:
            mapped[community.id] = {
                "label": community.label,
                "members": sorted(community.members),
            }
    return mapped


def build_pipeline_snapshot(engine: Engine, run_id: str) -> CanonicalSnapshot:
    """Build a volatile-free canonical snapshot for one completed pipeline run."""
    with session_scope(engine) as session:
        run = RunRepository(session).get(run_id)
        if run is None:
            raise DiffError(f"run not found: {run_id}", code="run_not_found")
        if run.status is not RunStatus.COMPLETED:
            raise DiffError(
                f"run {run_id} is not completed (status={run.status.value})",
                code="subject_not_completed",
            )
        hypotheses = HypothesisRepository(session).list_for_run(run_id)
        if not hypotheses or not isinstance(hypotheses[-1].dossier, dict):
            raise DiffError(f"run {run_id} has no validated dossier", code="dossier_invalid")
        try:
            dossier = Dossier.model_validate(hypotheses[-1].dossier)
        except Exception as exc:
            raise DiffError(
                f"run {run_id} dossier could not be validated: {exc}",
                code="dossier_invalid",
            ) from exc
        manifest = dict(run.manifest or {})
        config_snapshot = dict(run.config_snapshot or {})
        config_raw = config_snapshot.get("config")
        config_payload = dict(config_raw) if isinstance(config_raw, Mapping) else config_snapshot
        config_section = _sanitized_diff_config(config_payload)
        config_hash = run.config_hash or config_snapshot.get("config_hash")
        if config_hash is None:
            config_hash = _as_mapping(manifest.get("pipeline")).get("config_hash")
        run_repo = RunRepository(session)
        run_paper_rows = run_repo.get_papers(run_id)
        paper_ids = sorted({row.paper_id for row in run_paper_rows})
        papers = PaperRepository(session).get_many(paper_ids)
        paper_keys_by_id = {
            paper.id: f"{(paper.pmid or paper.source_id).strip()}" for paper in papers
        }
        claims = LocalKnowledgeRepository(session).get_claims(paper_ids) if paper_ids else []
        bridge_rows = BridgeRepository(session).list_ranked(run_id)
        entity_repo = EntityRepository(session)
        bridges: dict[str, Any] = {}
        for row in bridge_rows:
            entity = entity_repo.get(row.entity_id)
            details = dict(row.details or {})
            bridges[row.entity_id] = {
                "rank": int(row.rank),
                "score": float(row.score),
                "paper_count_a": int(row.paper_count_a),
                "paper_count_c": int(row.paper_count_c),
                "novelty_flag": bool(row.novelty_flag),
                "name": entity.name if entity is not None else row.entity_id,
                "entity_type": (
                    entity.entity_type.value
                    if entity is not None
                    else str(details.get("entity_type") or "OTHER")
                ),
                "details": {
                    "freq_a": details.get("freq_a"),
                    "freq_c": details.get("freq_c"),
                    "pmi_a": details.get("pmi_a"),
                    "pmi_c": details.get("pmi_c"),
                    "centrality": details.get("centrality"),
                    "ubiquity": details.get("ubiquity"),
                    "specificity_penalty": details.get("specificity_penalty"),
                    "global_df": details.get("global_df"),
                    "background_papers": details.get("background_papers"),
                    "mention_count_a": details.get("mention_count_a"),
                    "mention_count_c": details.get("mention_count_c"),
                    "pmids_a": _string_list(details.get("pmids_a")),
                    "pmids_c": _string_list(details.get("pmids_c")),
                    "scoring_version": details.get("scoring_version"),
                },
            }
        paths = BridgePathRepository(session).get_paths(run_id, limit=None)
        paths_section = {
            path.path_hash: path.model_dump(mode="json")
            for path in sorted(paths, key=lambda item: (item.rank, item.path_hash))
        }
        corpus_manifest = _as_mapping(manifest.get("corpus"))
        query_corpus = _as_mapping(
            _as_mapping(dossier.model_dump(mode="json").get("query")).get("corpus")
        )
        corpus_hash = corpus_manifest.get("corpus_hash") or query_corpus.get("corpus_hash")
        scope_key = corpus_manifest.get("scope_key") or query_corpus.get("scope_key")
        artifacts, artifact_warnings = _pipeline_artifacts(run, manifest)
        bridge_scoring = _as_mapping(manifest.get("bridge_scoring"))
        bridge_paths_manifest = _as_mapping(bridge_scoring.get("bridge_paths"))

    citations = {
        citation.pmid: {
            "pmid": citation.pmid,
            "title": citation.title,
            "authors": list(citation.authors),
            "journal": citation.journal,
            "year": citation.pub_year,
            "doi": citation.doi,
            "side": citation.side,
            "used_in": sorted(citation.used_in),
        }
        for citation in dossier.citations
    }
    evidence_refs = extract_pipeline_evidence(dossier.model_dump(mode="json"))
    sections: dict[str, Any] = {
        "config": config_section,
        "profile": _pipeline_profile(dossier),
        "corpus": {
            "scope_key": str(scope_key) if scope_key else None,
            "corpus_hash": str(corpus_hash) if corpus_hash else None,
        },
        "papers": _canonical_papers(run_paper_rows, papers),
        "claims": _canonical_claims(claims, paper_keys_by_id),
        "citations": citations,
        "evidence": {
            "refs": _evidence_refs_mapping(evidence_refs),
        },
        "scores": _pipeline_scores(dossier),
        "bridges": bridges,
        "bridge_paths": paths_section,
        "communities": _canonical_communities(bridge_paths_manifest.get("communities")),
        "verification": _canonical_verification(dossier),
        "hypotheses": _canonical_pipeline_hypothesis(dossier),
        "protocol": _canonical_protocol(dossier),
        "warnings": {"items": sorted(dossier.warnings)},
    }
    return CanonicalSnapshot(
        subject_kind="pipeline_run",
        subject_id=run_id,
        label=f"{run.entity_a_text} → {run.entity_c_text}",
        status=run.status.value,
        config_fingerprint=str(config_hash) if config_hash else None,
        corpus_hash=str(corpus_hash) if corpus_hash else None,
        sections=sections,
        artifacts=artifacts,
        warnings=artifact_warnings,
    )


def _local_artifacts(run: Any) -> tuple[dict[str, Any], list[str]]:
    artifacts: dict[str, Any] = {}
    warnings: list[str] = []
    json_path = getattr(run, "report_json_path", None)
    markdown_path = getattr(run, "report_markdown_path", None)
    json_entry = _artifact_entry(Path(str(json_path)) if json_path else None)
    markdown_entry = _artifact_entry(Path(str(markdown_path)) if markdown_path else None)
    if json_entry is not None:
        artifacts["local_report_json"] = json_entry
    if markdown_entry is not None:
        artifacts["local_report_markdown"] = markdown_entry
    if not artifacts:
        warnings.append("local report artifact checksums unavailable")
    audit_path = getattr(run, "audit_bundle_path", None)
    audit_hash = getattr(run, "audit_bundle_hash", None)
    audit_entry = _artifact_entry(
        Path(str(audit_path)) if audit_path else None,
        expected_sha256=str(audit_hash) if audit_hash else None,
    )
    if audit_entry is not None:
        artifacts["audit_bundle_json"] = audit_entry
    return artifacts, warnings


def _canonical_local_documents(
    document_ids: Sequence[int],
    paper_by_id: Mapping[int, Paper],
    job_by_id: Mapping[int, Any],
) -> tuple[dict[str, Any], str]:
    documents: dict[str, Any] = {}
    hashes: list[list[str]] = []
    for document_id in sorted(set(document_ids)):
        paper = paper_by_id.get(document_id)
        job = job_by_id.get(document_id)
        content_hash = (
            job.content_sha256
            if job is not None
            else (paper.content_hash if paper is not None else "")
        )
        key = f"document:{document_id}"
        documents[key] = {
            "document_id": document_id,
            "filename": job.filename if job is not None else None,
            "media_type": job.media_type if job is not None else None,
            "byte_size": job.byte_size if job is not None else None,
            "title": paper.title if paper is not None else None,
            "doi": paper.doi if paper is not None else None,
            "year": paper.pub_year if paper is not None else None,
            "content_hash": content_hash,
        }
        hashes.append([key, content_hash])
    corpus_hash = sha256_json(sorted(hashes))
    return documents, corpus_hash


def _local_bridges(report: LocalDiscoveryReport) -> dict[str, Any]:
    bridges: dict[str, Any] = {}
    for bridge in report.bridges:
        supporting_claims: dict[str, Any] = {}
        for index, claim in enumerate(bridge.supporting_claims):
            key = (
                f"{claim.document_id}:{claim.chunk_index}:"
                f"{quote_hash(claim.evidence_quote)[:16]}:{index}"
            )
            supporting_claims[key] = {
                "document_id": claim.document_id,
                "subject": claim.subject,
                "predicate": claim.predicate,
                "object": claim.object,
                "confidence": claim.confidence,
                "chunk_index": claim.chunk_index,
                "evidence_quote": claim.evidence_quote,
                "evidence_quote_sha256": quote_hash(claim.evidence_quote),
                "polarity": claim.polarity,
                "qualifiers": list(claim.qualifiers),
                "evidence": {
                    f"{span.chunk_index}:{span.quote_hash or quote_hash(span.quote)[:16]}": {
                        "quote": span.quote,
                        "quote_sha256": span.quote_hash or quote_hash(span.quote),
                        "chunk_index": span.chunk_index,
                        "section_index": span.section_index,
                        "page": span.page,
                        "verified": span.verified,
                        "verification_method": span.verification_method,
                    }
                    for span in claim.evidence
                },
            }
        bridges[bridge.normalized_name] = {
            "concept": bridge.concept,
            "normalized_name": bridge.normalized_name,
            "concept_type": bridge.concept_type,
            "score": bridge.score,
            "document_count": bridge.document_count,
            "document_ids": sorted(bridge.document_ids),
            "mention_count": bridge.mention_count,
            "claim_count": bridge.claim_count,
            "supporting_claims": supporting_claims,
        }
    return bridges


def _local_patterns(report: LocalDiscoveryReport) -> dict[str, Any]:
    patterns: dict[str, Any] = {}
    for pattern in report.patterns:
        evidence: dict[str, Any] = {}
        for index, item in enumerate(pattern.evidence):
            key = (
                f"{item.document_id}:{item.chunk_index}:{item.role}:"
                f"{quote_hash(item.quote)[:16]}:{index}"
            )
            evidence[key] = {
                "document_id": item.document_id,
                "chunk_index": item.chunk_index,
                "quote": item.quote,
                "quote_sha256": quote_hash(item.quote),
                "role": item.role,
                "claim_key": item.claim_key,
                "subject": item.subject,
                "predicate": item.predicate,
                "object": item.object,
                "claim_polarity": item.claim_polarity,
                "relation_polarity": item.relation_polarity,
                "effective_polarity": item.effective_polarity,
                "confidence": item.confidence,
            }
        patterns[pattern.pattern_id] = {
            "pattern_id": pattern.pattern_id,
            "kind": pattern.kind,
            "title": pattern.title,
            "summary": pattern.summary,
            "score": pattern.score,
            "confidence": pattern.confidence,
            "subject": pattern.subject,
            "object": pattern.object,
            "relation": pattern.relation,
            "concepts": list(pattern.concepts),
            "document_ids": sorted(pattern.document_ids),
            "claim_keys": sorted(pattern.claim_keys),
            "evidence": evidence,
            "metadata": dict(pattern.metadata),
        }
    return patterns


def _local_bridge_paths(report: LocalDiscoveryReport) -> dict[str, Any]:
    paths: dict[str, Any] = {}
    for path in report.bridge_paths:
        payload = path.model_dump(mode="json")
        for field_name in (
            "supporting_pmids",
            "supporting_documents",
            "supporting_claims",
            "supporting_evidence",
            "source_anchors",
            "target_anchors",
        ):
            payload[field_name] = sorted(payload.get(field_name) or [])
        paths[path.path_hash] = payload
    return paths


def _local_graph(report: LocalDiscoveryReport) -> dict[str, Any]:
    evidence_chunks: dict[str, Any] = {}
    for chunk in report.evidence_chunks:
        key = f"{chunk.document_id}:{chunk.chunk_index}"
        evidence_chunks[key] = {
            "document_id": chunk.document_id,
            "document_title": chunk.document_title,
            "chunk_index": chunk.chunk_index,
            "page": chunk.page,
            "score": chunk.score,
            "lexical_score": chunk.lexical_score,
            "semantic_score": chunk.semantic_score,
            "embedding_model": chunk.embedding_model,
            "text_sha256": sha256_json(chunk.text),
        }
    semantic_edges: dict[str, Any] = {}
    for edge in report.semantic_edges:
        key = f"{edge.source_kind}:{edge.source_id}:{edge.target_kind}:{edge.target_id}"
        semantic_edges[key] = edge.model_dump(mode="json")
    return {
        "summary": report.graph.model_dump(mode="json"),
        "relevant_concepts": list(report.relevant_concepts),
        "evidence_chunks": evidence_chunks,
        "semantic_edges": semantic_edges,
    }


def _local_hypotheses_and_plans(
    report: LocalDiscoveryReport,
) -> tuple[dict[str, Any], dict[str, Any]]:
    hypotheses: dict[str, Any] = {}
    plans: dict[str, Any] = {}
    for index, hypothesis in enumerate(report.hypotheses, start=1):
        hypotheses[str(index)] = {
            "statement": hypothesis.statement,
            "mechanism_chain": list(hypothesis.mechanism_chain),
            "rationale": hypothesis.rationale,
            "confidence": hypothesis.confidence,
            "assumptions": list(hypothesis.assumptions),
            "limitations": list(hypothesis.limitations),
            "validation_plan": list(hypothesis.validation_plan),
        }
        plan = hypothesis.structured_plan
        if plan is not None:
            sections: dict[str, Any] = {}
            for section in plan.sections:
                items: dict[str, Any] = {}
                for item in section.items:
                    evidence: dict[str, Any] = {}
                    for evidence_index, reference in enumerate(item.evidence):
                        key = (
                            f"{reference.pmid}:{reference.document_id}:"
                            f"{reference.chunk_index}:"
                            f"{quote_hash(reference.quote or '')[:16]}:"
                            f"{evidence_index}"
                        )
                        evidence[key] = reference.model_dump(mode="json")
                    items[item.title] = {
                        "title": item.title,
                        "description": item.description,
                        "linked_steps": sorted(item.linked_steps),
                        "pmids": sorted(item.pmids),
                        "evidence": evidence,
                    }
                sections[section.name] = {
                    "name": section.name,
                    "title": section.title,
                    "items": items,
                }
            plans[f"hypothesis:{index}"] = {
                "objective": plan.objective,
                "sections": sections,
            }
    return hypotheses, plans


def build_local_snapshot(engine: Engine, run_id: str) -> CanonicalSnapshot:
    """Build a volatile-free canonical snapshot for one completed local run."""
    with session_scope(engine) as session:
        run = LocalRunRepository(session).get(run_id)
        if run is None:
            raise DiffError(f"local run not found: {run_id}", code="run_not_found")
        if run.status != "completed":
            raise DiffError(
                f"local run {run_id} is not completed (status={run.status})",
                code="subject_not_completed",
            )
        if not isinstance(run.report, Mapping):
            raise DiffError(f"local run {run_id} has no verified report", code="report_invalid")
        try:
            report = LocalDiscoveryReport.model_validate(run.report)
        except Exception as exc:
            raise DiffError(
                f"local run {run_id} report could not be validated: {exc}",
                code="report_invalid",
            ) from exc
        document_ids = sorted({int(item) for item in report.document_ids})
        papers = PaperRepository(session).get_many(document_ids)
        paper_by_id = {paper.id: paper for paper in papers}
        ingestion_repo = IngestionRepository(session)
        jobs_by_id = {
            document_id: ingestion_repo.get_completed_by_document_id(document_id)
            for document_id in document_ids
        }
        claims = LocalKnowledgeRepository(session).get_claims(document_ids) if document_ids else []
        query = run.query
        artifacts, artifact_warnings = _local_artifacts(run)

    documents, corpus_hash = _canonical_local_documents(document_ids, paper_by_id, jobs_by_id)
    claims_section = _canonical_claims(
        claims, {document_id: f"document:{document_id}" for document_id in document_ids}
    )
    config_section = {"query": query}
    profile_section = {
        "domain_profile": report.domain_profile,
        "domain_profile_version": report.domain_profile_version,
        "validation_template": report.validation_template,
        "scoring_profile_hash": report.scoring_profile_hash,
        "graph_version": report.graph_version,
        "pattern_version": report.pattern_version,
        "validation_plan_version": report.validation_plan_version,
    }
    config_fingerprint = sha256_json({"config": config_section, "profile": profile_section})
    hypotheses, plans = _local_hypotheses_and_plans(report)
    evidence_refs = extract_local_evidence(report.model_dump(mode="json"))
    sections: dict[str, Any] = {
        "config": config_section,
        "profile": profile_section,
        "corpus": {
            "scope_key": f"local-documents:{corpus_hash[:16]}",
            "corpus_hash": corpus_hash,
        },
        "documents": documents,
        "claims": claims_section,
        "evidence": {
            "refs": _evidence_refs_mapping(evidence_refs),
        },
        "graph": _local_graph(report),
        "bridges": _local_bridges(report),
        "bridge_paths": _local_bridge_paths(report),
        "communities": {
            community.id: {
                "label": community.label,
                "members": sorted(community.members),
            }
            for community in report.communities
        },
        "patterns": _local_patterns(report),
        "hypotheses": hypotheses,
        "plans": plans,
        "summary": {"text": report.summary},
        "warnings": {"items": sorted(report.warnings)},
    }
    return CanonicalSnapshot(
        subject_kind="local_run",
        subject_id=run_id,
        label=query,
        status=run.status,
        config_fingerprint=config_fingerprint,
        corpus_hash=corpus_hash,
        sections=sections,
        artifacts=artifacts,
        warnings=artifact_warnings,
    )


def build_pipeline_run_diff(
    engine: Engine,
    left_run_id: str,
    right_run_id: str,
    query: DiffQuery | None = None,
) -> DiffReport:
    """Diff two completed pipeline runs."""
    left = build_pipeline_snapshot(engine, left_run_id)
    right = build_pipeline_snapshot(engine, right_run_id)
    return diff_snapshots(left, right, query)


def build_local_run_diff(
    engine: Engine,
    left_run_id: str,
    right_run_id: str,
    query: DiffQuery | None = None,
) -> DiffReport:
    """Diff two completed local corpus discovery runs."""
    left = build_local_snapshot(engine, left_run_id)
    right = build_local_snapshot(engine, right_run_id)
    return diff_snapshots(left, right, query)
