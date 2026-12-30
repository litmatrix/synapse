"""Canonical, checksummed audit bundles and deterministic verification."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.engine import Engine

from synapse import __version__
from synapse.config import IngestionSettings, Settings
from synapse.core.evidence import quote_hash
from synapse.db.base import RunPaperSide, RunStatus
from synapse.db.engine import session_scope
from synapse.db.repositories import (
    IngestionRepository,
    LLMCallRepository,
    LocalRunRepository,
    PaperRepository,
    RunRepository,
)

AUDIT_BUNDLE_SCHEMA_VERSION: Literal["audit-bundle-v1"] = "audit-bundle-v1"
AUDIT_BUNDLE_FILENAME = "audit_bundle.json"
LOCAL_PIPELINE_VERSION = "local-corpus-v1"
REDACTED_VALUE = "<redacted>"

_SECRET_KEY_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "token",
        "access_token",
        "refresh_token",
        "auth_token",
        "secret",
        "client_secret",
        "password",
        "passwd",
        "authorization",
        "credential",
        "credentials",
        "private_key",
    }
)
_SECRET_SUFFIXES = ("_api_key", "_secret", "_password", "_passwd", "_token", "_credential")
_VOLATILE_CONFIG_KEYS = frozenset(
    {
        "output_dir",
        "domain_profile_file",
        "upload_dir",
        "report_dir",
        "raw_cache_dir",
        "file_path",
    }
)

_PIPELINE_REQUIRED_ARTIFACTS: dict[str, str] = {
    "dossier_json": "dossier.json",
    "dossier_markdown": "dossier.md",
}
_LOCAL_REQUIRED_ARTIFACTS: dict[str, str] = {
    "local_report_json": "report.json",
    "local_report_markdown": "report.md",
}


class AuditBundleError(Exception):
    """Audit bundle build, export, or write failure."""

    def __init__(self, message: str, *, code: str = "audit_bundle_error") -> None:
        super().__init__(message)
        self.code = code


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AuditSubject(_StrictModel):
    kind: Literal["pipeline_run", "local_run"]
    id: str = Field(min_length=1)
    status: str = "completed"
    created_at: str = Field(min_length=1)
    finished_at: str = Field(min_length=1)


class AuditProvenance(_StrictModel):
    package_version: str
    pipeline_version: str
    domain_profile: str
    domain_profile_version: str
    domain_profile_hash: str
    concept_schema: str = ""
    claim_schema: str = ""
    validation_template: str = ""
    scoring_profile_hash: str = ""
    code_versions: dict[str, str] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    rubrics: dict[str, str] = Field(default_factory=dict)
    llm_usage: dict[str, Any] = Field(default_factory=dict)


class AuditConfig(_StrictModel):
    config_hash: str
    hash_source: Literal["pipeline_run_fingerprint", "canonical_sanitized_config"]
    sanitized_config: dict[str, Any] = Field(default_factory=dict)


class AuditInputRef(_StrictModel):
    kind: Literal["paper", "document"]
    id: str = Field(min_length=1)
    side: str | None = None
    title: str = ""
    content_hash: str
    source_id: str | None = None
    filename: str | None = None


class AuditInputs(_StrictModel):
    scope_key: str
    query: str | None = None
    corpus_hash: str | None = None
    items: list[AuditInputRef] = Field(default_factory=list)
    source_hashes: dict[str, str] = Field(default_factory=dict)


class AuditSummary(_StrictModel):
    counts: dict[str, int] = Field(default_factory=dict)
    scores: dict[str, Any] = Field(default_factory=dict)
    graph: dict[str, Any] = Field(default_factory=dict)
    pattern_counts: dict[str, int] = Field(default_factory=dict)
    validation: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class AuditArtifact(_StrictModel):
    role: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    sha256: str = Field(min_length=64, max_length=64)
    bytes: int = Field(ge=0)


class AuditEvidenceRef(_StrictModel):
    kind: str = Field(min_length=1)
    locator: str = Field(min_length=1)
    source: str = Field(min_length=1)
    quote_sha256: str | None = None
    verified: bool = True
    detail: dict[str, Any] = Field(default_factory=dict)


class AuditEvidence(_StrictModel):
    count: int = Field(ge=0)
    by_kind: dict[str, int] = Field(default_factory=dict)
    digest: str = Field(min_length=1)
    refs: list[AuditEvidenceRef] = Field(default_factory=list)


class AuditBundle(_StrictModel):
    schema_version: Literal["audit-bundle-v1"] = AUDIT_BUNDLE_SCHEMA_VERSION
    subject: AuditSubject
    provenance: AuditProvenance
    config: AuditConfig
    inputs: AuditInputs
    summary: AuditSummary
    artifacts: list[AuditArtifact] = Field(default_factory=list)
    evidence: AuditEvidence
    bundle_hash: str = ""


class AuditCheckError(_StrictModel):
    code: str
    message: str
    location: str | None = None


class AuditVerificationReport(_StrictModel):
    verified: bool
    schema_version: str | None = None
    subject_id: str | None = None
    bundle_hash: str | None = None
    expected_bundle_hash: str | None = None
    checks: list[str] = Field(default_factory=list)
    errors: list[AuditCheckError] = Field(default_factory=list)

    @property
    def error_codes(self) -> list[str]:
        return [error.code for error in self.errors]


def _normalize_json_value(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _normalize_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_normalize_json_value(item) for item in value), key=canonical_json)
    if isinstance(value, Path):
        return value.name
    return value


def canonical_json(value: Any) -> str:
    """Serialize a JSON-compatible value deterministically."""
    return json.dumps(
        _normalize_json_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_text(canonical_json(value))


def _is_secret_key(name: str) -> bool:
    normalized = name.strip().casefold()
    return normalized in _SECRET_KEY_NAMES or normalized.endswith(_SECRET_SUFFIXES)


def _is_volatile_key(name: str) -> bool:
    normalized = name.strip().casefold()
    return normalized in _VOLATILE_CONFIG_KEYS or normalized.endswith("_dir")


def sanitize_config(value: Any) -> Any:
    """Drop volatile machine paths and redact secret-like fields recursively."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            if _is_volatile_key(key):
                continue
            if _is_secret_key(key):
                sanitized[key] = REDACTED_VALUE
                continue
            sanitized[key] = sanitize_config(item)
        return sanitized
    if isinstance(value, (list, tuple)):
        return [sanitize_config(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((sanitize_config(item) for item in value), key=canonical_json)
    if isinstance(value, Path):
        return value.name
    return value


def profile_provenance_hash(
    *,
    name: str,
    version: str,
    concept_schema: str,
    claim_schema: str,
    validation_template: str,
    scoring_profile_hash: str,
) -> str:
    return sha256_json(
        {
            "name": name,
            "version": version,
            "concept_schema": concept_schema,
            "claim_schema": claim_schema,
            "validation_template": validation_template,
            "scoring_profile_hash": scoring_profile_hash,
        }
    )


def artifact_from_bytes(role: str, filename: str, data: bytes) -> AuditArtifact:
    return AuditArtifact(
        role=role,
        filename=filename,
        sha256=sha256_bytes(data),
        bytes=len(data),
    )


def compute_bundle_hash(bundle: AuditBundle | Mapping[str, Any]) -> str:
    if isinstance(bundle, AuditBundle):
        payload = bundle.model_dump(mode="json", exclude={"bundle_hash"})
    else:
        payload = {key: value for key, value in bundle.items() if key != "bundle_hash"}
    return sha256_json(payload)


def bundle_to_json(bundle: AuditBundle) -> str:
    return (
        json.dumps(
            bundle.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )


def write_audit_bundle(path: Path, bundle: AuditBundle) -> Path:
    """Atomically write a bundle as canonical pretty-printed JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    try:
        temp_path.write_text(bundle_to_json(bundle), encoding="utf-8")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return path


def load_audit_bundle(path: Path) -> AuditBundle:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditBundleError(f"invalid audit bundle file: {exc}") from exc
    try:
        return AuditBundle.model_validate(raw)
    except ValidationError as exc:
        raise AuditBundleError(f"invalid audit bundle schema: {exc}") from exc


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _string_dict(value: Any) -> dict[str, str]:
    mapping = _mapping(value)
    return {str(key): str(item) for key, item in mapping.items() if item is not None}


def _sorted_refs(refs: Sequence[AuditEvidenceRef]) -> list[AuditEvidenceRef]:
    return sorted(
        refs,
        key=lambda ref: (
            ref.kind,
            ref.locator,
            ref.source,
            ref.quote_sha256 or "",
            canonical_json(ref.detail),
        ),
    )


def build_evidence_record(refs: Sequence[AuditEvidenceRef]) -> AuditEvidence:
    ordered = _sorted_refs(refs)
    by_kind: dict[str, int] = {}
    for ref in ordered:
        by_kind[ref.kind] = by_kind.get(ref.kind, 0) + 1
    digest = sha256_json([ref.model_dump(mode="json") for ref in ordered])
    return AuditEvidence(
        count=len(ordered),
        by_kind=dict(sorted(by_kind.items())),
        digest=digest,
        refs=ordered,
    )


def extract_pipeline_evidence(dossier: Mapping[str, Any]) -> list[AuditEvidenceRef]:
    """Extract deterministic evidence locators and quote hashes from dossier JSON."""
    refs: list[AuditEvidenceRef] = []
    hypothesis = _mapping(dossier.get("hypothesis"))
    for step_index, raw_step in enumerate(_sequence(hypothesis.get("chain"))):
        step = _mapping(raw_step)
        step_number = step.get("step", step_index + 1)
        role = step.get("role")
        for pmid_index, raw_pmid in enumerate(_sequence(step.get("pmids"))):
            pmid = str(raw_pmid)
            if not pmid:
                continue
            refs.append(
                AuditEvidenceRef(
                    kind="chain_pmid",
                    locator=f"hypothesis.chain[{step_index}].pmids[{pmid_index}]",
                    source=f"pmid:{pmid}",
                    detail={"step": step_number, "role": role},
                )
            )
        for quote_index, raw_quote in enumerate(_sequence(step.get("evidence_quotes"))):
            quote_item = _mapping(raw_quote)
            pmid = str(quote_item.get("pmid") or "").strip()
            quote = str(quote_item.get("quote") or "")
            if not pmid or not quote:
                continue
            refs.append(
                AuditEvidenceRef(
                    kind="chain_quote",
                    locator=(f"hypothesis.chain[{step_index}].evidence_quotes[{quote_index}]"),
                    source=f"pmid:{pmid}",
                    quote_sha256=quote_hash(quote),
                    detail={"step": step_number, "role": role},
                )
            )

    protocol = _mapping(dossier.get("experimental_protocol"))
    protocol_sections = (
        "models",
        "cell_lines",
        "doses",
        "controls",
        "readouts",
        "falsification_criteria",
    )
    for section in protocol_sections:
        for item_index, raw_item in enumerate(_sequence(protocol.get(section))):
            item = _mapping(raw_item)
            for pmid_index, raw_pmid in enumerate(_sequence(item.get("pmids"))):
                pmid = str(raw_pmid)
                if not pmid:
                    continue
                refs.append(
                    AuditEvidenceRef(
                        kind="protocol_pmid",
                        locator=(
                            f"experimental_protocol.{section}[{item_index}].pmids[{pmid_index}]"
                        ),
                        source=f"pmid:{pmid}",
                    )
                )

    for citation_index, raw_citation in enumerate(_sequence(dossier.get("citations"))):
        citation = _mapping(raw_citation)
        pmid = str(citation.get("pmid") or "").strip()
        if not pmid:
            continue
        refs.append(
            AuditEvidenceRef(
                kind="citation",
                locator=f"citations[{citation_index}]",
                source=f"pmid:{pmid}",
                detail={"side": citation.get("side")},
            )
        )
    return _sorted_refs(refs)


def extract_local_evidence(report: Mapping[str, Any]) -> list[AuditEvidenceRef]:
    """Extract deterministic evidence locators and quote hashes from local report JSON."""
    refs: list[AuditEvidenceRef] = []
    for hypothesis_index, raw_hypothesis in enumerate(_sequence(report.get("hypotheses"))):
        hypothesis = _mapping(raw_hypothesis)
        for evidence_index, raw_evidence in enumerate(_sequence(hypothesis.get("evidence"))):
            evidence = _mapping(raw_evidence)
            document_id = evidence.get("document_id")
            chunk_index = evidence.get("chunk_index")
            quote = str(evidence.get("quote") or "")
            if document_id is None or chunk_index is None or not quote:
                continue
            refs.append(
                AuditEvidenceRef(
                    kind="hypothesis_evidence",
                    locator=f"hypotheses[{hypothesis_index}].evidence[{evidence_index}]",
                    source=f"document:{document_id}:chunk:{chunk_index}",
                    quote_sha256=quote_hash(quote),
                    detail={"document_id": document_id, "chunk_index": chunk_index},
                )
            )
        structured_plan = hypothesis.get("structured_plan")
        if isinstance(structured_plan, Mapping):
            for section_index, raw_section in enumerate(_sequence(structured_plan.get("sections"))):
                section = _mapping(raw_section)
                for item_index, raw_item in enumerate(_sequence(section.get("items"))):
                    item = _mapping(raw_item)
                    for evidence_index, raw_reference in enumerate(_sequence(item.get("evidence"))):
                        reference = _mapping(raw_reference)
                        locator = (
                            f"hypotheses[{hypothesis_index}].structured_plan."
                            f"sections[{section_index}].items[{item_index}]."
                            f"evidence[{evidence_index}]"
                        )
                        document_id = reference.get("document_id")
                        chunk_index = reference.get("chunk_index")
                        quote = str(reference.get("quote") or "")
                        pmid = str(reference.get("pmid") or "").strip()
                        if document_id is not None and chunk_index is not None and quote:
                            refs.append(
                                AuditEvidenceRef(
                                    kind="structured_plan_evidence",
                                    locator=locator,
                                    source=f"document:{document_id}:chunk:{chunk_index}",
                                    quote_sha256=quote_hash(quote),
                                    detail={
                                        "document_id": document_id,
                                        "chunk_index": chunk_index,
                                    },
                                )
                            )
                        elif pmid:
                            refs.append(
                                AuditEvidenceRef(
                                    kind="structured_plan_evidence",
                                    locator=locator,
                                    source=f"pmid:{pmid}",
                                )
                            )

    for pattern_index, raw_pattern in enumerate(_sequence(report.get("patterns"))):
        pattern = _mapping(raw_pattern)
        for evidence_index, raw_evidence in enumerate(_sequence(pattern.get("evidence"))):
            evidence = _mapping(raw_evidence)
            document_id = evidence.get("document_id")
            chunk_index = evidence.get("chunk_index")
            quote = str(evidence.get("quote") or "")
            if document_id is None or chunk_index is None or not quote:
                continue
            detail: dict[str, Any] = {
                "document_id": document_id,
                "chunk_index": chunk_index,
                "role": str(evidence.get("role") or "support"),
            }
            claim_key = evidence.get("claim_key")
            if claim_key:
                detail["claim_key"] = str(claim_key)
            refs.append(
                AuditEvidenceRef(
                    kind="pattern_evidence",
                    locator=f"patterns[{pattern_index}].evidence[{evidence_index}]",
                    source=f"document:{document_id}:chunk:{chunk_index}",
                    quote_sha256=quote_hash(quote),
                    detail=detail,
                )
            )

    for bridge_index, raw_bridge in enumerate(_sequence(report.get("bridges"))):
        bridge = _mapping(raw_bridge)
        for claim_index, raw_claim in enumerate(_sequence(bridge.get("supporting_claims"))):
            claim = _mapping(raw_claim)
            document_id = claim.get("document_id")
            chunk_index = claim.get("chunk_index")
            quote = str(claim.get("evidence_quote") or "")
            if document_id is None or chunk_index is None or not quote:
                continue
            refs.append(
                AuditEvidenceRef(
                    kind="bridge_claim_quote",
                    locator=f"bridges[{bridge_index}].supporting_claims[{claim_index}]",
                    source=f"document:{document_id}:chunk:{chunk_index}",
                    quote_sha256=quote_hash(quote),
                    detail={"document_id": document_id, "chunk_index": chunk_index},
                )
            )

    for path_index, raw_path in enumerate(_sequence(report.get("bridge_paths"))):
        path = _mapping(raw_path)
        for support_index, raw_support in enumerate(_sequence(path.get("supporting_evidence"))):
            support = str(raw_support)
            if not support:
                continue
            refs.append(
                AuditEvidenceRef(
                    kind="bridge_path_support",
                    locator=f"bridge_paths[{path_index}].supporting_evidence[{support_index}]",
                    source=support,
                )
            )
    return _sorted_refs(refs)


def _pipeline_summary(dossier: Mapping[str, Any]) -> AuditSummary:
    hypothesis = _mapping(dossier.get("hypothesis"))
    chain = _sequence(hypothesis.get("chain"))
    protocol = _mapping(dossier.get("experimental_protocol"))
    bridges = _sequence(dossier.get("bridge_network"))
    citations = _sequence(dossier.get("citations"))
    warnings = [str(item) for item in _sequence(dossier.get("warnings"))]
    protocol_counts = {
        section: len(_sequence(protocol.get(section)))
        for section in (
            "models",
            "cell_lines",
            "doses",
            "controls",
            "readouts",
            "falsification_criteria",
        )
    }
    counts = {
        "bridges": len(bridges),
        "chain_steps": len(chain),
        "citations": len(citations),
        "warnings": len(warnings),
        **{f"protocol_{key}": value for key, value in protocol_counts.items()},
    }
    scores = _mapping(dossier.get("scores"))
    provenance = _mapping(dossier.get("provenance"))
    verification = _mapping(provenance.get("verification"))
    validation = {
        stage: bool(_mapping(verification.get(stage)).get("passed"))
        for stage in ("synthesis", "critic", "protocol")
    }
    return AuditSummary(
        counts=counts,
        scores={
            "confidence": _mapping(scores.get("confidence")),
            "novelty": _mapping(scores.get("novelty")),
        },
        graph={},
        pattern_counts={},
        validation=validation,
        warnings=warnings,
    )


def _local_summary(report: Mapping[str, Any]) -> AuditSummary:
    hypotheses = _sequence(report.get("hypotheses"))
    bridges = _sequence(report.get("bridges"))
    patterns = _sequence(report.get("patterns"))
    graph = dict(_mapping(report.get("graph")))
    warnings = [str(item) for item in _sequence(report.get("warnings"))]
    pattern_counts: dict[str, int] = {}
    for raw_pattern in patterns:
        pattern = _mapping(raw_pattern)
        kind = str(pattern.get("kind") or "unknown")
        pattern_counts[kind] = pattern_counts.get(kind, 0) + 1
    structured_plans = sum(
        1
        for raw_hypothesis in hypotheses
        if isinstance(_mapping(raw_hypothesis).get("structured_plan"), Mapping)
    )
    counts = {
        "documents": len(_sequence(report.get("document_ids"))),
        "hypotheses": len(hypotheses),
        "relevant_concepts": len(_sequence(report.get("relevant_concepts"))),
        "bridges": len(bridges),
        "evidence_chunks": len(_sequence(report.get("evidence_chunks"))),
        "semantic_edges": len(_sequence(report.get("semantic_edges"))),
        "communities": len(_sequence(report.get("communities"))),
        "bridge_paths": len(_sequence(report.get("bridge_paths"))),
        "patterns": len(patterns),
        "structured_plans": structured_plans,
        "warnings": len(warnings),
    }
    return AuditSummary(
        counts=counts,
        scores={
            "hypotheses": [
                {
                    "statement": _mapping(raw).get("statement"),
                    "confidence": _mapping(raw).get("confidence"),
                }
                for raw in hypotheses
            ],
            "bridges": [
                {
                    "concept": _mapping(raw).get("concept"),
                    "score": _mapping(raw).get("score"),
                }
                for raw in bridges
            ],
            "patterns": [
                {
                    "pattern_id": _mapping(raw).get("pattern_id"),
                    "kind": _mapping(raw).get("kind"),
                    "score": _mapping(raw).get("score"),
                    "confidence": _mapping(raw).get("confidence"),
                }
                for raw in patterns
            ],
        },
        graph=graph,
        pattern_counts=dict(sorted(pattern_counts.items())),
        validation={
            "validation_template": report.get("validation_template"),
            "validation_plan_version": report.get("validation_plan_version"),
        },
        warnings=warnings,
    )


def _pipeline_provenance(
    dossier: Mapping[str, Any],
    *,
    llm_usage: Mapping[str, Any] | None,
) -> AuditProvenance:
    provenance = _mapping(dossier.get("provenance"))
    domain_profile = str(provenance.get("domain_profile") or "")
    domain_profile_version = str(provenance.get("domain_profile_version") or "")
    concept_schema = str(provenance.get("concept_schema") or "")
    claim_schema = str(provenance.get("claim_schema") or "")
    validation_template = str(provenance.get("validation_template") or "")
    scoring_profile = str(provenance.get("scoring_profile_hash") or "")
    prompt_versions = _string_dict(provenance.get("prompt_versions"))
    rubrics = _string_dict(provenance.get("rubrics"))
    code_versions = {
        "scoring": rubrics.get("bridge_scoring", ""),
        "synthesis_prompt": prompt_versions.get("synthesis", ""),
        "critic_prompt": prompt_versions.get("critic", ""),
        "protocol_prompt": prompt_versions.get("protocol", ""),
        "confidence_rubric": rubrics.get("confidence", ""),
        "novelty_rubric": rubrics.get("novelty", ""),
    }
    return AuditProvenance(
        package_version=__version__,
        pipeline_version=str(dossier.get("pipeline_version") or __version__),
        domain_profile=domain_profile,
        domain_profile_version=domain_profile_version,
        domain_profile_hash=profile_provenance_hash(
            name=domain_profile,
            version=domain_profile_version,
            concept_schema=concept_schema,
            claim_schema=claim_schema,
            validation_template=validation_template,
            scoring_profile_hash=scoring_profile,
        ),
        concept_schema=concept_schema,
        claim_schema=claim_schema,
        validation_template=validation_template,
        scoring_profile_hash=scoring_profile,
        code_versions=code_versions,
        models=_string_dict(provenance.get("models")),
        prompt_versions=prompt_versions,
        rubrics=rubrics,
        llm_usage=dict(llm_usage or {}),
    )


def _local_provenance(report: Mapping[str, Any]) -> AuditProvenance:
    from synapse.core.local_corpus import (
        LOCAL_GRAPH_VERSION,
        LOCAL_KNOWLEDGE_PROMPT_VERSION,
        LOCAL_SYNTHESIS_PROMPT_VERSION,
    )
    from synapse.core.validation import VALIDATION_PLAN_VERSION

    domain_profile = str(report.get("domain_profile") or "")
    domain_profile_version = str(report.get("domain_profile_version") or "")
    validation_template = str(report.get("validation_template") or "")
    scoring_profile_hash = str(report.get("scoring_profile_hash") or "")
    graph_version = str(report.get("graph_version") or LOCAL_GRAPH_VERSION)
    pattern_version = str(report.get("pattern_version") or "")
    validation_plan_version = str(report.get("validation_plan_version") or VALIDATION_PLAN_VERSION)
    return AuditProvenance(
        package_version=__version__,
        pipeline_version=LOCAL_PIPELINE_VERSION,
        domain_profile=domain_profile,
        domain_profile_version=domain_profile_version,
        domain_profile_hash=profile_provenance_hash(
            name=domain_profile,
            version=domain_profile_version,
            concept_schema="",
            claim_schema="",
            validation_template=validation_template,
            scoring_profile_hash=scoring_profile_hash,
        ),
        concept_schema="",
        claim_schema="",
        validation_template=validation_template,
        scoring_profile_hash=scoring_profile_hash,
        code_versions={
            "graph": graph_version,
            "patterns": pattern_version,
            "validation_plan": validation_plan_version,
            "knowledge_prompt": LOCAL_KNOWLEDGE_PROMPT_VERSION,
            "synthesis_prompt": LOCAL_SYNTHESIS_PROMPT_VERSION,
        },
        models={},
        prompt_versions={
            "knowledge": LOCAL_KNOWLEDGE_PROMPT_VERSION,
            "synthesis": LOCAL_SYNTHESIS_PROMPT_VERSION,
        },
        rubrics={},
        llm_usage={},
    )


def build_local_sanitized_config(
    report: Mapping[str, Any],
    ingestion: IngestionSettings | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if isinstance(ingestion, IngestionSettings):
        ingestion_payload: Any = ingestion.model_dump(mode="json")
    elif isinstance(ingestion, Mapping):
        ingestion_payload = dict(ingestion)
    else:
        ingestion_payload = IngestionSettings().model_dump(mode="json")
    payload: dict[str, Any] = {
        "domain_profile": report.get("domain_profile"),
        "domain_profile_version": report.get("domain_profile_version"),
        "validation_template": report.get("validation_template"),
        "scoring_profile_hash": report.get("scoring_profile_hash"),
        "validation_plan_version": report.get("validation_plan_version"),
        "graph_version": report.get("graph_version"),
        "pattern_version": report.get("pattern_version"),
        "ingestion": sanitize_config(ingestion_payload),
    }
    if isinstance(report.get("collection_scope"), Mapping):
        payload["collection_scope"] = report.get("collection_scope")
    return cast("dict[str, Any]", sanitize_config(payload))


def build_pipeline_audit_bundle(
    *,
    subject_id: str,
    created_at: str,
    finished_at: str,
    status: str,
    config_hash: str,
    config_snapshot: Mapping[str, Any],
    manifest: Mapping[str, Any],
    dossier_json: Mapping[str, Any],
    artifacts: Sequence[AuditArtifact],
    inputs: AuditInputs,
    llm_usage: Mapping[str, Any] | None = None,
) -> AuditBundle:
    """Build a canonical audit bundle from pipeline metadata and artifacts."""
    dossier_config = manifest.get("dossier")
    dossier_config = dossier_config if isinstance(dossier_config, Mapping) else {}
    provenance = _pipeline_provenance(dossier_json, llm_usage=llm_usage)
    artifact_map = {artifact.role: artifact for artifact in artifacts}
    json_artifact = artifact_map.get("dossier_json")
    markdown_artifact = artifact_map.get("dossier_markdown")
    if json_artifact is None or markdown_artifact is None:
        raise AuditBundleError(
            "pipeline audit bundle requires dossier_json and dossier_markdown artifacts",
            code="missing_required_artifact",
        )
    if json_artifact.filename != _PIPELINE_REQUIRED_ARTIFACTS["dossier_json"]:
        raise AuditBundleError(
            "dossier_json artifact filename must be dossier.json",
            code="artifact_role_mismatch",
        )
    if markdown_artifact.filename != _PIPELINE_REQUIRED_ARTIFACTS["dossier_markdown"]:
        raise AuditBundleError(
            "dossier_markdown artifact filename must be dossier.md",
            code="artifact_role_mismatch",
        )
    if not config_hash:
        raise AuditBundleError("pipeline run is missing a config hash", code="config_hash_mismatch")
    bundle = AuditBundle(
        subject=AuditSubject(
            kind="pipeline_run",
            id=subject_id,
            status=status,
            created_at=created_at,
            finished_at=finished_at,
        ),
        provenance=provenance,
        config=AuditConfig(
            config_hash=config_hash,
            hash_source="pipeline_run_fingerprint",
            sanitized_config=sanitize_config(_pipeline_config_payload(config_snapshot)),
        ),
        inputs=inputs,
        summary=_pipeline_summary(dossier_json),
        artifacts=sorted(artifacts, key=lambda artifact: artifact.role),
        evidence=build_evidence_record(extract_pipeline_evidence(dossier_json)),
    )
    bundle.bundle_hash = compute_bundle_hash(bundle)
    return bundle


def build_local_audit_bundle(
    *,
    subject_id: str,
    created_at: str,
    finished_at: str,
    status: str,
    query: str,
    report_json: Mapping[str, Any],
    artifacts: Sequence[AuditArtifact],
    inputs: AuditInputs,
    sanitized_config: Mapping[str, Any],
) -> AuditBundle:
    """Build a canonical audit bundle from local discovery report metadata and artifacts."""
    artifact_map = {artifact.role: artifact for artifact in artifacts}
    json_artifact = artifact_map.get("local_report_json")
    markdown_artifact = artifact_map.get("local_report_markdown")
    if json_artifact is None or markdown_artifact is None:
        raise AuditBundleError(
            "local audit bundle requires local_report_json and local_report_markdown artifacts",
            code="missing_required_artifact",
        )
    if json_artifact.filename != _LOCAL_REQUIRED_ARTIFACTS["local_report_json"]:
        raise AuditBundleError(
            "local_report_json artifact filename must be report.json",
            code="artifact_role_mismatch",
        )
    if markdown_artifact.filename != _LOCAL_REQUIRED_ARTIFACTS["local_report_markdown"]:
        raise AuditBundleError(
            "local_report_markdown artifact filename must be report.md",
            code="artifact_role_mismatch",
        )
    config_payload = cast("dict[str, Any]", sanitize_config(dict(sanitized_config)))
    bundle = AuditBundle(
        subject=AuditSubject(
            kind="local_run",
            id=subject_id,
            status=status,
            created_at=created_at,
            finished_at=finished_at,
        ),
        provenance=_local_provenance(report_json),
        config=AuditConfig(
            config_hash=sha256_json(config_payload),
            hash_source="canonical_sanitized_config",
            sanitized_config=config_payload,
        ),
        inputs=inputs,
        summary=_local_summary(report_json),
        artifacts=sorted(artifacts, key=lambda artifact: artifact.role),
        evidence=build_evidence_record(extract_local_evidence(report_json)),
    )
    bundle.bundle_hash = compute_bundle_hash(bundle)
    return bundle


def _pipeline_config_payload(config_snapshot: Mapping[str, Any]) -> dict[str, Any]:
    config = config_snapshot.get("config")
    if isinstance(config, Mapping):
        return dict(config)
    return dict(config_snapshot)


def _pipeline_inputs(
    *,
    manifest: Mapping[str, Any],
    dossier_json: Mapping[str, Any],
    papers: Sequence[Mapping[str, Any]],
) -> AuditInputs:
    corpus_manifest = _mapping(manifest.get("corpus"))
    query_corpus = _mapping(_mapping(dossier_json.get("query")).get("corpus"))
    corpus_hash_raw = corpus_manifest.get("corpus_hash") or query_corpus.get("corpus_hash")
    scope_key_raw = corpus_manifest.get("scope_key") or query_corpus.get("scope_key")
    items = [
        AuditInputRef(
            kind="paper",
            id=str(paper["id"]),
            side=str(paper["side"]),
            title=str(paper.get("title") or ""),
            content_hash=str(paper["content_hash"]),
            source_id=str(paper.get("source_id") or paper["id"]),
        )
        for paper in papers
    ]
    items.sort(key=lambda item: (item.kind, item.id, item.side or ""))
    source_hashes = {
        f"paper:{item.id}:{item.side}": item.content_hash for item in items if item.side
    }
    return AuditInputs(
        scope_key=str(scope_key_raw or ""),
        query=None,
        corpus_hash=str(corpus_hash_raw) if corpus_hash_raw else None,
        items=items,
        source_hashes=source_hashes,
    )


def _local_inputs(
    *,
    report_json: Mapping[str, Any],
    documents: Sequence[Mapping[str, Any]],
    query: str | None = None,
) -> AuditInputs:
    items = [
        AuditInputRef(
            kind="document",
            id=str(document["id"]),
            title=str(document.get("title") or ""),
            content_hash=str(document["content_hash"]),
            filename=document.get("filename"),
        )
        for document in documents
    ]
    items.sort(key=lambda item: (int(item.id), item.filename or ""))
    source_hashes = {f"document:{item.id}": item.content_hash for item in items}
    corpus_hash = sha256_json([[item.id, item.content_hash] for item in items])
    scope_key = f"local-documents:{corpus_hash[:16]}"
    report_query = report_json.get("query")
    return AuditInputs(
        scope_key=scope_key,
        query=str(query or report_query or ""),
        corpus_hash=corpus_hash,
        items=items,
        source_hashes=source_hashes,
    )


def _safe_artifact_path(artifact_root: Path, filename: str) -> Path | None:
    candidate = Path(filename)
    if candidate.is_absolute() or candidate.name != filename or filename in {".", ".."}:
        return None
    return artifact_root / candidate


def build_pipeline_audit_bundle_from_db(
    engine: Engine,
    run_id: str,
    *,
    default_output_dir: Path | None = None,
    finished_at: str | None = None,
    subject_status: str | None = None,
    require_completed: bool = True,
) -> AuditBundle:
    """Build a pipeline audit bundle from persisted run state and dossier artifacts."""
    with session_scope(engine) as session:
        run = RunRepository(session).get(run_id)
        if run is None:
            raise AuditBundleError(f"run not found: {run_id}", code="run_not_found")
        if require_completed and run.status is not RunStatus.COMPLETED:
            raise AuditBundleError(
                f"run {run_id} is not completed (status={run.status.value})",
                code="subject_not_completed",
            )
        manifest = dict(run.manifest or {})
        dossier_manifest = _mapping(manifest.get("dossier"))
        manifest_artifacts = _mapping(dossier_manifest.get("artifacts"))
        config_snapshot = dict(run.config_snapshot or {})
        config_hash = (
            run.config_hash
            or config_snapshot.get("config_hash")
            or _mapping(manifest.get("pipeline")).get("config_hash")
        )
        created_at = run.created_at.isoformat()
        resolved_finished_at = finished_at or (
            run.finished_at.isoformat() if run.finished_at is not None else ""
        )
        resolved_status = subject_status or run.status.value
        run_paper_rows = RunRepository(session).get_papers(run_id)
        paper_ids = sorted(
            {row.paper_id for row in run_paper_rows if row.side in {RunPaperSide.A, RunPaperSide.C}}
        )
        paper_rows = PaperRepository(session).get_many(paper_ids)
        papers_by_id = {paper.id: paper for paper in paper_rows}
        papers: list[dict[str, Any]] = []
        for row in run_paper_rows:
            if row.side not in {RunPaperSide.A, RunPaperSide.C}:
                continue
            paper = papers_by_id.get(row.paper_id)
            if paper is None:
                continue
            papers.append(
                {
                    "id": paper.pmid or paper.source_id,
                    "side": row.side.value,
                    "title": paper.title,
                    "content_hash": paper.content_hash,
                    "source_id": paper.source_id,
                }
            )
        calls = LLMCallRepository(session).list_for_run(run_id)
        llm_usage = {
            "calls": len(calls),
            "input_tokens": sum(int(call.input_tokens or 0) for call in calls),
            "output_tokens": sum(int(call.output_tokens or 0) for call in calls),
            "cost_usd": round(sum(float(call.cost_usd or 0.0) for call in calls), 12),
        }

    json_path_value = manifest_artifacts.get("json_path")
    markdown_path_value = manifest_artifacts.get("markdown_path")
    if not json_path_value or not markdown_path_value:
        if default_output_dir is None:
            raise AuditBundleError(
                f"run {run_id} has no dossier artifact paths in its manifest",
                code="artifact_missing",
            )
        target_dir = Path(default_output_dir) / run_id
        json_path = target_dir / _PIPELINE_REQUIRED_ARTIFACTS["dossier_json"]
        markdown_path = target_dir / _PIPELINE_REQUIRED_ARTIFACTS["dossier_markdown"]
    else:
        json_path = Path(str(json_path_value))
        markdown_path = Path(str(markdown_path_value))
    if not json_path.is_file() or not markdown_path.is_file():
        raise AuditBundleError(
            f"run {run_id} dossier artifacts are missing on disk",
            code="artifact_missing",
        )
    json_bytes = json_path.read_bytes()
    markdown_bytes = markdown_path.read_bytes()
    actual_json_hash = sha256_bytes(json_bytes)
    actual_markdown_hash = sha256_bytes(markdown_bytes)
    expected_json_hash = manifest_artifacts.get("json_sha256")
    expected_markdown_hash = manifest_artifacts.get("markdown_sha256")
    if (expected_json_hash and str(expected_json_hash) != actual_json_hash) or (
        expected_markdown_hash and str(expected_markdown_hash) != actual_markdown_hash
    ):
        raise AuditBundleError(
            f"run {run_id} dossier artifacts do not match the stored manifest hashes",
            code="db_manifest_hash_mismatch",
        )
    try:
        dossier_json = json.loads(json_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditBundleError(
            f"dossier JSON artifact is invalid: {exc}",
            code="artifact_json_invalid",
        ) from exc
    if not isinstance(dossier_json, Mapping):
        raise AuditBundleError(
            "dossier JSON artifact must be an object",
            code="artifact_json_invalid",
        )
    artifacts = [
        artifact_from_bytes(
            "dossier_json",
            _PIPELINE_REQUIRED_ARTIFACTS["dossier_json"],
            json_bytes,
        ),
        artifact_from_bytes(
            "dossier_markdown",
            _PIPELINE_REQUIRED_ARTIFACTS["dossier_markdown"],
            markdown_bytes,
        ),
    ]
    inputs = _pipeline_inputs(
        manifest=manifest,
        dossier_json=dossier_json,
        papers=papers,
    )
    return build_pipeline_audit_bundle(
        subject_id=run_id,
        created_at=created_at,
        finished_at=resolved_finished_at,
        status=resolved_status,
        config_hash=str(config_hash or ""),
        config_snapshot=config_snapshot,
        manifest=manifest,
        dossier_json=dossier_json,
        artifacts=artifacts,
        inputs=inputs,
        llm_usage=llm_usage,
    )


def build_local_audit_bundle_from_db(
    engine: Engine,
    run_id: str,
    *,
    settings: Settings | None = None,
    default_report_dir: Path | None = None,
    finished_at: str | None = None,
    subject_status: str | None = None,
    require_completed: bool = True,
) -> AuditBundle:
    """Build a local discovery audit bundle from persisted run state and report artifacts."""
    with session_scope(engine) as session:
        run = LocalRunRepository(session).get(run_id)
        if run is None:
            raise AuditBundleError(f"local run not found: {run_id}", code="run_not_found")
        if require_completed and run.status != "completed":
            raise AuditBundleError(
                f"local run {run_id} is not completed (status={run.status})",
                code="subject_not_completed",
            )
        created_at = run.created_at.isoformat()
        resolved_finished_at = finished_at or (
            run.finished_at.isoformat() if run.finished_at is not None else ""
        )
        resolved_status = subject_status or run.status
        json_path_value = run.report_json_path
        markdown_path_value = run.report_markdown_path
        query = run.query
        document_ids = [int(doc_id) for doc_id in (run.document_ids or [])]
        if not json_path_value or not markdown_path_value:
            base_report_dir = (
                Path(default_report_dir)
                if default_report_dir is not None
                else (settings.report_dir if settings is not None else Path("data/reports"))
            )
            target_dir = base_report_dir / "local" / run_id
            json_path = target_dir / _LOCAL_REQUIRED_ARTIFACTS["local_report_json"]
            markdown_path = target_dir / _LOCAL_REQUIRED_ARTIFACTS["local_report_markdown"]
        else:
            json_path = Path(str(json_path_value))
            markdown_path = Path(str(markdown_path_value))
        if not json_path.is_file() or not markdown_path.is_file():
            raise AuditBundleError(
                f"local run {run_id} report artifacts are missing on disk",
                code="artifact_missing",
            )
        jobs_by_doc: dict[int, Any] = {}
        for document_id in document_ids:
            job = IngestionRepository(session).get_completed_by_document_id(document_id)
            if job is not None:
                jobs_by_doc[document_id] = job
        papers_by_id = {
            paper.id: paper
            for paper in PaperRepository(session).get_many(sorted(set(document_ids)))
        }
        documents: list[dict[str, Any]] = []
        for document_id in sorted(set(document_ids)):
            job = jobs_by_doc.get(document_id)
            paper = papers_by_id.get(document_id)
            if job is not None:
                content_hash = job.content_sha256
                filename = job.filename
                title = paper.title if paper is not None else job.filename
            elif paper is not None:
                content_hash = paper.content_hash
                filename = None
                title = paper.title
            else:
                raise AuditBundleError(
                    f"local run {run_id} references missing document {document_id}",
                    code="artifact_missing",
                )
            documents.append(
                {
                    "id": str(document_id),
                    "title": title,
                    "content_hash": content_hash,
                    "filename": filename,
                }
            )
    json_bytes = json_path.read_bytes()
    markdown_bytes = markdown_path.read_bytes()
    try:
        report_json = json.loads(json_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditBundleError(
            f"local report JSON artifact is invalid: {exc}",
            code="artifact_json_invalid",
        ) from exc
    if not isinstance(report_json, Mapping):
        raise AuditBundleError(
            "local report JSON artifact must be an object",
            code="artifact_json_invalid",
        )
    artifacts = [
        artifact_from_bytes(
            "local_report_json",
            _LOCAL_REQUIRED_ARTIFACTS["local_report_json"],
            json_bytes,
        ),
        artifact_from_bytes(
            "local_report_markdown",
            _LOCAL_REQUIRED_ARTIFACTS["local_report_markdown"],
            markdown_bytes,
        ),
    ]
    inputs = _local_inputs(report_json=report_json, documents=documents, query=query)
    ingestion = settings.ingestion if settings is not None else None
    sanitized_config = build_local_sanitized_config(report_json, ingestion=ingestion)
    return build_local_audit_bundle(
        subject_id=run_id,
        created_at=created_at,
        finished_at=resolved_finished_at,
        status=resolved_status,
        query=query,
        report_json=report_json,
        artifacts=artifacts,
        inputs=inputs,
        sanitized_config=sanitized_config,
    )


def persist_pipeline_audit_metadata(
    engine: Engine,
    run_id: str,
    *,
    bundle_path: Path,
    bundle: AuditBundle,
) -> None:
    with session_scope(engine) as session:
        RunRepository(session).set_audit_bundle(
            run_id,
            path=str(bundle_path.resolve()),
            bundle_hash=bundle.bundle_hash,
            schema_version=bundle.schema_version,
        )


def persist_local_audit_metadata(
    engine: Engine,
    run_id: str,
    *,
    bundle_path: Path,
    bundle: AuditBundle,
) -> None:
    with session_scope(engine) as session:
        LocalRunRepository(session).set_audit_bundle(
            run_id,
            path=str(bundle_path.resolve()),
            bundle_hash=bundle.bundle_hash,
            schema_version=bundle.schema_version,
        )


def _verify_artifacts(
    bundle: AuditBundle,
    artifact_root: Path,
    errors: list[AuditCheckError],
    parsed_json: list[Mapping[str, Any]],
) -> None:
    if bundle.subject.kind == "pipeline_run":
        required = _PIPELINE_REQUIRED_ARTIFACTS
    else:
        required = _LOCAL_REQUIRED_ARTIFACTS
    seen_roles: set[str] = set()
    valid_roles: set[str] = set()
    for artifact in bundle.artifacts:
        role = artifact.role
        if role in seen_roles:
            errors.append(
                AuditCheckError(
                    code="unexpected_artifact",
                    message=f"duplicate artifact role: {role}",
                    location=role,
                )
            )
            continue
        seen_roles.add(role)
        expected_filename = required.get(role)
        if expected_filename is None:
            errors.append(
                AuditCheckError(
                    code="unexpected_artifact",
                    message=f"artifact role {role} is not valid for {bundle.subject.kind}",
                    location=role,
                )
            )
            continue
        if artifact.filename != expected_filename:
            errors.append(
                AuditCheckError(
                    code="artifact_role_mismatch",
                    message=(
                        f"artifact role {role} must use filename {expected_filename}, "
                        f"found {artifact.filename}"
                    ),
                    location=role,
                )
            )
            continue
        file_path = _safe_artifact_path(artifact_root, artifact.filename)
        if file_path is None:
            errors.append(
                AuditCheckError(
                    code="artifact_role_mismatch",
                    message=f"unsafe artifact filename: {artifact.filename}",
                    location=role,
                )
            )
            continue
        valid_roles.add(role)
        if not file_path.is_file():
            errors.append(
                AuditCheckError(
                    code="artifact_missing",
                    message=f"artifact file is missing: {artifact.filename}",
                    location=artifact.filename,
                )
            )
            continue
        data = file_path.read_bytes()
        if len(data) != artifact.bytes:
            errors.append(
                AuditCheckError(
                    code="artifact_size_mismatch",
                    message=(
                        f"artifact {artifact.filename} size mismatch: "
                        f"expected {artifact.bytes}, found {len(data)}"
                    ),
                    location=artifact.filename,
                )
            )
        actual_hash = sha256_bytes(data)
        if actual_hash != artifact.sha256:
            errors.append(
                AuditCheckError(
                    code="artifact_hash_mismatch",
                    message=(
                        f"artifact {artifact.filename} sha256 mismatch: "
                        f"expected {artifact.sha256}, found {actual_hash}"
                    ),
                    location=artifact.filename,
                )
            )
        if role in {"dossier_json", "local_report_json"} and actual_hash == artifact.sha256:
            try:
                parsed = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                errors.append(
                    AuditCheckError(
                        code="artifact_json_invalid",
                        message=f"artifact {artifact.filename} is not valid JSON: {exc}",
                        location=artifact.filename,
                    )
                )
            else:
                if isinstance(parsed, Mapping):
                    parsed_json.append(parsed)
                else:
                    errors.append(
                        AuditCheckError(
                            code="artifact_json_invalid",
                            message=f"artifact {artifact.filename} must contain a JSON object",
                            location=artifact.filename,
                        )
                    )
    for role in required:
        if role not in valid_roles and role not in seen_roles:
            errors.append(
                AuditCheckError(
                    code="missing_required_artifact",
                    message=f"required artifact role is missing: {role}",
                    location=role,
                )
            )


def _verify_evidence(
    bundle: AuditBundle,
    parsed_json: Sequence[Mapping[str, Any]],
    errors: list[AuditCheckError],
) -> None:
    if not parsed_json:
        return
    artifact_json = parsed_json[0]
    if bundle.subject.kind == "pipeline_run":
        refs = extract_pipeline_evidence(artifact_json)
    else:
        refs = extract_local_evidence(artifact_json)
    recomputed = build_evidence_record(refs)
    if (
        recomputed.count != bundle.evidence.count
        or recomputed.by_kind != bundle.evidence.by_kind
        or recomputed.digest != bundle.evidence.digest
    ):
        errors.append(
            AuditCheckError(
                code="evidence_digest_mismatch",
                message="evidence count, kind summary, or digest does not match artifact",
                location="evidence",
            )
        )
    recomputed_by_locator = {(ref.kind, ref.locator): ref for ref in recomputed.refs}
    for ref in bundle.evidence.refs:
        expected = recomputed_by_locator.get((ref.kind, ref.locator))
        if expected is None:
            continue
        if ref.quote_sha256 != expected.quote_sha256:
            errors.append(
                AuditCheckError(
                    code="evidence_quote_hash_mismatch",
                    message=(
                        f"quote hash mismatch at {ref.locator}: "
                        f"expected {expected.quote_sha256}, found {ref.quote_sha256}"
                    ),
                    location=ref.locator,
                )
            )


def _verify_derived_content(
    bundle: AuditBundle,
    parsed_json: Sequence[Mapping[str, Any]],
    errors: list[AuditCheckError],
) -> None:
    if not parsed_json:
        return
    artifact_json = parsed_json[0]
    if bundle.subject.kind == "pipeline_run":
        expected_summary = _pipeline_summary(artifact_json)
        expected_provenance = _pipeline_provenance(
            artifact_json,
            llm_usage=bundle.provenance.llm_usage,
        )
    else:
        expected_summary = _local_summary(artifact_json)
        expected_provenance = _local_provenance(artifact_json)
    if expected_summary != bundle.summary:
        errors.append(
            AuditCheckError(
                code="summary_mismatch",
                message="bundle summary does not match artifact JSON",
                location="summary",
            )
        )
    if expected_provenance != bundle.provenance:
        errors.append(
            AuditCheckError(
                code="provenance_mismatch",
                message="bundle provenance does not match artifact JSON",
                location="provenance",
            )
        )


def _verify_db_consistency(
    bundle: AuditBundle,
    bundle_path: Path | None,
    engine: Engine,
    errors: list[AuditCheckError],
) -> None:
    subject_id = bundle.subject.id
    with session_scope(engine) as session:
        if bundle.subject.kind == "pipeline_run":
            run = RunRepository(session).get(subject_id)
            if run is None:
                errors.append(
                    AuditCheckError(
                        code="db_subject_not_found",
                        message=f"run not found in database: {subject_id}",
                        location="subject",
                    )
                )
                return
            if run.status is not RunStatus.COMPLETED:
                errors.append(
                    AuditCheckError(
                        code="subject_not_completed",
                        message=f"database run status is {run.status.value}",
                        location="subject",
                    )
                )
            manifest = dict(run.manifest or {})
            expected_config_hash = run.config_hash or _mapping(manifest.get("pipeline")).get(
                "config_hash"
            )
            if expected_config_hash and str(expected_config_hash) != bundle.config.config_hash:
                errors.append(
                    AuditCheckError(
                        code="config_hash_mismatch",
                        message=(
                            f"bundle config_hash {bundle.config.config_hash} does not match "
                            f"stored run config_hash {expected_config_hash}"
                        ),
                        location="config.config_hash",
                    )
                )
            artifacts_by_role = {artifact.role: artifact for artifact in bundle.artifacts}
            dossier_manifest = _mapping(manifest.get("dossier"))
            manifest_artifacts = _mapping(dossier_manifest.get("artifacts"))
            checks = (
                ("json_sha256", "dossier_json"),
                ("markdown_sha256", "dossier_markdown"),
            )
            for manifest_key, role in checks:
                stored_hash = manifest_artifacts.get(manifest_key)
                artifact = artifacts_by_role.get(role)
                if stored_hash and artifact is not None and str(stored_hash) != artifact.sha256:
                    errors.append(
                        AuditCheckError(
                            code="db_manifest_hash_mismatch",
                            message=(
                                f"bundle {role} sha256 {artifact.sha256} does not match "
                                f"run manifest {manifest_key} {stored_hash}"
                            ),
                            location=role,
                        )
                    )
            _verify_stored_audit_metadata(
                run,
                bundle,
                bundle_path,
                errors,
                local=False,
            )
        else:
            local_run = LocalRunRepository(session).get(subject_id)
            if local_run is None:
                errors.append(
                    AuditCheckError(
                        code="db_subject_not_found",
                        message=f"local run not found in database: {subject_id}",
                        location="subject",
                    )
                )
                return
            if local_run.status != "completed":
                errors.append(
                    AuditCheckError(
                        code="subject_not_completed",
                        message=f"database local run status is {local_run.status}",
                        location="subject",
                    )
                )
            _verify_stored_audit_metadata(
                local_run,
                bundle,
                bundle_path,
                errors,
                local=True,
            )


def _verify_stored_audit_metadata(
    run: Any,
    bundle: AuditBundle,
    bundle_path: Path | None,
    errors: list[AuditCheckError],
    *,
    local: bool,
) -> None:
    stored_hash = getattr(run, "audit_bundle_hash", None)
    stored_version = getattr(run, "audit_bundle_schema_version", None)
    stored_path = getattr(run, "audit_bundle_path", None)
    problems: list[str] = []
    if not stored_hash:
        problems.append("audit_bundle_hash is missing")
    elif stored_hash != bundle.bundle_hash:
        problems.append(
            f"audit_bundle_hash mismatch: stored {stored_hash}, bundle {bundle.bundle_hash}"
        )
    if not stored_version:
        problems.append("audit_bundle_schema_version is missing")
    elif stored_version != bundle.schema_version:
        problems.append(
            f"audit_bundle_schema_version mismatch: stored {stored_version}, "
            f"bundle {bundle.schema_version}"
        )
    if not stored_path:
        problems.append("audit_bundle_path is missing")
    elif bundle_path is not None:
        try:
            if Path(stored_path).resolve() != bundle_path.resolve():
                problems.append(
                    f"audit_bundle_path mismatch: stored {stored_path}, verified {bundle_path}"
                )
        except OSError:
            problems.append(f"audit_bundle_path is invalid: {stored_path}")
    if problems:
        kind = "local run" if local else "run"
        errors.append(
            AuditCheckError(
                code="db_bundle_metadata_mismatch",
                message=f"{kind} audit metadata mismatch: " + "; ".join(problems),
                location="db.audit",
            )
        )


def verify_audit_bundle(
    raw_bundle: AuditBundle | Mapping[str, Any],
    *,
    artifact_root: Path,
    expected_bundle_hash: str | None = None,
    engine: Engine | None = None,
    bundle_path: Path | None = None,
) -> AuditVerificationReport:
    """Verify a bundle, its artifacts, evidence integrity, and optional DB consistency."""
    errors: list[AuditCheckError] = []
    checks: list[str] = []
    expected_hash = expected_bundle_hash.strip().casefold() if expected_bundle_hash else None
    schema_version: str | None = None
    subject_id: str | None = None
    bundle_hash: str | None = None
    if isinstance(raw_bundle, AuditBundle):
        bundle: AuditBundle | None = raw_bundle
    else:
        if not isinstance(raw_bundle, Mapping):
            return AuditVerificationReport(
                verified=False,
                expected_bundle_hash=expected_hash,
                errors=[
                    AuditCheckError(
                        code="bundle_file_invalid_json",
                        message="audit bundle must be a JSON object",
                    )
                ],
            )
        raw_schema = raw_bundle.get("schema_version")
        schema_version = str(raw_schema) if raw_schema is not None else None
        if raw_schema != AUDIT_BUNDLE_SCHEMA_VERSION:
            return AuditVerificationReport(
                verified=False,
                schema_version=schema_version,
                expected_bundle_hash=expected_hash,
                errors=[
                    AuditCheckError(
                        code="unsupported_schema_version",
                        message=(
                            f"unsupported audit bundle schema version: {raw_schema!r}; "
                            f"expected {AUDIT_BUNDLE_SCHEMA_VERSION}"
                        ),
                        location="schema_version",
                    )
                ],
            )
        try:
            bundle = AuditBundle.model_validate(raw_bundle)
        except ValidationError as exc:
            return AuditVerificationReport(
                verified=False,
                schema_version=schema_version,
                expected_bundle_hash=expected_hash,
                errors=[
                    AuditCheckError(
                        code="bundle_schema_invalid",
                        message=f"invalid audit bundle schema: {exc}",
                    )
                ],
            )
    if bundle is None:
        return AuditVerificationReport(
            verified=False,
            expected_bundle_hash=expected_hash,
            errors=[
                AuditCheckError(
                    code="bundle_file_invalid_json",
                    message="audit bundle could not be loaded",
                )
            ],
        )
    schema_version = bundle.schema_version
    subject_id = bundle.subject.id
    bundle_hash = bundle.bundle_hash

    if not bundle.bundle_hash:
        errors.append(
            AuditCheckError(
                code="bundle_hash_missing",
                message="audit bundle is missing bundle_hash",
                location="bundle_hash",
            )
        )
    else:
        recomputed_bundle_hash = compute_bundle_hash(bundle)
        if recomputed_bundle_hash != bundle.bundle_hash:
            errors.append(
                AuditCheckError(
                    code="bundle_hash_mismatch",
                    message=(
                        f"bundle_hash mismatch: expected {recomputed_bundle_hash}, "
                        f"found {bundle.bundle_hash}"
                    ),
                    location="bundle_hash",
                )
            )
        elif expected_hash is not None and bundle.bundle_hash.casefold() != expected_hash:
            errors.append(
                AuditCheckError(
                    code="bundle_hash_mismatch",
                    message=(
                        f"bundle hash does not match expected hash {expected_hash}: "
                        f"found {bundle.bundle_hash}"
                    ),
                    location="bundle_hash",
                )
            )
        else:
            checks.append("bundle_hash")

    if bundle.subject.status != "completed":
        errors.append(
            AuditCheckError(
                code="subject_not_completed",
                message=f"audit subject status is {bundle.subject.status!r}, expected completed",
                location="subject.status",
            )
        )
    else:
        checks.append("subject_completed")

    parsed_json: list[Mapping[str, Any]] = []
    artifact_errors_before = len(errors)
    _verify_artifacts(bundle, Path(artifact_root), errors, parsed_json)
    if len(errors) == artifact_errors_before:
        checks.append("artifacts")

    evidence_errors_before = len(errors)
    _verify_evidence(bundle, parsed_json, errors)
    _verify_derived_content(bundle, parsed_json, errors)
    if len(errors) == evidence_errors_before:
        checks.append("evidence_and_content")

    config_errors_before = len(errors)
    if bundle.config.hash_source == "canonical_sanitized_config":
        recomputed_config_hash = sha256_json(bundle.config.sanitized_config)
        if recomputed_config_hash != bundle.config.config_hash:
            errors.append(
                AuditCheckError(
                    code="config_hash_mismatch",
                    message=(
                        f"config_hash mismatch: expected {recomputed_config_hash}, "
                        f"found {bundle.config.config_hash}"
                    ),
                    location="config.config_hash",
                )
            )
    else:
        if not bundle.config.config_hash:
            errors.append(
                AuditCheckError(
                    code="config_hash_mismatch",
                    message="pipeline bundle is missing config_hash",
                    location="config.config_hash",
                )
            )
    if len(errors) == config_errors_before:
        checks.append("config_hash")

    if engine is not None:
        db_errors_before = len(errors)
        _verify_db_consistency(bundle, bundle_path, engine, errors)
        if len(errors) == db_errors_before:
            checks.append("db_consistency")

    return AuditVerificationReport(
        verified=not errors,
        schema_version=schema_version,
        subject_id=subject_id,
        bundle_hash=bundle_hash,
        expected_bundle_hash=expected_hash,
        checks=checks,
        errors=errors,
    )


def verify_audit_bundle_file(
    path: Path,
    *,
    artifact_root: Path | None = None,
    expected_bundle_hash: str | None = None,
    engine: Engine | None = None,
) -> AuditVerificationReport:
    """Load and verify an audit bundle file (no LLM or network access)."""
    resolved_path = Path(path)
    resolved_root = Path(artifact_root) if artifact_root is not None else resolved_path.parent
    expected_hash = expected_bundle_hash.strip().casefold() if expected_bundle_hash else None
    try:
        raw_text = resolved_path.read_text(encoding="utf-8")
    except OSError as exc:
        return AuditVerificationReport(
            verified=False,
            expected_bundle_hash=expected_hash,
            errors=[
                AuditCheckError(
                    code="bundle_file_missing",
                    message=f"audit bundle file could not be read: {exc}",
                    location=str(resolved_path),
                )
            ],
        )
    try:
        raw = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return AuditVerificationReport(
            verified=False,
            expected_bundle_hash=expected_hash,
            errors=[
                AuditCheckError(
                    code="bundle_file_invalid_json",
                    message=f"audit bundle file is not valid JSON: {exc}",
                    location=str(resolved_path),
                )
            ],
        )
    return verify_audit_bundle(
        raw,
        artifact_root=resolved_root,
        expected_bundle_hash=expected_hash,
        engine=engine,
        bundle_path=resolved_path,
    )


def verify_pipeline_run_audit(
    engine: Engine,
    run_id: str,
    *,
    expected_bundle_hash: str | None = None,
) -> AuditVerificationReport:
    """Verify the persisted audit bundle for a pipeline run against the database."""
    with session_scope(engine) as session:
        run = RunRepository(session).get(run_id)
        if run is None:
            return AuditVerificationReport(
                verified=False,
                subject_id=run_id,
                expected_bundle_hash=expected_bundle_hash,
                errors=[
                    AuditCheckError(
                        code="run_not_found",
                        message=f"run not found: {run_id}",
                    )
                ],
            )
        bundle_path_value = run.audit_bundle_path
        manifest = dict(run.manifest or {})
    if not bundle_path_value:
        return AuditVerificationReport(
            verified=False,
            subject_id=run_id,
            expected_bundle_hash=expected_bundle_hash,
            errors=[
                AuditCheckError(
                    code="db_bundle_metadata_mismatch",
                    message=f"run {run_id} has no persisted audit bundle",
                    location="db.audit",
                )
            ],
        )
    bundle_path = Path(bundle_path_value)
    manifest_artifacts = _mapping(_mapping(manifest.get("dossier")).get("artifacts"))
    json_path = manifest_artifacts.get("json_path")
    artifact_root = Path(str(json_path)).parent if json_path else Path(bundle_path_value).parent
    return verify_audit_bundle_file(
        bundle_path,
        artifact_root=artifact_root,
        expected_bundle_hash=expected_bundle_hash,
        engine=engine,
    )


def verify_local_run_audit(
    engine: Engine,
    run_id: str,
    *,
    expected_bundle_hash: str | None = None,
) -> AuditVerificationReport:
    """Verify the persisted audit bundle for a local discovery run against the database."""
    with session_scope(engine) as session:
        run = LocalRunRepository(session).get(run_id)
        if run is None:
            return AuditVerificationReport(
                verified=False,
                subject_id=run_id,
                expected_bundle_hash=expected_bundle_hash,
                errors=[
                    AuditCheckError(
                        code="run_not_found",
                        message=f"local run not found: {run_id}",
                    )
                ],
            )
        bundle_path_value = run.audit_bundle_path
        report_json_path = run.report_json_path
    if not bundle_path_value:
        return AuditVerificationReport(
            verified=False,
            subject_id=run_id,
            expected_bundle_hash=expected_bundle_hash,
            errors=[
                AuditCheckError(
                    code="db_bundle_metadata_mismatch",
                    message=f"local run {run_id} has no persisted audit bundle",
                    location="db.audit",
                )
            ],
        )
    bundle_path = Path(bundle_path_value)
    artifact_root = Path(report_json_path).parent if report_json_path else bundle_path.parent
    return verify_audit_bundle_file(
        bundle_path,
        artifact_root=artifact_root,
        expected_bundle_hash=expected_bundle_hash,
        engine=engine,
    )
