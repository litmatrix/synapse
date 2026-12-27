"""Deterministic canonical run snapshots, diffs, and reproducibility checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from synapse.core.audit import canonical_json, sha256_json, sha256_text

DIFF_SCHEMA_VERSION: Literal["diff-v1"] = "diff-v1"

CONFIG_SECTIONS = frozenset({"config", "profile"})
EVIDENCE_SECTIONS = frozenset({"corpus", "papers", "documents", "claims", "citations", "evidence"})
DETERMINISTIC_OUTPUT_SECTIONS = frozenset(
    {"scores", "bridges", "bridge_paths", "communities", "patterns", "verification", "graph"}
)
MODEL_OUTPUT_SECTIONS = frozenset({"hypotheses", "protocol", "plans", "summary", "warnings"})
ALL_SECTIONS = (
    CONFIG_SECTIONS | EVIDENCE_SECTIONS | DETERMINISTIC_OUTPUT_SECTIONS | MODEL_OUTPUT_SECTIONS
)
SECTION_ORDER: dict[str, int] = {
    name: index
    for index, name in enumerate(
        (
            "config",
            "profile",
            "corpus",
            "papers",
            "documents",
            "claims",
            "citations",
            "evidence",
            "scores",
            "graph",
            "bridges",
            "bridge_paths",
            "communities",
            "patterns",
            "verification",
            "hypotheses",
            "protocol",
            "plans",
            "summary",
            "warnings",
        )
    )
}


class DiffError(Exception):
    """Diff/reproducibility error with a stable code."""

    def __init__(self, message: str, *, code: str = "diff_error") -> None:
        super().__init__(message)
        self.code = code


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DiffQuery(_StrictModel):
    """Bounds for deterministic run/report diff output."""

    max_entries: int = Field(default=500, ge=1, le=2000)
    max_value_chars: int = Field(default=500, ge=50, le=5000)
    include_artifact_changes: bool = True


class DiffSubject(_StrictModel):
    kind: Literal["pipeline_run", "local_run"]
    id: str
    label: str = ""
    status: str = "completed"


class CanonicalSnapshot(_StrictModel):
    """Normalized, volatile-free snapshot used for deterministic comparison."""

    subject_kind: Literal["pipeline_run", "local_run"]
    subject_id: str
    label: str = ""
    status: str = "completed"
    config_fingerprint: str | None = None
    corpus_hash: str | None = None
    sections: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, dict[str, Any]] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class DiffEntry(_StrictModel):
    category: Literal["config", "evidence", "model_output"]
    section: str
    path: str
    change: Literal["added", "removed", "changed"]
    before: Any | None = None
    after: Any | None = None
    before_truncated: bool = False
    after_truncated: bool = False
    before_sha256: str | None = None
    after_sha256: str | None = None
    deterministic: bool = False


class DiffCounts(_StrictModel):
    total: int = 0
    available: int = 0
    config: int = 0
    evidence: int = 0
    model_output: int = 0
    artifacts: int = 0
    added: int = 0
    removed: int = 0
    changed: int = 0
    sections: dict[str, int] = Field(default_factory=dict)


class ArtifactChecksumChange(_StrictModel):
    role: str
    change: Literal["added", "removed", "changed"]
    left_sha256: str | None = None
    right_sha256: str | None = None
    left_bytes: int | None = None
    right_bytes: int | None = None


class DiffDigestSet(_StrictModel):
    config_fingerprint: str | None = None
    corpus_hash: str | None = None
    evidence_digest: str
    deterministic_output_digest: str
    model_output_digest: str
    snapshot_hash: str
    section_hashes: dict[str, str] = Field(default_factory=dict)


class DiffHashes(_StrictModel):
    left: DiffDigestSet
    right: DiffDigestSet


ReproducibilityStatus = Literal[
    "identical",
    "expected_config_change",
    "expected_evidence_change",
    "model_output_variance",
    "unexpected_drift",
    "indeterminate",
]


class ReproducibilityAssessment(_StrictModel):
    status: ReproducibilityStatus
    expected_differences: bool = False
    deterministically_reproducible: bool | None = None
    config_changed: bool = False
    corpus_changed: bool = False
    evidence_changed: bool = False
    deterministic_output_changed: bool = False
    model_output_changed: bool = False
    unexpected_differences: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class DiffReport(_StrictModel):
    schema_version: Literal["diff-v1"] = DIFF_SCHEMA_VERSION
    subject_kind: Literal["pipeline_run", "local_run"]
    left: DiffSubject
    right: DiffSubject
    reproducibility: ReproducibilityAssessment
    hashes: DiffHashes
    config_changes: list[DiffEntry] = Field(default_factory=list)
    evidence_changes: list[DiffEntry] = Field(default_factory=list)
    model_output_changes: list[DiffEntry] = Field(default_factory=list)
    artifact_changes: list[ArtifactChecksumChange] = Field(default_factory=list)
    counts: DiffCounts = Field(default_factory=DiffCounts)
    truncated: bool = False
    truncation_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


def _section_category(section: str) -> Literal["config", "evidence", "model_output"]:
    if section in CONFIG_SECTIONS:
        return "config"
    if section in EVIDENCE_SECTIONS:
        return "evidence"
    return "model_output"


def _section_deterministic(section: str) -> bool:
    return section in DETERMINISTIC_OUTPUT_SECTIONS


def _section_values(
    snapshot: CanonicalSnapshot,
    section_names: Sequence[str] | frozenset[str],
) -> dict[str, Any]:
    sections = snapshot.sections
    return {name: sections.get(name, {}) for name in sorted(section_names)}


def snapshot_digests(snapshot: CanonicalSnapshot) -> DiffDigestSet:
    sections = snapshot.sections
    present_sections = {
        key: value for key, value in sorted(sections.items()) if key in ALL_SECTIONS
    }
    section_hashes = {key: sha256_json(value) for key, value in sorted(present_sections.items())}
    evidence_digest = sha256_json(_section_values(snapshot, EVIDENCE_SECTIONS))
    deterministic_output_digest = sha256_json(
        _section_values(snapshot, DETERMINISTIC_OUTPUT_SECTIONS)
    )
    model_output_names = MODEL_OUTPUT_SECTIONS - DETERMINISTIC_OUTPUT_SECTIONS
    model_output_digest = sha256_json(_section_values(snapshot, model_output_names))
    snapshot_hash = sha256_json(
        {
            "subject_kind": snapshot.subject_kind,
            "config_fingerprint": snapshot.config_fingerprint,
            "corpus_hash": snapshot.corpus_hash,
            "sections": present_sections,
        }
    )
    return DiffDigestSet(
        config_fingerprint=snapshot.config_fingerprint,
        corpus_hash=snapshot.corpus_hash,
        evidence_digest=evidence_digest,
        deterministic_output_digest=deterministic_output_digest,
        model_output_digest=model_output_digest,
        snapshot_hash=snapshot_hash,
        section_hashes=section_hashes,
    )


_MISSING = object()


def _format_path(parent: str, key: str) -> str:
    if key and all(character.isalnum() or character in {"_", "-"} for character in key):
        return f"{parent}.{key}" if parent else key
    safe_key = key.replace("]", "\\]")
    return f"{parent}[{safe_key}]"


def _bounded_value(
    value: Any,
    max_value_chars: int,
) -> tuple[Any, bool, str]:
    serialized = canonical_json(value)
    digest = sha256_text(serialized)
    if len(serialized) <= max_value_chars:
        return value, False, digest
    return serialized[:max_value_chars], True, digest


def _values_equal(left: Any, right: Any) -> bool:
    return canonical_json(left) == canonical_json(right)


def _diff_value(
    *,
    before: Any,
    after: Any,
    section: str,
    path: str,
    deterministic: bool,
    max_value_chars: int,
    entries: list[DiffEntry],
) -> None:
    if before is _MISSING:
        bounded, truncated, digest = _bounded_value(after, max_value_chars)
        entries.append(
            DiffEntry(
                category=_section_category(section),
                section=section,
                path=path,
                change="added",
                after=bounded,
                after_truncated=truncated,
                after_sha256=digest,
                deterministic=deterministic,
            )
        )
        return
    if after is _MISSING:
        bounded, truncated, digest = _bounded_value(before, max_value_chars)
        entries.append(
            DiffEntry(
                category=_section_category(section),
                section=section,
                path=path,
                change="removed",
                before=bounded,
                before_truncated=truncated,
                before_sha256=digest,
                deterministic=deterministic,
            )
        )
        return
    if isinstance(before, Mapping) and isinstance(after, Mapping):
        keys = sorted({str(key) for key in before} | {str(key) for key in after})
        for key in keys:
            _diff_value(
                before=before.get(key, _MISSING),
                after=after.get(key, _MISSING),
                section=section,
                path=_format_path(path, key),
                deterministic=deterministic,
                max_value_chars=max_value_chars,
                entries=entries,
            )
        return
    if _values_equal(before, after):
        return
    bounded_before, before_truncated, before_digest = _bounded_value(before, max_value_chars)
    bounded_after, after_truncated, after_digest = _bounded_value(after, max_value_chars)
    entries.append(
        DiffEntry(
            category=_section_category(section),
            section=section,
            path=path,
            change="changed",
            before=bounded_before,
            after=bounded_after,
            before_truncated=before_truncated,
            after_truncated=after_truncated,
            before_sha256=before_digest,
            after_sha256=after_digest,
            deterministic=deterministic,
        )
    )


def _entry_sort_key(entry: DiffEntry) -> tuple[int, str, str]:
    return (
        SECTION_ORDER.get(entry.section, len(SECTION_ORDER)),
        entry.path,
        entry.change,
    )


def _diff_artifacts(
    left: Mapping[str, Mapping[str, Any]],
    right: Mapping[str, Mapping[str, Any]],
) -> list[ArtifactChecksumChange]:
    roles = sorted(set(left) | set(right))
    changes: list[ArtifactChecksumChange] = []
    for role in roles:
        left_info = left.get(role)
        right_info = right.get(role)
        if left_info is None and right_info is None:
            continue
        left_sha = str(left_info.get("sha256")) if left_info and left_info.get("sha256") else None
        right_sha = (
            str(right_info.get("sha256")) if right_info and right_info.get("sha256") else None
        )
        left_bytes = (
            int(left_info["bytes"])
            if left_info and isinstance(left_info.get("bytes"), int)
            else None
        )
        right_bytes = (
            int(right_info["bytes"])
            if right_info and isinstance(right_info.get("bytes"), int)
            else None
        )
        if left_info is None:
            change: Literal["added", "removed", "changed"] = "added"
        elif right_info is None:
            change = "removed"
        elif left_sha == right_sha and left_bytes == right_bytes:
            continue
        else:
            change = "changed"
        changes.append(
            ArtifactChecksumChange(
                role=role,
                change=change,
                left_sha256=left_sha,
                right_sha256=right_sha,
                left_bytes=left_bytes,
                right_bytes=right_bytes,
            )
        )
    return changes


def diff_snapshots(
    left: CanonicalSnapshot,
    right: CanonicalSnapshot,
    query: DiffQuery | None = None,
) -> DiffReport:
    """Diff two canonical snapshots and assess deterministic reproducibility."""
    resolved = query or DiffQuery()
    if left.subject_kind != right.subject_kind:
        raise DiffError(
            f"cannot diff {left.subject_kind} against {right.subject_kind}",
            code="run_kind_mismatch",
        )
    left_digests = snapshot_digests(left)
    right_digests = snapshot_digests(right)
    warnings = sorted(set(left.warnings) | set(right.warnings))
    sections = sorted(set(left.sections) | set(right.sections))
    raw_entries: list[DiffEntry] = []
    for section in sections:
        before = left.sections.get(section, _MISSING)
        after = right.sections.get(section, _MISSING)
        if before is _MISSING and after is _MISSING:
            continue
        if not isinstance(before, Mapping) and before is not _MISSING:
            raise DiffError(
                f"snapshot section {section!r} must be an object",
                code="invalid_snapshot_section",
            )
        if not isinstance(after, Mapping) and after is not _MISSING:
            raise DiffError(
                f"snapshot section {section!r} must be an object",
                code="invalid_snapshot_section",
            )
        _diff_value(
            before={} if before is _MISSING else before,
            after={} if after is _MISSING else after,
            section=section,
            path=section,
            deterministic=_section_deterministic(section),
            max_value_chars=resolved.max_value_chars,
            entries=raw_entries,
        )
    raw_entries.sort(key=_entry_sort_key)
    available = len(raw_entries)
    entries = raw_entries
    truncation_reasons: list[str] = []
    if len(entries) > resolved.max_entries:
        entries = entries[: resolved.max_entries]
        truncation_reasons.append("max_entries")
    config_changes = [entry for entry in entries if entry.category == "config"]
    evidence_changes = [entry for entry in entries if entry.category == "evidence"]
    model_output_changes = [entry for entry in entries if entry.category == "model_output"]
    artifact_changes = (
        _diff_artifacts(left.artifacts, right.artifacts)
        if resolved.include_artifact_changes
        else []
    )

    config_changed = (
        left_digests.config_fingerprint != right_digests.config_fingerprint
        or left_digests.section_hashes.get("config", sha256_json({}))
        != right_digests.section_hashes.get("config", sha256_json({}))
        or left_digests.section_hashes.get("profile", sha256_json({}))
        != right_digests.section_hashes.get("profile", sha256_json({}))
    )
    corpus_changed = (
        left_digests.corpus_hash != right_digests.corpus_hash
        or left_digests.section_hashes.get("corpus", sha256_json({}))
        != right_digests.section_hashes.get("corpus", sha256_json({}))
    )
    evidence_changed = (
        corpus_changed or left_digests.evidence_digest != right_digests.evidence_digest
    )
    deterministic_output_changed = (
        left_digests.deterministic_output_digest != right_digests.deterministic_output_digest
    )
    model_output_changed = left_digests.model_output_digest != right_digests.model_output_digest
    notes: list[str] = []
    unexpected: list[str] = []
    if left_digests.config_fingerprint is None or right_digests.config_fingerprint is None:
        status: ReproducibilityStatus = "indeterminate"
        notes.append("missing config fingerprint on one or both snapshots")
    elif left_digests.corpus_hash is None or right_digests.corpus_hash is None:
        status = "indeterminate"
        notes.append("missing corpus hash on one or both snapshots")
    elif config_changed:
        status = "expected_config_change"
        notes.append("scientific config fingerprint changed; output differences are expected")
    elif evidence_changed:
        status = "expected_evidence_change"
        notes.append("corpus or evidence digest changed with the same scientific config")
    elif deterministic_output_changed:
        status = "unexpected_drift"
        changed_sections = sorted(
            section
            for section in DETERMINISTIC_OUTPUT_SECTIONS
            if left_digests.section_hashes.get(section, sha256_json({}))
            != right_digests.section_hashes.get(section, sha256_json({}))
        )
        unexpected = changed_sections
        notes.append(
            "deterministic output drift with identical config and evidence: "
            + ", ".join(changed_sections)
        )
    elif model_output_changed:
        status = "model_output_variance"
        notes.append("LLM-generated output changed while deterministic outputs match")
    else:
        status = "identical"
    expected_differences = status in {"expected_config_change", "expected_evidence_change"}
    deterministically_reproducible: bool | None
    if status in {"identical", "model_output_variance"}:
        deterministically_reproducible = True
    elif status == "unexpected_drift":
        deterministically_reproducible = False
    else:
        deterministically_reproducible = None
    assessment = ReproducibilityAssessment(
        status=status,
        expected_differences=expected_differences,
        deterministically_reproducible=deterministically_reproducible,
        config_changed=config_changed,
        corpus_changed=corpus_changed,
        evidence_changed=evidence_changed,
        deterministic_output_changed=deterministic_output_changed,
        model_output_changed=model_output_changed,
        unexpected_differences=unexpected,
        notes=notes,
    )
    section_counts: dict[str, int] = {}
    for entry in entries:
        section_counts[entry.section] = section_counts.get(entry.section, 0) + 1
    counts = DiffCounts(
        total=len(entries),
        available=available,
        config=len(config_changes),
        evidence=len(evidence_changes),
        model_output=len(model_output_changes),
        artifacts=len(artifact_changes),
        added=sum(1 for entry in entries if entry.change == "added"),
        removed=sum(1 for entry in entries if entry.change == "removed"),
        changed=sum(1 for entry in entries if entry.change == "changed"),
        sections=dict(sorted(section_counts.items())),
    )
    issues: list[str] = []
    return DiffReport(
        subject_kind=left.subject_kind,
        left=DiffSubject(
            kind=left.subject_kind,
            id=left.subject_id,
            label=left.label or left.subject_id,
            status=left.status,
        ),
        right=DiffSubject(
            kind=right.subject_kind,
            id=right.subject_id,
            label=right.label or right.subject_id,
            status=right.status,
        ),
        reproducibility=assessment,
        hashes=DiffHashes(left=left_digests, right=right_digests),
        config_changes=config_changes,
        evidence_changes=evidence_changes,
        model_output_changes=model_output_changes,
        artifact_changes=artifact_changes,
        counts=counts,
        truncated=bool(truncation_reasons),
        truncation_reasons=truncation_reasons,
        warnings=warnings,
        issues=issues,
    )
