"""Deterministic collection/project corpus scope models and fingerprints."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

COLLECTION_SCOPE_SCHEMA_VERSION: Literal["collection-scope-v1"] = "collection-scope-v1"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CollectionScopeMember(_StrictModel):
    """One snapshotted collection member at run start."""

    paper_id: int
    source: str
    source_id: str
    pmid: str | None = None
    doi: str | None = None
    content_hash: str
    is_local_document: bool = False
    document_id: int | None = None
    document_content_sha256: str | None = None
    position: int = 0

    def hash_payload(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "source": self.source,
            "source_id": self.source_id,
            "pmid": self.pmid,
            "doi": self.doi,
            "content_hash": self.content_hash,
            "is_local_document": self.is_local_document,
            "document_id": self.document_id,
            "document_content_sha256": self.document_content_sha256,
        }


class CollectionScopeSnapshot(_StrictModel):
    """Immutable opt-in collection/project corpus scope provenance."""

    schema_version: Literal["collection-scope-v1"] = COLLECTION_SCOPE_SCHEMA_VERSION
    entry_point: Literal["collection_id", "project_id"]
    collection_id: str
    collection_kind: str
    collection_name: str
    members: list[CollectionScopeMember] = Field(default_factory=list)
    eligible_pmids: list[str] = Field(default_factory=list)
    local_document_ids: list[int] = Field(default_factory=list)
    excluded_paper_ids: list[int] = Field(default_factory=list)
    membership_hash: str
    scope_fingerprint: str
    warnings: list[str] = Field(default_factory=list)

    @property
    def member_count(self) -> int:
        return len(self.members)

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "entry_point": self.entry_point,
            "collection_id": self.collection_id,
            "collection_kind": self.collection_kind,
            "membership_hash": self.membership_hash,
            "scope_fingerprint": self.scope_fingerprint,
        }

    def provenance_payload(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["member_count"] = self.member_count
        return payload


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def compute_membership_hash(members: Sequence[CollectionScopeMember]) -> str:
    ordered = sorted(
        members,
        key=lambda member: (
            member.paper_id,
            member.source,
            member.source_id,
            member.document_id if member.document_id is not None else -1,
        ),
    )
    return sha256_json([member.hash_payload() for member in ordered])


def compute_scope_fingerprint(
    *,
    collection_id: str,
    collection_kind: str,
    membership_hash: str,
    entry_point: Literal["collection_id", "project_id"] = "collection_id",
) -> str:
    return sha256_json(
        {
            "schema_version": COLLECTION_SCOPE_SCHEMA_VERSION,
            "entry_point": entry_point,
            "collection_id": collection_id,
            "collection_kind": collection_kind,
            "membership_hash": membership_hash,
        }
    )


def build_collection_scope_snapshot(
    *,
    entry_point: Literal["collection_id", "project_id"],
    collection_id: str,
    collection_kind: str,
    collection_name: str,
    members: Sequence[CollectionScopeMember],
    eligible_pmids: Sequence[str],
    local_document_ids: Sequence[int],
    excluded_paper_ids: Sequence[int],
    warnings: Sequence[str] = (),
) -> CollectionScopeSnapshot:
    member_list = list(members)
    membership_hash = compute_membership_hash(member_list)
    fingerprint = compute_scope_fingerprint(
        collection_id=collection_id,
        collection_kind=collection_kind,
        membership_hash=membership_hash,
        entry_point=entry_point,
    )
    return CollectionScopeSnapshot(
        entry_point=entry_point,
        collection_id=collection_id,
        collection_kind=collection_kind,
        collection_name=collection_name,
        members=member_list,
        eligible_pmids=list(dict.fromkeys(str(pmid) for pmid in eligible_pmids if str(pmid))),
        local_document_ids=list(dict.fromkeys(int(doc_id) for doc_id in local_document_ids)),
        excluded_paper_ids=sorted({int(paper_id) for paper_id in excluded_paper_ids}),
        membership_hash=membership_hash,
        scope_fingerprint=fingerprint,
        warnings=list(dict.fromkeys(str(warning) for warning in warnings)),
    )


def collection_scope_from_mapping(
    value: Mapping[str, Any] | None,
) -> CollectionScopeSnapshot | None:
    if value is None:
        return None
    payload = {key: value[key] for key in CollectionScopeSnapshot.model_fields if key in value}
    return CollectionScopeSnapshot.model_validate(payload)


def scope_from_mapping(value: Mapping[str, Any] | None) -> CollectionScopeSnapshot | None:
    return collection_scope_from_mapping(value)
