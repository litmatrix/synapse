"""Resolve collection/project corpus scopes from the library database."""

from __future__ import annotations

from typing import Literal

from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from synapse.core.corpus_scope import (
    CollectionScopeMember,
    CollectionScopeSnapshot,
    build_collection_scope_snapshot,
)
from synapse.db.base import CollectionKind
from synapse.db.engine import session_scope
from synapse.db.repositories import CollectionRepository, IngestionRepository

ScopePurpose = Literal["pipeline", "local"]


def resolve_collection_scope_in_session(
    session: Session,
    *,
    collection_id: str | None = None,
    project_id: str | None = None,
    purpose: ScopePurpose,
) -> CollectionScopeSnapshot:
    if (collection_id is None) == (project_id is None):
        raise ValueError("provide exactly one of collection_id or project_id")
    entry_point: Literal["collection_id", "project_id"] = (
        "project_id" if project_id is not None else "collection_id"
    )
    target_id = str(project_id if project_id is not None else collection_id)
    repo = CollectionRepository(session)
    collection = repo.get(target_id)
    if collection is None:
        label = "project" if entry_point == "project_id" else "collection"
        raise LookupError(f"{label} not found: {target_id}")
    if collection.archived_at is not None:
        raise ValueError(f"collection is archived: {target_id}")
    if entry_point == "project_id" and collection.kind is not CollectionKind.PROJECT:
        raise ValueError(f"project_id does not reference a project collection: {target_id}")

    rows = repo.list_paper_rows(target_id)
    ingestion = IngestionRepository(session)
    members: list[CollectionScopeMember] = []
    eligible_pmids: list[str] = []
    local_document_ids: list[int] = []
    excluded_paper_ids: list[int] = []
    manual_excluded: list[int] = []
    non_local_excluded: list[int] = []
    missing_pmid_excluded: list[int] = []

    for membership, _saved, paper in rows:
        job = ingestion.get_completed_by_document_id(paper.id)
        is_local_document = job is not None
        source = paper.source.value if hasattr(paper.source, "value") else str(paper.source)
        pmid: str | None = paper.pmid
        if pmid is None and source == "pubmed" and paper.source_id:
            pmid = paper.source_id
        pmid = pmid.strip() if isinstance(pmid, str) and pmid.strip() else None
        member = CollectionScopeMember(
            paper_id=paper.id,
            source=source,
            source_id=paper.source_id,
            pmid=pmid,
            doi=paper.doi,
            content_hash=paper.content_hash,
            is_local_document=is_local_document,
            document_id=paper.id if is_local_document else None,
            document_content_sha256=job.content_sha256 if job is not None else None,
            position=int(membership.position),
        )
        members.append(member)
        if pmid is not None:
            eligible_pmids.append(pmid)
        if is_local_document:
            local_document_ids.append(paper.id)
        if purpose == "pipeline":
            if is_local_document:
                excluded_paper_ids.append(paper.id)
                manual_excluded.append(paper.id)
            elif pmid is None:
                excluded_paper_ids.append(paper.id)
                missing_pmid_excluded.append(paper.id)
        elif purpose == "local" and not is_local_document:
            excluded_paper_ids.append(paper.id)
            non_local_excluded.append(paper.id)

    warnings: list[str] = []
    if purpose == "pipeline":
        if manual_excluded:
            warnings.append(
                f"collection_scope_manual_documents_excluded:{len(set(manual_excluded))}"
            )
        if missing_pmid_excluded:
            warnings.append(
                f"collection_scope_missing_pmid_papers_excluded:{len(set(missing_pmid_excluded))}"
            )
        if not eligible_pmids:
            raise ValueError(
                "collection scope has no PubMed-eligible saved papers for a pipeline run"
            )
    else:
        if non_local_excluded:
            warnings.append(
                f"collection_scope_non_local_papers_ignored:{len(set(non_local_excluded))}"
            )
        if not local_document_ids:
            raise ValueError(
                "collection scope has no completed uploaded documents for local discovery"
            )

    return build_collection_scope_snapshot(
        entry_point=entry_point,
        collection_id=collection.id,
        collection_kind=collection.kind.value,
        collection_name=collection.name,
        members=members,
        eligible_pmids=eligible_pmids,
        local_document_ids=local_document_ids,
        excluded_paper_ids=excluded_paper_ids,
        warnings=warnings,
    )


def resolve_collection_scope(
    engine: Engine,
    *,
    collection_id: str | None = None,
    project_id: str | None = None,
    purpose: ScopePurpose,
) -> CollectionScopeSnapshot:
    with session_scope(engine) as session:
        return resolve_collection_scope_in_session(
            session,
            collection_id=collection_id,
            project_id=project_id,
            purpose=purpose,
        )
