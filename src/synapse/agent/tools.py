"""Bounded agent tool handlers over existing Synapse services."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from sqlalchemy import func, or_, select

from synapse.agent.catalog import ToolSpec
from synapse.agent.errors import AgentError
from synapse.agent.limits import decode_cursor, encode_cursor, truncate_text
from synapse.agent.schemas import (
    AddPaperToCollectionInput,
    AgentAckV1,
    AuditVerificationViewV1,
    BridgePathListPageV1,
    ClaimEvidenceViewV1,
    ClaimListPageV1,
    ClaimSummaryViewV1,
    CollectionListPageV1,
    CommunityListPageV1,
    CreateCollectionInput,
    CreateNoteInput,
    CreateTagInput,
    DiffRunsInput,
    DiffViewV1,
    DossierContentViewV1,
    FindPatternsInput,
    GetBridgePathsInput,
    GetClaimEvidenceInput,
    GetCollectionInput,
    GetCommunitiesInput,
    GetDossierInput,
    GetEvidenceTrailInput,
    GetLocalDocumentInput,
    GetPaperInput,
    GetRunInput,
    GetValidationPlanInput,
    LinkRunInput,
    ListClaimsInput,
    ListCollectionsInput,
    ListLocalDocumentsInput,
    ListNotesInput,
    ListRunsInput,
    ListSavedPapersInput,
    ListTagsInput,
    LocalDocumentDetailViewV1,
    LocalDocumentListPageV1,
    NoteListPageV1,
    PaperChunkViewV1,
    PaperDetailViewV1,
    PaperListPageV1,
    PaperSummaryViewV1,
    PatternListPageV1,
    RunDetailViewV1,
    RunListPageV1,
    RunLocalDiscoveryInput,
    RunLocalDiscoveryOutput,
    RunPipelineInput,
    RunPipelineOutput,
    RunSummaryViewV1,
    SavedPaperListPageV1,
    SavePaperInput,
    SearchPapersInput,
    TagCollectionInput,
    TagListPageV1,
    TagSavedPaperInput,
    UpdateCollectionInput,
    UpdateNoteInput,
    ValidationPlanViewV1,
    ValidationVerificationViewV1,
    VerifyRunAuditInput,
    VerifyValidationPlanInput,
)
from synapse.clients.llm import LLMClient
from synapse.core.bridge_paths import BridgePath
from synapse.core.communities import Community
from synapse.core.validation import StructuredValidationPlan
from synapse.core.validation import verify_validation_plan as run_validation_plan_verification
from synapse.db.base import PaperSource
from synapse.db.engine import session_scope
from synapse.db.models import (
    ClaimEvidence,
    CollectionPaper,
    DocumentChunk,
    DocumentClaim,
    LocalRun,
    Paper,
    Run,
    SavedPaper,
)
from synapse.db.repositories import (
    CollectionRepository,
    NoteRepository,
    PaperRepository,
    SavedPaperRepository,
    TagRepository,
)
from synapse.domains.base import DocumentChunk as DocumentChunkModel
from synapse.domains.base import DocumentSection as DocumentSectionModel
from synapse.domains.base import EvidenceSpan, SourceReference, StoredClaim, StoredConcept
from synapse.domains.registry import resolve_domain_profile
from synapse.services.audit import AuditService
from synapse.services.dashboard import RunRequest
from synapse.services.evidence_trail import EvidenceTrailQuery, EvidenceTrailView
from synapse.services.library import (
    CollectionCreate,
    CollectionDetail,
    CollectionPaperSummary,
    CollectionRunSummary,
    CollectionSummary,
    CollectionUpdate,
    NoteCreate,
    NoteSummary,
    NoteUpdate,
    SavedPaperSummary,
    TagCreate,
    TagSummary,
)
from synapse.services.local_corpus import (
    LocalCorpusError,
    LocalCorpusService,
    LocalDocumentSummary,
)

if TYPE_CHECKING:
    from synapse.agent.runtime import AgentRuntime


# --- Generic helpers ---------------------------------------------------------


def _filters(payload: Any, exclude: set[str] | None = None) -> dict[str, Any]:
    excluded = {"cursor", "limit", *(exclude or set())}
    return cast(dict[str, Any], payload.model_dump(mode="json", exclude=excluded))


def _page_by_key(
    items: Sequence[Any],
    *,
    tool: str,
    payload: Any,
    key_fn: Any,
    limit: int,
) -> tuple[list[Any], str | None, bool]:
    cursor_key = decode_cursor(
        payload.cursor,
        tool=tool,
        filters=_filters(payload, {"cursor"}),
    )
    if cursor_key is not None:
        items = [item for item in items if list(key_fn(item)) > cursor_key]
    page = list(items[: limit + 1])
    has_more = len(page) > limit
    page = page[:limit]
    next_cursor = (
        encode_cursor(
            tool=tool,
            key=list(key_fn(page[-1])),
            filters=_filters(payload, {"cursor"}),
        )
        if has_more and page
        else None
    )
    return page, next_cursor, has_more


def _page_by_index(
    items: Sequence[Any],
    *,
    tool: str,
    payload: Any,
    limit: int,
) -> tuple[list[Any], str | None, bool]:
    cursor_key = decode_cursor(
        payload.cursor,
        tool=tool,
        filters=_filters(payload, {"cursor"}),
    )
    offset = int(cursor_key[0]) if cursor_key else 0
    page = list(items[offset : offset + limit])
    next_offset = offset + len(page)
    has_more = next_offset < len(items)
    next_cursor = (
        encode_cursor(
            tool=tool,
            key=[next_offset],
            filters=_filters(payload, {"cursor"}),
        )
        if has_more
        else None
    )
    return page, next_cursor, has_more


def _paper_summary(row: Paper) -> PaperSummaryViewV1:
    abstract, _ = truncate_text(row.abstract or "", 2000)
    return PaperSummaryViewV1(
        id=row.id,
        source=row.source.value if hasattr(row.source, "value") else str(row.source),
        source_id=row.source_id,
        pmid=row.pmid,
        doi=row.doi,
        title=row.title,
        abstract=abstract or None,
        authors=list(row.authors or []),
        mesh_terms=list(row.mesh_terms or []),
        journal=row.journal,
        pub_year=row.pub_year,
        content_hash=row.content_hash,
        fetched_at=row.fetched_at.isoformat(),
        created_at=row.created_at.isoformat(),
        updated_at=row.updated_at.isoformat(),
    )


def _claim_summary(row: DocumentClaim, *, evidence_count: int = 0) -> ClaimSummaryViewV1:
    quote, _ = truncate_text(row.evidence_quote, 500)
    claim_key = row.claim_key or (
        f"{row.subject_normalized}|{row.predicate}|{row.object_normalized}"
    )
    return ClaimSummaryViewV1(
        claim_id=row.id,
        document_id=row.document_id,
        claim_key=claim_key,
        subject=row.subject,
        predicate=row.predicate,
        object=row.object,
        polarity=row.polarity,
        confidence=row.confidence,
        chunk_index=row.chunk_index,
        evidence_quote=quote,
        qualifiers=list(row.qualifiers or []),
        evidence_count=evidence_count,
    )


def _truncate_spans(
    spans: Sequence[EvidenceSpan], max_chars: int
) -> tuple[list[EvidenceSpan], bool]:
    truncated = False
    result: list[EvidenceSpan] = []
    for span in spans[:10]:
        quote, did_truncate = truncate_text(span.quote, max_chars)
        truncated = truncated or did_truncate
        if did_truncate:
            result.append(span.model_copy(update={"quote": quote}))
        else:
            result.append(span)
    if len(spans) > 10:
        truncated = True
    return result, truncated


def _resolve_run_kind(
    runtime: AgentRuntime,
    run_id: str,
    kind: Literal["auto", "pipeline", "local"],
) -> Literal["pipeline", "local"]:
    with session_scope(runtime.engine) as session:
        has_pipeline = session.get(Run, run_id) is not None
        has_local = session.get(LocalRun, run_id) is not None
    if kind == "pipeline":
        if not has_pipeline:
            raise AgentError("run_not_found", f"run not found: {run_id}")
        return "pipeline"
    if kind == "local":
        if not has_local:
            raise AgentError("run_not_found", f"run not found: {run_id}")
        return "local"
    if has_pipeline:
        return "pipeline"
    if has_local:
        return "local"
    raise AgentError("run_not_found", f"run not found: {run_id}")


# --- Paper tools -------------------------------------------------------------


def search_papers(runtime: AgentRuntime, payload: SearchPapersInput) -> PaperListPageV1:
    saved_ids: set[int] = set()
    with session_scope(runtime.engine) as session:
        if payload.saved_only:
            saved_ids = set(session.scalars(select(SavedPaper.paper_id)))
        stmt = select(Paper)
        if payload.source is not None:
            stmt = stmt.where(Paper.source == payload.source)
        if payload.saved_only:
            if not saved_ids:
                return PaperListPageV1(items=[], next_cursor=None, truncated=False)
            stmt = stmt.where(Paper.id.in_(sorted(saved_ids)))
        rows = list(session.scalars(stmt.order_by(Paper.id)))
    cursor_key = decode_cursor(
        payload.cursor,
        tool="search_papers",
        filters=_filters(payload, {"cursor"}),
    )
    if cursor_key is not None:
        rows = [row for row in rows if [row.id] > cursor_key]
    query = payload.query.strip().casefold()
    if query:
        rows = [
            row
            for row in rows
            if query
            in " ".join(
                [
                    row.title or "",
                    row.abstract or "",
                    row.pmid or "",
                    row.doi or "",
                    row.source_id or "",
                    row.journal or "",
                ]
            ).casefold()
        ]
    page_rows = rows[: payload.limit + 1]
    has_more = len(page_rows) > payload.limit
    page_rows = page_rows[: payload.limit]
    next_cursor = (
        encode_cursor(
            tool="search_papers",
            key=[page_rows[-1].id],
            filters=_filters(payload, {"cursor"}),
        )
        if has_more and page_rows
        else None
    )
    return PaperListPageV1(
        items=[_paper_summary(row) for row in page_rows],
        next_cursor=next_cursor,
        truncated=has_more,
    )


def get_paper(runtime: AgentRuntime, payload: GetPaperInput) -> PaperDetailViewV1:
    with session_scope(runtime.engine) as session:
        paper = PaperRepository(session).get(payload.paper_id)
        if paper is None:
            raise AgentError("paper_not_found", f"paper not found: {payload.paper_id}")
        chunks = (
            list(
                session.scalars(
                    select(DocumentChunk)
                    .where(DocumentChunk.document_id == payload.paper_id)
                    .order_by(DocumentChunk.chunk_index)
                )
            )
            if payload.include_chunks
            else []
        )
    truncated = len(chunks) > payload.max_chunks
    chunk_views: list[PaperChunkViewV1] = []
    for chunk in chunks[: payload.max_chunks]:
        text, cut = truncate_text(chunk.text, payload.max_chunk_chars)
        truncated = truncated or cut
        chunk_views.append(
            PaperChunkViewV1(
                chunk_index=chunk.chunk_index,
                section_index=chunk.section_index,
                page=chunk.page,
                text=text,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
                truncated=cut,
            )
        )
    return PaperDetailViewV1(
        paper=_paper_summary(paper),
        chunks=chunk_views,
        truncated=truncated,
    )


# --- Local document and claim tools -----------------------------------------


def list_local_documents(
    runtime: AgentRuntime, payload: ListLocalDocumentsInput
) -> LocalDocumentListPageV1:
    items = sorted(runtime.local_corpus.list_documents(), key=lambda item: item.document_id)
    page, next_cursor, has_more = _page_by_key(
        items,
        tool="list_local_documents",
        payload=payload,
        key_fn=lambda item: [item.document_id],
        limit=payload.limit,
    )
    return LocalDocumentListPageV1(
        items=page,
        next_cursor=next_cursor,
        truncated=has_more,
    )


def get_local_document(
    runtime: AgentRuntime, payload: GetLocalDocumentInput
) -> LocalDocumentDetailViewV1:
    detail = runtime.local_corpus.get_document(payload.document_id)
    max_chars = payload.max_text_chars
    warnings = list(detail.warnings)
    truncated = False

    sections: list[DocumentSectionModel] = []
    for section in detail.sections[: payload.max_sections]:
        text, cut = truncate_text(section.text, max_chars)
        truncated = truncated or cut
        sections.append(section.model_copy(update={"text": text}))
    if len(detail.sections) > payload.max_sections:
        truncated = True
        warnings.append("sections_truncated")

    chunks: list[DocumentChunkModel] = []
    for chunk in detail.chunks[: payload.max_chunks]:
        text, cut = truncate_text(chunk.text, max_chars)
        truncated = truncated or cut
        chunks.append(chunk.model_copy(update={"text": text}))
    if len(detail.chunks) > payload.max_chunks:
        truncated = True
        warnings.append("chunks_truncated")

    references: list[SourceReference] = []
    for reference in detail.references[: payload.max_references]:
        raw_text, cut = truncate_text(reference.raw_text, max_chars)
        truncated = truncated or cut
        references.append(reference.model_copy(update={"raw_text": raw_text}))
    if len(detail.references) > payload.max_references:
        truncated = True

    concepts: list[StoredConcept] = []
    for concept in detail.concepts[: payload.max_concepts]:
        quotes = copy_quotes(concept.evidence_quotes, max_chars)
        concepts.append(concept.model_copy(update={"evidence_quotes": quotes}))
    if len(detail.concepts) > payload.max_concepts:
        truncated = True

    claims: list[StoredClaim] = []
    for claim in detail.claims[: payload.max_claims]:
        quote, cut = truncate_text(claim.evidence_quote, max_chars)
        evidence, evidence_cut = _truncate_spans(claim.evidence, max_chars)
        truncated = truncated or cut or evidence_cut
        claims.append(claim.model_copy(update={"evidence_quote": quote, "evidence": evidence}))
    if len(detail.claims) > payload.max_claims:
        truncated = True
    return LocalDocumentDetailViewV1(
        document=LocalDocumentSummary.model_validate(
            detail.model_dump(include=set(LocalDocumentSummary.model_fields))
        ),
        sections=sections,
        chunks=chunks,
        references=references,
        concepts=concepts,
        claims=claims,
        truncated=truncated,
        warnings=warnings,
    )


def copy_quotes(quotes: Sequence[dict[str, Any]], max_chars: int) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for quote in quotes[:5]:
        copied = dict(quote)
        for key in ("quote", "text", "excerpt"):
            value = copied.get(key)
            if isinstance(value, str):
                copied[key] = truncate_text(value, max_chars)[0]
        result.append(copied)
    return result


def list_claims(runtime: AgentRuntime, payload: ListClaimsInput) -> ClaimListPageV1:
    with session_scope(runtime.engine) as session:
        stmt = select(DocumentClaim)
        if payload.document_id is not None:
            stmt = stmt.where(DocumentClaim.document_id == payload.document_id)
        if payload.query:
            needle = f"%{payload.query.strip()}%"
            stmt = stmt.where(
                or_(
                    DocumentClaim.subject.ilike(needle),
                    DocumentClaim.predicate.ilike(needle),
                    DocumentClaim.object.ilike(needle),
                    DocumentClaim.evidence_quote.ilike(needle),
                )
            )
        rows = list(session.scalars(stmt.order_by(DocumentClaim.id)))
        counts = {
            int(claim_id): int(count)
            for claim_id, count in session.execute(
                select(ClaimEvidence.claim_id, func.count())
                .where(ClaimEvidence.claim_id.in_([row.id for row in rows]))
                .group_by(ClaimEvidence.claim_id)
            ).all()
        }
    cursor_key = decode_cursor(
        payload.cursor,
        tool="list_claims",
        filters=_filters(payload, {"cursor"}),
    )
    if cursor_key is not None:
        rows = [row for row in rows if [row.id] > cursor_key]
    page_rows = rows[: payload.limit + 1]
    has_more = len(page_rows) > payload.limit
    page_rows = page_rows[: payload.limit]
    next_cursor = (
        encode_cursor(
            tool="list_claims",
            key=[page_rows[-1].id],
            filters=_filters(payload, {"cursor"}),
        )
        if has_more and page_rows
        else None
    )
    return ClaimListPageV1(
        items=[_claim_summary(row, evidence_count=counts.get(row.id, 0)) for row in page_rows],
        next_cursor=next_cursor,
        truncated=has_more,
    )


def get_claim_evidence(
    runtime: AgentRuntime, payload: GetClaimEvidenceInput
) -> ClaimEvidenceViewV1:
    with session_scope(runtime.engine) as session:
        claim = session.get(DocumentClaim, payload.claim_id)
        if claim is None:
            raise AgentError("not_found", f"claim not found: {payload.claim_id}")
        rows = list(
            session.scalars(
                select(ClaimEvidence)
                .where(ClaimEvidence.claim_id == payload.claim_id)
                .order_by(ClaimEvidence.id)
            )
        )
    spans: list[EvidenceSpan] = []
    truncated = len(rows) > 10
    all_verified = bool(rows)
    for row in rows[:10]:
        quote, cut = truncate_text(row.quote, payload.max_quote_chars)
        truncated = truncated or cut
        all_verified = all_verified and bool(row.verified)
        spans.append(
            EvidenceSpan(
                document_id=row.document_id,
                chunk_index=row.chunk_index,
                section_index=row.section_index,
                page=row.page,
                quote=quote,
                quote_hash=row.quote_hash,
                start_char=row.start_char,
                end_char=row.end_char,
                document_start_offset=row.document_start_offset,
                document_end_offset=row.document_end_offset,
                verification_method=row.verification_method,
                verified=row.verified,
            )
        )
    return ClaimEvidenceViewV1(
        claim=_claim_summary(claim, evidence_count=len(rows)),
        evidence=spans,
        all_verified=all_verified,
        truncated=truncated,
    )


# --- Run/report/evidence tools ----------------------------------------------


def list_runs(runtime: AgentRuntime, payload: ListRunsInput) -> RunListPageV1:
    items: list[RunSummaryViewV1] = []
    if payload.kind in {"all", "pipeline"}:
        for pipeline_item in runtime.dashboard.list_runs(limit=500):
            if payload.status is not None and pipeline_item.status != payload.status:
                continue
            items.append(
                RunSummaryViewV1(
                    kind="pipeline",
                    run_id=pipeline_item.run_id,
                    status=pipeline_item.status,
                    label=f"{pipeline_item.entity_a} -> {pipeline_item.entity_c}",
                    created_at=pipeline_item.created_at,
                    confidence_score=pipeline_item.confidence_score,
                    novelty_score=pipeline_item.novelty_score,
                    novelty_status=pipeline_item.novelty_status,
                    has_dossier=pipeline_item.has_dossier,
                    hypothesis_count=1 if pipeline_item.has_dossier else 0,
                    error=pipeline_item.error,
                    collection_scope=pipeline_item.collection_scope,
                )
            )
    if payload.kind in {"all", "local"}:
        for local_item in runtime.local_corpus.list_local_runs(limit=500):
            if payload.status is not None and local_item.status != payload.status:
                continue
            items.append(
                RunSummaryViewV1(
                    kind="local",
                    run_id=local_item.run_id,
                    status=local_item.status,
                    label=local_item.query,
                    created_at=local_item.created_at,
                    started_at=local_item.started_at,
                    finished_at=local_item.finished_at,
                    hypothesis_count=local_item.hypothesis_count,
                    pattern_count=local_item.pattern_count,
                    error=local_item.error,
                    collection_scope=local_item.collection_scope,
                )
            )
    items.sort(
        key=lambda item: (item.created_at or "", item.kind, item.run_id),
        reverse=True,
    )
    page, next_cursor, has_more = _page_by_key(
        items,
        tool="list_runs",
        payload=payload,
        key_fn=lambda item: [item.created_at or "", item.kind, item.run_id],
        limit=payload.limit,
    )
    return RunListPageV1(items=page, next_cursor=next_cursor, truncated=has_more)


def get_run(runtime: AgentRuntime, payload: GetRunInput) -> RunDetailViewV1:
    kind = _resolve_run_kind(runtime, payload.run_id, payload.kind)
    if kind == "pipeline":
        pipeline_detail = runtime.dashboard.get_run(payload.run_id)
        summary = pipeline_detail.summary
        with session_scope(runtime.engine) as session:
            run_row = session.get(Run, payload.run_id)
            has_audit = bool(run_row and run_row.audit_bundle_path)
        dossier_content: str | None = None
        dossier_truncated = False
        if payload.include_dossier and pipeline_detail.dossier is not None:
            dossier_content, dossier_truncated = truncate_text(
                pipeline_detail.dossier.model_dump_json(), payload.max_dossier_chars
            )
        return RunDetailViewV1(
            kind="pipeline",
            run_id=summary.run_id,
            status=summary.status,
            label=f"{summary.entity_a} -> {summary.entity_c}",
            created_at=summary.created_at,
            error=summary.error,
            confidence_score=summary.confidence_score,
            novelty_score=summary.novelty_score,
            novelty_status=summary.novelty_status,
            hypothesis_count=1 if pipeline_detail.dossier is not None else 0,
            warnings=list(pipeline_detail.retrieval_warnings),
            stages=dict(pipeline_detail.stages),
            has_dossier=pipeline_detail.dossier is not None,
            has_audit_bundle=has_audit,
            bridge_path_count=len(pipeline_detail.bridge_paths),
            dossier=dossier_content,
            dossier_truncated=dossier_truncated,
            collection_scope=summary.collection_scope,
        )
    local_detail = runtime.local_corpus.get_local_run(payload.run_id)
    report = local_detail.report
    dossier_content = None
    dossier_truncated = False
    if payload.include_dossier and report is not None:
        dossier_content, dossier_truncated = truncate_text(
            report.model_dump_json(), payload.max_dossier_chars
        )
    confidence = None
    if report is not None and report.hypotheses:
        confidence = max(hypothesis.confidence for hypothesis in report.hypotheses)
    return RunDetailViewV1(
        kind="local",
        run_id=local_detail.run_id,
        status=local_detail.status,
        label=local_detail.query,
        created_at=local_detail.created_at,
        started_at=local_detail.started_at,
        finished_at=local_detail.finished_at,
        error=local_detail.error,
        confidence_score=confidence,
        hypothesis_count=len(report.hypotheses) if report is not None else 0,
        pattern_count=len(report.patterns) if report is not None else 0,
        warnings=list(local_detail.warnings),
        has_dossier=report is not None,
        has_audit_bundle=bool(local_detail.audit_bundle_hash or local_detail.audit_bundle_path),
        bridge_path_count=len(report.bridge_paths) if report is not None else 0,
        dossier=dossier_content,
        dossier_truncated=dossier_truncated,
        collection_scope=local_detail.collection_scope,
    )


def get_dossier(runtime: AgentRuntime, payload: GetDossierInput) -> DossierContentViewV1:
    kind = _resolve_run_kind(runtime, payload.run_id, payload.kind)
    if kind == "pipeline":
        content = runtime.dashboard.get_dossier_json(payload.run_id)
    else:
        content = runtime.local_corpus.get_local_run_report_json(payload.run_id)
    bounded, truncated = truncate_text(content, payload.max_chars)
    return DossierContentViewV1(
        run_id=payload.run_id,
        kind=kind,
        content=bounded,
        truncated=truncated,
    )


def get_evidence_trail(runtime: AgentRuntime, payload: GetEvidenceTrailInput) -> Any:
    query = EvidenceTrailQuery(
        focus=payload.focus,
        focus_id=payload.focus_id,
        include_unverified=payload.include_unverified,
        max_roots=payload.max_roots,
        max_evidence_per_root=payload.max_evidence_per_root,
        max_total_records=payload.max_total_records,
        max_total_chars=payload.max_total_chars,
        max_quote_chars=payload.max_quote_chars,
        strict_dangling=payload.strict_dangling,
    )
    if payload.local:
        return runtime.local_corpus.get_evidence_trail(payload.run_id, query=query)
    return runtime.dashboard.get_evidence_trail(payload.run_id, query=query)


def find_patterns(runtime: AgentRuntime, payload: FindPatternsInput) -> PatternListPageV1:
    detail = runtime.local_corpus.get_local_run(payload.run_id)
    report = detail.report
    items = list(report.patterns) if report is not None else []
    if payload.kind != "all":
        items = [item for item in items if item.kind == payload.kind]
    page, next_cursor, has_more = _page_by_index(
        items, tool="find_patterns", payload=payload, limit=payload.limit
    )
    return PatternListPageV1(
        run_id=payload.run_id,
        items=page,
        next_cursor=next_cursor,
        truncated=has_more,
    )


def _resolve_local_flag(
    runtime: AgentRuntime, run_id: str, local: bool | None
) -> Literal["pipeline", "local"]:
    if local is True:
        return _resolve_run_kind(runtime, run_id, "local")
    if local is False:
        return _resolve_run_kind(runtime, run_id, "pipeline")
    return _resolve_run_kind(runtime, run_id, "auto")


def get_bridge_paths(runtime: AgentRuntime, payload: GetBridgePathsInput) -> BridgePathListPageV1:
    kind = _resolve_local_flag(runtime, payload.run_id, payload.local)
    items: list[BridgePath]
    if kind == "pipeline":
        items = list(runtime.dashboard.get_run(payload.run_id).bridge_paths)
    else:
        detail = runtime.local_corpus.get_local_run(payload.run_id)
        items = list(detail.report.bridge_paths) if detail.report is not None else []
    page, next_cursor, has_more = _page_by_index(
        items, tool="get_bridge_paths", payload=payload, limit=payload.limit
    )
    return BridgePathListPageV1(
        run_id=payload.run_id,
        items=page,
        next_cursor=next_cursor,
        truncated=has_more,
    )


def _manifest_communities(runtime: AgentRuntime, run_id: str) -> list[Community]:
    with session_scope(runtime.engine) as session:
        run = session.get(Run, run_id)
        if run is None:
            return []
        manifest = dict(run.manifest or {})
    raw: Any = manifest.get("communities")
    if raw is None:
        bridge_scoring = manifest.get("bridge_scoring")
        if isinstance(bridge_scoring, dict):
            raw = bridge_scoring.get("communities")
    if raw is None:
        universal = manifest.get("universal_graph")
        if isinstance(universal, dict):
            raw = universal.get("communities")
    if not isinstance(raw, list):
        return []
    communities: list[Community] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        validated: Community | None
        try:
            validated = Community.model_validate(item)
        except Exception:
            validated = None
        if validated is not None:
            communities.append(validated)
    return communities


def get_communities(runtime: AgentRuntime, payload: GetCommunitiesInput) -> CommunityListPageV1:
    kind = _resolve_local_flag(runtime, payload.run_id, payload.local)
    if kind == "pipeline":
        items = _manifest_communities(runtime, payload.run_id)
    else:
        detail = runtime.local_corpus.get_local_run(payload.run_id)
        items = list(detail.report.communities) if detail.report is not None else []
    page, next_cursor, has_more = _page_by_index(
        items, tool="get_communities", payload=payload, limit=payload.limit
    )
    return CommunityListPageV1(
        run_id=payload.run_id,
        items=page,
        next_cursor=next_cursor,
        truncated=has_more,
    )


def diff_runs(runtime: AgentRuntime, payload: DiffRunsInput) -> DiffViewV1:
    from synapse.services.diff import build_local_run_diff, build_pipeline_run_diff

    query = None
    if payload.max_entries != 500 or payload.max_value_chars != 500:
        from synapse.core.diff import DiffQuery

        query = DiffQuery(
            max_entries=payload.max_entries,
            max_value_chars=payload.max_value_chars,
        )
    if payload.local:
        report = build_local_run_diff(
            runtime.engine, payload.left_run_id, payload.right_run_id, query
        )
    else:
        report = build_pipeline_run_diff(
            runtime.engine, payload.left_run_id, payload.right_run_id, query
        )
    return DiffViewV1(report=report)


def verify_run_audit(
    runtime: AgentRuntime, payload: VerifyRunAuditInput
) -> AuditVerificationViewV1:
    service = AuditService(engine=runtime.engine, settings=runtime.settings)
    if payload.local:
        report = service.verify_local_run(
            payload.run_id, expected_bundle_hash=payload.expected_bundle_hash
        )
    else:
        report = service.verify_pipeline_run(
            payload.run_id, expected_bundle_hash=payload.expected_bundle_hash
        )
    return AuditVerificationViewV1(
        verified=report.verified,
        bundle_schema_version=report.schema_version,
        subject_id=report.subject_id,
        bundle_hash=report.bundle_hash,
        expected_bundle_hash=report.expected_bundle_hash,
        checks=list(report.checks),
        error_codes=list(report.error_codes),
        errors=[error.model_dump(mode="json") for error in report.errors],
    )


def get_validation_plan(
    runtime: AgentRuntime, payload: GetValidationPlanInput
) -> ValidationPlanViewV1:
    kind = _resolve_run_kind(runtime, payload.run_id, payload.kind)
    if kind == "pipeline":
        pipeline_detail = runtime.dashboard.get_run(payload.run_id)
        if pipeline_detail.dossier is None:
            return ValidationPlanViewV1(
                run_id=payload.run_id, kind="pipeline", plan_kind="none", plan=None
            )
        return ValidationPlanViewV1(
            run_id=payload.run_id,
            kind="pipeline",
            plan_kind="experimental_protocol",
            plan=pipeline_detail.dossier.experimental_protocol.model_dump(mode="json"),
        )
    local_detail = runtime.local_corpus.get_local_run(payload.run_id)
    report = local_detail.report
    if report is not None:
        for hypothesis in report.hypotheses:
            if hypothesis.structured_plan is not None:
                return ValidationPlanViewV1(
                    run_id=payload.run_id,
                    kind="local",
                    plan_kind="structured",
                    plan=hypothesis.structured_plan.model_dump(mode="json"),
                )
    return ValidationPlanViewV1(run_id=payload.run_id, kind="local", plan_kind="none", plan=None)


def verify_validation_plan_tool(
    runtime: AgentRuntime, payload: VerifyValidationPlanInput
) -> ValidationVerificationViewV1:
    profile = resolve_domain_profile(payload.domain_profile)
    report = run_validation_plan_verification(
        StructuredValidationPlan.model_validate(payload.plan.model_dump()),
        template=profile.validation,
        chain_length=payload.chain_length,
        allowed_pmids=payload.allowed_pmids,
        known_pmids=payload.known_pmids,
    )
    return ValidationVerificationViewV1(
        passed=report.passed,
        checked_pmids=list(report.checked_pmids),
        errors=[error.model_dump(mode="json") for error in report.errors],
    )


# --- Library read tools ------------------------------------------------------


def list_collections(runtime: AgentRuntime, payload: ListCollectionsInput) -> CollectionListPageV1:
    items = runtime.library.list_collections(
        include_archived=payload.include_archived,
        kind=payload.kind,
        limit=1000,
    )
    items.sort(key=lambda item: (item.created_at, item.id), reverse=True)
    page, next_cursor, has_more = _page_by_key(
        items,
        tool="list_collections",
        payload=payload,
        key_fn=lambda item: [item.created_at, item.id],
        limit=payload.limit,
    )
    return CollectionListPageV1(items=page, next_cursor=next_cursor, truncated=has_more)


def get_collection(runtime: AgentRuntime, payload: GetCollectionInput) -> CollectionDetail:
    detail = runtime.library.get_collection(payload.collection_id)
    return detail.model_copy(
        update={
            "papers": list(detail.papers[: payload.max_papers]),
            "tags": list(detail.tags[: payload.max_tags]),
            "notes": list(detail.notes[: payload.max_notes]),
            "runs": list(detail.runs[: payload.max_runs]),
        }
    )


def list_saved_papers(runtime: AgentRuntime, payload: ListSavedPapersInput) -> SavedPaperListPageV1:
    items = runtime.library.list_saved_papers(limit=1000)
    page, next_cursor, has_more = _page_by_key(
        items,
        tool="list_saved_papers",
        payload=payload,
        key_fn=lambda item: [item.saved_at, item.id],
        limit=payload.limit,
    )
    return SavedPaperListPageV1(items=page, next_cursor=next_cursor, truncated=has_more)


def list_tags(runtime: AgentRuntime, payload: ListTagsInput) -> TagListPageV1:
    items = runtime.library.list_tags()
    page, next_cursor, has_more = _page_by_key(
        items,
        tool="list_tags",
        payload=payload,
        key_fn=lambda item: [item.normalized_name, item.id],
        limit=payload.limit,
    )
    return TagListPageV1(items=page, next_cursor=next_cursor, truncated=has_more)


def list_notes(runtime: AgentRuntime, payload: ListNotesInput) -> NoteListPageV1:
    items = runtime.library.list_notes(
        collection_id=payload.collection_id,
        saved_paper_id=payload.saved_paper_id,
        run_id=payload.run_id,
        local_run_id=payload.local_run_id,
    )
    page, next_cursor, has_more = _page_by_key(
        items,
        tool="list_notes",
        payload=payload,
        key_fn=lambda item: [item.created_at, item.id],
        limit=payload.limit,
    )
    return NoteListPageV1(items=page, next_cursor=next_cursor, truncated=has_more)


# --- Library write tools -----------------------------------------------------


def create_collection(runtime: AgentRuntime, payload: CreateCollectionInput) -> Any:
    return runtime.library.create_collection(
        CollectionCreate(name=payload.name, kind=payload.kind, description=payload.description)
    )


def update_collection(runtime: AgentRuntime, payload: UpdateCollectionInput) -> Any:
    return runtime.library.update_collection(
        payload.collection_id,
        CollectionUpdate(
            name=payload.name,
            kind=payload.kind,
            description=payload.description,
        ),
    )


def save_paper(runtime: AgentRuntime, payload: SavePaperInput) -> Any:
    return runtime.library.save_paper(payload.paper_id)


def add_paper_to_collection(runtime: AgentRuntime, payload: AddPaperToCollectionInput) -> Any:
    return runtime.library.add_paper_to_collection(
        payload.collection_id,
        payload.paper_id,
        position=payload.position,
    )


def create_tag(runtime: AgentRuntime, payload: CreateTagInput) -> Any:
    return runtime.library.create_tag(TagCreate(name=payload.name, color=payload.color))


def tag_saved_paper(runtime: AgentRuntime, payload: TagSavedPaperInput) -> Any:
    return runtime.library.add_tag_to_saved_paper(
        payload.saved_paper_id, payload.tag_name, color=payload.color
    )


def tag_collection(runtime: AgentRuntime, payload: TagCollectionInput) -> Any:
    return runtime.library.add_tag_to_collection(
        payload.collection_id, payload.tag_name, color=payload.color
    )


def create_note(runtime: AgentRuntime, payload: CreateNoteInput) -> Any:
    return runtime.library.create_note(
        NoteCreate(
            body=payload.body,
            title=payload.title,
            collection_id=payload.collection_id,
            saved_paper_id=payload.saved_paper_id,
            run_id=payload.run_id,
            local_run_id=payload.local_run_id,
        )
    )


def update_note(runtime: AgentRuntime, payload: UpdateNoteInput) -> Any:
    return runtime.library.update_note(
        payload.note_id, NoteUpdate(title=payload.title, body=payload.body)
    )


def link_run_to_collection(runtime: AgentRuntime, payload: LinkRunInput) -> Any:
    if payload.local:
        return runtime.library.link_local_run(payload.collection_id, payload.run_id)
    return runtime.library.link_run(payload.collection_id, payload.run_id)


def unlink_run_from_collection(runtime: AgentRuntime, payload: LinkRunInput) -> AgentAckV1:
    if payload.local:
        runtime.library.unlink_local_run(payload.collection_id, payload.run_id)
    else:
        runtime.library.unlink_run(payload.collection_id, payload.run_id)
    return AgentAckV1(
        action="unlink",
        resource_kind="collection_local_run" if payload.local else "collection_run",
        resource_id=f"{payload.collection_id}:{payload.run_id}",
    )


# --- Explicit-budget run tools ----------------------------------------------


def run_pipeline(runtime: AgentRuntime, payload: RunPipelineInput) -> RunPipelineOutput:
    request = RunRequest(
        entity_a=payload.entity_a,
        entity_c=payload.entity_c,
        domain_profile=payload.domain_profile,
        before_year=payload.before_year,
        max_papers_per_side=payload.max_papers_per_side,
        claim_extraction=payload.claim_extraction,
        max_llm_calls=payload.max_llm_calls,
        max_cost_usd=payload.max_cost_usd,
        collection_id=payload.collection_id,
        project_id=payload.project_id,
    )
    result = runtime.dashboard.run_pipeline(request)
    if not result.success:
        raise AgentError(
            "pipeline_failed",
            result.error or "pipeline run failed",
            details={"run_id": result.run_id, "cancelled": result.cancelled},
        )
    detail = result.detail
    warnings = list(detail.retrieval_warnings) if detail is not None else []
    return RunPipelineOutput(
        success=True,
        run_id=result.run_id,
        cached=result.cached,
        cancelled=result.cancelled,
        status="completed",
        hypothesis_count=1 if detail is not None and detail.dossier is not None else 0,
        warnings=warnings,
    )


def run_local_discovery_tool(
    runtime: AgentRuntime, payload: RunLocalDiscoveryInput
) -> RunLocalDiscoveryOutput:
    llm_settings = runtime.settings.llm.model_copy(
        update={
            "max_calls": payload.max_llm_calls,
            "max_cost_usd": payload.max_cost_usd,
        }
    )
    budget_settings = runtime.settings.model_copy(update={"llm": llm_settings})
    llm: LLMClient | None = runtime.llm
    if llm is None and runtime.llm_factory is not None:
        llm = runtime.llm_factory(budget_settings, runtime.engine)
    if llm is None:
        llm = LLMClient(settings=budget_settings.llm, engine=runtime.engine)
    service = LocalCorpusService(
        engine=runtime.engine,
        settings=budget_settings,
        llm=llm,
        embedding_service=runtime.embedding_service,
    )
    try:
        detail = service.run_discovery(
            payload.query,
            document_ids=payload.document_ids,
            domain_profile=payload.domain_profile,
            force_extract=payload.force_extract,
            collection_id=payload.collection_id,
            project_id=payload.project_id,
        )
    except LocalCorpusError as exc:
        raise AgentError("local_corpus_error", str(exc)) from exc
    return RunLocalDiscoveryOutput(
        run_id=detail.run_id,
        status=detail.status,
        hypothesis_count=detail.hypothesis_count,
        pattern_count=detail.pattern_count,
        warnings=list(detail.warnings),
    )


# --- Catalog spec table ------------------------------------------------------


def build_tool_specs() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="search_papers",
            description="Search stored PubMed/manual papers with bounded cursor pagination.",
            scope="read",
            input_model=SearchPapersInput,
            output_model=PaperListPageV1,
            handler=search_papers,
        ),
        ToolSpec(
            name="get_paper",
            description="Get stored paper metadata and optionally bounded document chunks.",
            scope="read",
            input_model=GetPaperInput,
            output_model=PaperDetailViewV1,
            handler=get_paper,
        ),
        ToolSpec(
            name="list_local_documents",
            description="List uploaded local-corpus documents with bounded pagination.",
            scope="read",
            input_model=ListLocalDocumentsInput,
            output_model=LocalDocumentListPageV1,
            handler=list_local_documents,
        ),
        ToolSpec(
            name="get_local_document",
            description="Get bounded sections, chunks, concepts, claims, and references for a local document.",
            scope="read",
            input_model=GetLocalDocumentInput,
            output_model=LocalDocumentDetailViewV1,
            handler=get_local_document,
        ),
        ToolSpec(
            name="list_claims",
            description="List grounded document claims with bounded search and pagination.",
            scope="read",
            input_model=ListClaimsInput,
            output_model=ClaimListPageV1,
            handler=list_claims,
        ),
        ToolSpec(
            name="get_claim_evidence",
            description="Get a claim and its verified evidence spans with bounded quotes.",
            scope="read",
            input_model=GetClaimEvidenceInput,
            output_model=ClaimEvidenceViewV1,
            handler=get_claim_evidence,
        ),
        ToolSpec(
            name="list_runs",
            description="List pipeline and local discovery runs with bounded pagination.",
            scope="read",
            input_model=ListRunsInput,
            output_model=RunListPageV1,
            handler=list_runs,
        ),
        ToolSpec(
            name="get_run",
            description="Get bounded metadata, stage state, and optionally dossier content for a run.",
            scope="read",
            input_model=GetRunInput,
            output_model=RunDetailViewV1,
            handler=get_run,
        ),
        ToolSpec(
            name="get_dossier",
            description="Get bounded JSON dossier or local report content for a run.",
            scope="read",
            input_model=GetDossierInput,
            output_model=DossierContentViewV1,
            handler=get_dossier,
        ),
        ToolSpec(
            name="get_evidence_trail",
            description="Get a bounded claim-to-quote-to-document-to-graph evidence trail.",
            scope="read",
            input_model=GetEvidenceTrailInput,
            output_model=EvidenceTrailView,
            handler=get_evidence_trail,
        ),
        ToolSpec(
            name="find_patterns",
            description="Find bounded contradictions, gaps, and cross-domain transfers in a local run report.",
            scope="read",
            input_model=FindPatternsInput,
            output_model=PatternListPageV1,
            handler=find_patterns,
        ),
        ToolSpec(
            name="get_bridge_paths",
            description="Get bounded scored bridge paths for a pipeline or local run.",
            scope="read",
            input_model=GetBridgePathsInput,
            output_model=BridgePathListPageV1,
            handler=get_bridge_paths,
        ),
        ToolSpec(
            name="get_communities",
            description="Get bounded graph communities for a pipeline or local run.",
            scope="read",
            input_model=GetCommunitiesInput,
            output_model=CommunityListPageV1,
            handler=get_communities,
        ),
        ToolSpec(
            name="diff_runs",
            description="Diff two completed runs with deterministic reproducibility assessment.",
            scope="read",
            input_model=DiffRunsInput,
            output_model=DiffViewV1,
            handler=diff_runs,
        ),
        ToolSpec(
            name="verify_run_audit",
            description="Verify a stored run audit bundle and its artifacts without accepting filesystem paths.",
            scope="read",
            input_model=VerifyRunAuditInput,
            output_model=AuditVerificationViewV1,
            handler=verify_run_audit,
        ),
        ToolSpec(
            name="get_validation_plan",
            description="Get a stored structured validation plan or pipeline experimental protocol.",
            scope="read",
            input_model=GetValidationPlanInput,
            output_model=ValidationPlanViewV1,
            handler=get_validation_plan,
        ),
        ToolSpec(
            name="verify_validation_plan",
            description="Verify a structured validation plan against a domain profile template.",
            scope="read",
            input_model=VerifyValidationPlanInput,
            output_model=ValidationVerificationViewV1,
            handler=verify_validation_plan_tool,
        ),
        ToolSpec(
            name="list_collections",
            description="List library collections/projects/reading lists with bounded pagination.",
            scope="read",
            input_model=ListCollectionsInput,
            output_model=CollectionListPageV1,
            handler=list_collections,
        ),
        ToolSpec(
            name="get_collection",
            description="Get a bounded collection detail with papers, tags, notes, and linked runs.",
            scope="read",
            input_model=GetCollectionInput,
            output_model=CollectionDetail,
            handler=get_collection,
        ),
        ToolSpec(
            name="list_saved_papers",
            description="List globally saved papers with tags and bounded pagination.",
            scope="read",
            input_model=ListSavedPapersInput,
            output_model=SavedPaperListPageV1,
            handler=list_saved_papers,
        ),
        ToolSpec(
            name="list_tags",
            description="List library tags with bounded pagination.",
            scope="read",
            input_model=ListTagsInput,
            output_model=TagListPageV1,
            handler=list_tags,
        ),
        ToolSpec(
            name="list_notes",
            description="List notes for one collection, saved paper, run, or local run.",
            scope="read",
            input_model=ListNotesInput,
            output_model=NoteListPageV1,
            handler=list_notes,
        ),
        ToolSpec(
            name="create_collection",
            description="Create a library collection/project/reading list.",
            scope="write",
            input_model=CreateCollectionInput,
            output_model=CollectionSummary,
            handler=create_collection,
            read_only=False,
        ),
        ToolSpec(
            name="update_collection",
            description="Update collection name, kind, or description.",
            scope="write",
            input_model=UpdateCollectionInput,
            output_model=CollectionSummary,
            handler=update_collection,
            read_only=False,
        ),
        ToolSpec(
            name="save_paper",
            description="Save a stored paper to the global library.",
            scope="write",
            input_model=SavePaperInput,
            output_model=SavedPaperSummary,
            handler=save_paper,
            read_only=False,
        ),
        ToolSpec(
            name="add_paper_to_collection",
            description="Add/save a paper into a collection at an optional position.",
            scope="write",
            input_model=AddPaperToCollectionInput,
            output_model=CollectionPaperSummary,
            handler=add_paper_to_collection,
            read_only=False,
        ),
        ToolSpec(
            name="create_tag",
            description="Create or reuse a normalized library tag.",
            scope="write",
            input_model=CreateTagInput,
            output_model=TagSummary,
            handler=create_tag,
            read_only=False,
        ),
        ToolSpec(
            name="tag_saved_paper",
            description="Attach a tag to a saved paper.",
            scope="write",
            input_model=TagSavedPaperInput,
            output_model=TagSummary,
            handler=tag_saved_paper,
            read_only=False,
        ),
        ToolSpec(
            name="tag_collection",
            description="Attach a tag to a collection.",
            scope="write",
            input_model=TagCollectionInput,
            output_model=TagSummary,
            handler=tag_collection,
            read_only=False,
        ),
        ToolSpec(
            name="create_note",
            description="Create a note on exactly one collection, saved paper, run, or local run.",
            scope="write",
            input_model=CreateNoteInput,
            output_model=NoteSummary,
            handler=create_note,
            read_only=False,
        ),
        ToolSpec(
            name="update_note",
            description="Update a note's title and/or body.",
            scope="write",
            input_model=UpdateNoteInput,
            output_model=NoteSummary,
            handler=update_note,
            read_only=False,
        ),
        ToolSpec(
            name="link_run_to_collection",
            description="Link a pipeline or local run to a collection.",
            scope="write",
            input_model=LinkRunInput,
            output_model=CollectionRunSummary,
            handler=link_run_to_collection,
            read_only=False,
        ),
        ToolSpec(
            name="unlink_run_from_collection",
            description="Unlink a pipeline or local run from a collection.",
            scope="write",
            input_model=LinkRunInput,
            output_model=AgentAckV1,
            handler=unlink_run_from_collection,
            read_only=False,
        ),
        ToolSpec(
            name="run_pipeline",
            description="Run the biomedical pipeline with explicit LLM call and cost budgets.",
            scope="run",
            input_model=RunPipelineInput,
            output_model=RunPipelineOutput,
            handler=run_pipeline,
            read_only=False,
        ),
        ToolSpec(
            name="run_local_discovery",
            description="Run local-corpus discovery with explicit LLM call and cost budgets.",
            scope="run",
            input_model=RunLocalDiscoveryInput,
            output_model=RunLocalDiscoveryOutput,
            handler=run_local_discovery_tool,
            read_only=False,
        ),
    ]


_ = (
    CollectionRepository,
    CollectionPaper,
    NoteRepository,
    SavedPaperRepository,
    TagRepository,
    PaperSource,
    cast,
)
