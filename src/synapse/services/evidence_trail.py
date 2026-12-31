"""Read-only evidence trail views linking claims, quotes, documents, and graphs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.engine import Engine

from synapse.core.bridge_paths import BridgePath
from synapse.core.communities import Community
from synapse.core.dossier import Dossier
from synapse.core.evidence import (
    EVIDENCE_METHOD_EXACT,
    EVIDENCE_METHOD_NORMALIZED,
    locate_chunk_evidence_span,
    locate_evidence_span,
    quote_hash,
)
from synapse.core.local_corpus import LocalDiscoveryReport, normalize_entity_name
from synapse.db.base import PaperSource
from synapse.db.engine import session_scope
from synapse.db.models import (
    IngestionJob,
    LocalRun,
    Paper,
    Run,
    StudyMetadataField,
    StudyMetadataRecord,
)
from synapse.db.repositories import (
    BridgePathRepository,
    BridgeRepository,
    DocumentRepository,
    EntityRepository,
    HypothesisRepository,
    IngestionRepository,
    LocalKnowledgeRepository,
    LocalRunRepository,
    PaperRepository,
    RunRepository,
)
from synapse.domains.base import DocumentChunk, EvidenceSpan, StoredClaim

EVIDENCE_TRAIL_SCHEMA_VERSION: Literal["evidence-trail-v1"] = "evidence-trail-v1"

EvidenceRootKind = Literal[
    "hypothesis",
    "chain_step",
    "protocol_item",
    "claim",
    "bridge",
    "bridge_path",
    "pattern",
    "structured_plan_item",
]
TrailFocus = Literal[
    "all",
    "hypothesis",
    "chain_step",
    "protocol_item",
    "claim",
    "bridge",
    "bridge_path",
    "pattern",
    "structured_plan_item",
]
EvidenceStatus = Literal[
    "verified",
    "unverified",
    "missing_quote",
    "missing_document",
    "dangling_reference",
]
QuoteGroundingStatus = Literal[
    "verified_exact",
    "verified_normalized",
    "unverified",
    "unresolved",
    "not_checked",
]
QuoteVerificationMethod = Literal[
    "exact",
    "normalized_whitespace",
    "not_found",
    "not_checked",
]


class EvidenceTrailError(Exception):
    """Evidence trail build or strict integrity failure."""

    def __init__(self, message: str, *, issues: Sequence[EvidenceIssue] | None = None) -> None:
        super().__init__(message)
        self.issues = list(issues or [])


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidenceTrailQuery(_StrictModel):
    """Bounded, deterministic query controls for one evidence trail."""

    focus: TrailFocus = "all"
    focus_id: str | None = None
    include_unverified: bool = True
    max_roots: int = Field(default=25, ge=1, le=100)
    max_evidence_per_root: int = Field(default=20, ge=1, le=100)
    max_total_records: int = Field(default=200, ge=1, le=1000)
    max_total_chars: int = Field(default=50_000, ge=1_000, le=500_000)
    max_quote_chars: int = Field(default=800, ge=100, le=5_000)
    strict_dangling: bool = False


class EvidenceIssue(_StrictModel):
    code: str
    message: str
    severity: Literal["warning", "error"] = "warning"
    reference: str | None = None


class EvidenceQuoteView(_StrictModel):
    """A bounded quote with grounding metadata and stable source locator."""

    text: str
    quote_sha256: str
    truncated: bool = False
    source_locator: str
    chunk_index: int | None = None
    section_index: int | None = None
    page: int | None = None
    start_char: int | None = None
    end_char: int | None = None
    document_start_offset: int | None = None
    document_end_offset: int | None = None
    verification_method: QuoteVerificationMethod = "not_checked"
    grounding_status: QuoteGroundingStatus = "not_checked"
    verified: bool = False


class EvidenceDocumentView(_StrictModel):
    kind: Literal["paper", "document"]
    id: str
    paper_id: int | None = None
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    journal: str | None = None
    pmid: str | None = None
    doi: str | None = None
    side: str | None = None
    filename: str | None = None
    content_hash: str | None = None
    study_metadata: dict[str, Any] | None = None


class EvidenceClaimView(_StrictModel):
    claim_key: str | None = None
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None
    polarity: str | None = None
    qualifiers: list[str] = Field(default_factory=list)
    confidence: float | None = None


class EvidenceGraphEdge(_StrictModel):
    source: str
    target: str
    kind: str
    weight: float | None = None
    predicate: str | None = None


class EvidenceGraphContext(_StrictModel):
    node_ids: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    kinds: list[str] = Field(default_factory=list)
    edge: EvidenceGraphEdge | None = None
    community_ids: list[str] = Field(default_factory=list)
    path_hash: str | None = None
    path_rank: int | None = None
    path_kind: str | None = None
    step_index: int | None = None
    bridge_entity_id: str | None = None
    bridge_rank: int | None = None


class EvidenceRecord(_StrictModel):
    record_id: str
    relation: str
    status: EvidenceStatus
    quote: EvidenceQuoteView | None = None
    claim: EvidenceClaimView | None = None
    document: EvidenceDocumentView | None = None
    graph: EvidenceGraphContext | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    issues: list[EvidenceIssue] = Field(default_factory=list)


class EvidenceChain(_StrictModel):
    root_id: str
    root_kind: EvidenceRootKind
    title: str
    summary: str = ""
    status: EvidenceStatus
    attributes: dict[str, Any] = Field(default_factory=dict)
    records: list[EvidenceRecord] = Field(default_factory=list)
    graph: EvidenceGraphContext | None = None
    issues: list[EvidenceIssue] = Field(default_factory=list)


class EvidenceTrailCounts(_StrictModel):
    roots: int = 0
    roots_available: int = 0
    records: int = 0
    records_available: int = 0
    quotes: int = 0
    documents: int = 0
    graph_nodes: int = 0
    verified: int = 0
    unverified: int = 0
    missing: int = 0
    dangling: int = 0
    quote_chars: int = 0


class EvidenceTrailView(_StrictModel):
    schema_version: Literal["evidence-trail-v1"] = EVIDENCE_TRAIL_SCHEMA_VERSION
    subject_kind: Literal["pipeline_run", "local_run"]
    subject_id: str
    query: EvidenceTrailQuery
    roots: list[EvidenceChain] = Field(default_factory=list)
    counts: EvidenceTrailCounts = Field(default_factory=EvidenceTrailCounts)
    truncated: bool = False
    truncation_reasons: list[str] = Field(default_factory=list)
    integrity_ok: bool = True
    issues: list[EvidenceIssue] = Field(default_factory=list)


def _issue(
    code: str,
    message: str,
    *,
    severity: Literal["warning", "error"] = "warning",
    reference: str | None = None,
) -> EvidenceIssue:
    return EvidenceIssue(
        code=code,
        message=message,
        severity=severity,
        reference=reference,
    )


def _quote_view(
    quote: str,
    locator: str,
    max_quote_chars: int,
    *,
    chunk_index: int | None = None,
    section_index: int | None = None,
    page: int | None = None,
    start_char: int | None = None,
    end_char: int | None = None,
    document_start_offset: int | None = None,
    document_end_offset: int | None = None,
    verification_method: QuoteVerificationMethod = "not_checked",
    grounding_status: QuoteGroundingStatus = "not_checked",
    verified: bool = False,
) -> EvidenceQuoteView:
    full_text = quote or ""
    truncated = len(full_text) > max_quote_chars
    text = full_text[:max_quote_chars] if truncated else full_text
    return EvidenceQuoteView(
        text=text,
        quote_sha256=quote_hash(full_text),
        truncated=truncated,
        source_locator=locator,
        chunk_index=chunk_index,
        section_index=section_index,
        page=page,
        start_char=start_char,
        end_char=end_char,
        document_start_offset=document_start_offset,
        document_end_offset=document_end_offset,
        verification_method=verification_method,
        grounding_status=grounding_status,
        verified=verified,
    )


def _grounding_for_method(method: str, verified: bool) -> QuoteGroundingStatus:
    if not verified:
        return "unverified"
    if method == EVIDENCE_METHOD_EXACT:
        return "verified_exact"
    if method == EVIDENCE_METHOD_NORMALIZED:
        return "verified_normalized"
    return "verified_exact"


def _quote_from_span(
    span: EvidenceSpan,
    locator: str,
    max_quote_chars: int,
    *,
    verified: bool | None = None,
    method: str | None = None,
) -> EvidenceQuoteView:
    is_verified = span.verified if verified is None else verified
    resolved_method = method or span.verification_method
    allowed_method: QuoteVerificationMethod
    if is_verified and resolved_method == EVIDENCE_METHOD_NORMALIZED:
        allowed_method = "normalized_whitespace"
    elif is_verified:
        allowed_method = "exact"
    else:
        allowed_method = "not_found"
    return _quote_view(
        span.quote,
        locator,
        max_quote_chars,
        chunk_index=span.chunk_index,
        section_index=span.section_index,
        page=span.page,
        start_char=span.start_char,
        end_char=span.end_char,
        document_start_offset=span.document_start_offset,
        document_end_offset=span.document_end_offset,
        verification_method=allowed_method,
        grounding_status=_grounding_for_method(allowed_method, is_verified),
        verified=is_verified,
    )


def _study_metadata_summary(session: Any, paper_id: int | None) -> dict[str, Any] | None:
    if paper_id is None:
        return None
    record = session.scalar(
        select(StudyMetadataRecord)
        .where(StudyMetadataRecord.paper_id == paper_id)
        .order_by(StudyMetadataRecord.created_at.desc(), StudyMetadataRecord.id.desc())
        .limit(1)
    )
    if record is None:
        return None
    fields = list(
        session.scalars(
            select(StudyMetadataField)
            .where(StudyMetadataField.record_id == record.id)
            .order_by(StudyMetadataField.field_name)
        )
    )
    return {
        "record_id": record.id,
        "status": record.status,
        "source_kind": record.source_kind,
        "schema_version": record.schema_version,
        "grounded_field_count": record.grounded_field_count,
        "conflict_count": record.conflict_count,
        "unknown_count": record.unknown_count,
        "rejected_count": record.rejected_count,
        "fields": [
            {
                "field_name": field.field_name,
                "state": field.state,
                "value_text": field.value_text,
                "confidence": float(field.confidence),
                "source_kind": field.source_kind,
            }
            for field in fields
        ],
    }


def _paper_document(paper: Paper, side: str | None = None) -> EvidenceDocumentView:
    pmid = (paper.pmid or paper.source_id).strip()
    return EvidenceDocumentView(
        kind="paper",
        id=f"pmid:{pmid}",
        paper_id=paper.id,
        title=paper.title,
        authors=list(paper.authors or []),
        year=paper.pub_year,
        journal=paper.journal,
        pmid=paper.pmid,
        doi=paper.doi,
        side=side,
        content_hash=paper.content_hash,
    )


def _local_document(
    document_id: int,
    paper: Paper | None,
    job: IngestionJob | None,
) -> EvidenceDocumentView:
    title = paper.title if paper is not None else (job.filename if job is not None else "")
    content_hash = (
        job.content_sha256
        if job is not None
        else (paper.content_hash if paper is not None else None)
    )
    return EvidenceDocumentView(
        kind="document",
        id=f"document:{document_id}",
        paper_id=document_id,
        title=title,
        authors=list(paper.authors or []) if paper is not None else [],
        year=paper.pub_year if paper is not None else None,
        journal=paper.journal if paper is not None else None,
        doi=paper.doi if paper is not None else None,
        filename=job.filename if job is not None else None,
        content_hash=content_hash,
    )


def _claim_key(claim: StoredClaim) -> str:
    return (
        claim.claim_key or f"{claim.subject_normalized}|{claim.predicate}|{claim.object_normalized}"
    )


def _claim_view(claim: StoredClaim) -> EvidenceClaimView:
    return EvidenceClaimView(
        claim_key=_claim_key(claim),
        subject=claim.subject,
        predicate=claim.predicate,
        object=claim.object,
        polarity=claim.polarity,
        qualifiers=list(claim.qualifiers or []),
        confidence=float(claim.confidence),
    )


def _record_id(
    root_id: str,
    relation: str,
    locator: str,
    *qualifiers: str,
) -> str:
    suffix = "|".join(part for part in (root_id, relation, locator, *qualifiers) if part)
    return suffix


def _merge_communities(
    community_by_node: Mapping[str, str],
    node_ids: Sequence[str],
) -> list[str]:
    return sorted({community_by_node[node] for node in node_ids if node in community_by_node})


def _aggregate_status(records: Sequence[EvidenceRecord]) -> EvidenceStatus:
    if not records:
        return "missing_quote"
    statuses = {record.status for record in records}
    if "dangling_reference" in statuses:
        return "dangling_reference"
    if "missing_document" in statuses:
        return "missing_document"
    if "unverified" in statuses:
        return "unverified"
    if "verified" in statuses:
        return "verified"
    return "missing_quote"


def _record_quote_chars(record: EvidenceRecord) -> int:
    return len(record.quote.text) if record.quote is not None else 0


class _Accumulator:
    def __init__(self, query: EvidenceTrailQuery) -> None:
        self.query = query
        self.roots: list[EvidenceChain] = []
        self._reasons: list[str] = []
        self._extra_issues: list[EvidenceIssue] = []
        self._roots_available = 0
        self._records_available = 0
        self._total_records = 0
        self._total_chars = 0
        self._global_record_cap_reached = False

    def _add_reason(self, reason: str) -> None:
        if reason not in self._reasons:
            self._reasons.append(reason)

    def add_issue(self, issue: EvidenceIssue) -> None:
        self._extra_issues.append(issue)

    def build(
        self,
        *,
        subject_kind: Literal["pipeline_run", "local_run"],
        subject_id: str,
        roots: Sequence[EvidenceChain],
    ) -> EvidenceTrailView:
        focus = self.query.focus
        filtered_roots: list[EvidenceChain] = []
        for root in roots:
            if focus != "all" and root.root_kind != focus:
                continue
            if self.query.focus_id is not None and root.root_id != self.query.focus_id:
                continue
            filtered_roots.append(root)
        if self.query.focus_id is not None and not filtered_roots:
            self.add_issue(
                _issue(
                    "focus_not_found",
                    f"no evidence root matched {self.query.focus_id}",
                    reference=self.query.focus_id,
                )
            )
        self._roots_available = len(filtered_roots)
        for root in filtered_roots:
            pre_records = list(root.records)
            filtered_records = pre_records
            if not self.query.include_unverified:
                filtered_records = [
                    record
                    for record in filtered_records
                    if record.status not in {"unverified", "missing_quote", "missing_document"}
                ]
            self._records_available += len(filtered_records)
            if len(self.roots) >= self.query.max_roots:
                self._add_reason("max_roots")
                continue
            if len(filtered_records) > self.query.max_evidence_per_root:
                self._add_reason("max_evidence_per_root")
                filtered_records = filtered_records[: self.query.max_evidence_per_root]
            included_records: list[EvidenceRecord] = []
            for record in filtered_records:
                if self._global_record_cap_reached:
                    break
                if self._total_records >= self.query.max_total_records:
                    self._add_reason("max_total_records")
                    self._global_record_cap_reached = True
                    break
                chars = _record_quote_chars(record)
                if self._total_chars + chars > self.query.max_total_chars:
                    self._add_reason("max_total_chars")
                    self._global_record_cap_reached = True
                    break
                self._total_records += 1
                self._total_chars += chars
                included_records.append(record)
            root.records = included_records
            root.status = _aggregate_status(included_records)
            self.roots.append(root)

        all_records = [record for root in self.roots for record in root.records]
        issues: list[EvidenceIssue] = list(self._extra_issues)
        for root in self.roots:
            issues.extend(root.issues)
            for record in root.records:
                issues.extend(record.issues)
        issues = _dedupe_issues(issues)
        document_ids: set[str] = set()
        node_ids: set[str] = set()
        for root in self.roots:
            if root.graph is not None:
                node_ids.update(root.graph.node_ids)
            for record in root.records:
                if record.document is not None:
                    document_ids.add(record.document.id)
                if record.graph is not None:
                    node_ids.update(record.graph.node_ids)
        counts = EvidenceTrailCounts(
            roots=len(self.roots),
            roots_available=self._roots_available,
            records=len(all_records),
            records_available=self._records_available,
            quotes=sum(1 for record in all_records if record.quote is not None),
            documents=len(document_ids),
            graph_nodes=len(node_ids),
            verified=sum(1 for record in all_records if record.status == "verified"),
            unverified=sum(1 for record in all_records if record.status == "unverified"),
            missing=sum(
                1
                for record in all_records
                if record.status in {"missing_quote", "missing_document"}
            ),
            dangling=sum(1 for record in all_records if record.status == "dangling_reference"),
            quote_chars=sum(_record_quote_chars(record) for record in all_records),
        )
        dangling_issues = [
            issue
            for issue in issues
            if issue.code.startswith("dangling_") or issue.severity == "error"
        ]
        integrity_ok = counts.dangling == 0
        view = EvidenceTrailView(
            subject_kind=subject_kind,
            subject_id=subject_id,
            query=self.query,
            roots=self.roots,
            counts=counts,
            truncated=bool(self._reasons),
            truncation_reasons=list(self._reasons),
            integrity_ok=integrity_ok,
            issues=issues,
        )
        if self.query.strict_dangling and dangling_issues:
            raise EvidenceTrailError(
                "evidence trail contains dangling references: "
                + ", ".join(sorted({issue.code for issue in dangling_issues})),
                issues=dangling_issues,
            )
        return view


def _dedupe_issues(issues: Sequence[EvidenceIssue]) -> list[EvidenceIssue]:
    seen: set[tuple[str, str, str, str]] = set()
    ordered: list[EvidenceIssue] = []
    for issue in issues:
        key = (issue.severity, issue.code, issue.reference or "", issue.message)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(issue)
    ordered.sort(key=lambda item: (item.severity, item.code, item.reference or "", item.message))
    return ordered


def _community_map(communities: Sequence[Community]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for community in communities:
        for member in community.members:
            mapping[member] = community.id
    return mapping


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _manifest_communities(manifest: Mapping[str, Any]) -> list[Community]:
    bridge_scoring = _as_mapping(manifest.get("bridge_scoring"))
    bridge_paths = _as_mapping(bridge_scoring.get("bridge_paths"))
    raw = bridge_paths.get("communities")
    communities: list[Community] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            community: Community | None
            try:
                community = Community.model_validate(dict(item))
            except Exception:
                community = None
            if community is not None:
                communities.append(community)
    return communities


class _PipelineResolver:
    def __init__(
        self,
        *,
        session: Any,
        run: Run,
        dossier: Dossier,
        manifest: Mapping[str, Any],
    ) -> None:
        self.session = session
        self.run = run
        self.dossier = dossier
        self.manifest = manifest
        self.document_repo = DocumentRepository(session)
        run_repo = RunRepository(session)
        paper_repo = PaperRepository(session)
        run_papers = run_repo.get_papers(run.id)
        papers = paper_repo.get_many([row.paper_id for row in run_papers])
        papers_by_id = {paper.id: paper for paper in papers}
        self.side_by_paper_id = {row.paper_id: row.side.value for row in run_papers}
        self.paper_by_id: dict[int, Paper] = papers_by_id
        self.paper_by_pmid: dict[str, Paper] = {}
        self.side_by_pmid: dict[str, str] = {}
        for paper in papers:
            pmid = (paper.pmid or paper.source_id).strip()
            if not pmid:
                continue
            self.paper_by_pmid[pmid] = paper
            side = self.side_by_paper_id.get(paper.id)
            if side:
                self.side_by_pmid[pmid] = side
        for citation in dossier.citations:
            if citation.pmid not in self.side_by_pmid:
                self.side_by_pmid[citation.pmid] = citation.side
        self.paper_ids = sorted(papers_by_id)
        self.claims = (
            LocalKnowledgeRepository(session).get_claims(self.paper_ids) if self.paper_ids else []
        )
        self.claims_by_key: dict[str, list[StoredClaim]] = {}
        for claim in self.claims:
            self.claims_by_key.setdefault(_claim_key(claim), []).append(claim)
        for values in self.claims_by_key.values():
            values.sort(key=lambda item: (item.document_id, item.chunk_index, _claim_key(item)))
        self.bridges = BridgeRepository(session).list_ranked(run.id)
        self.bridge_by_entity = {row.entity_id: row for row in self.bridges}
        self.entity_repo = EntityRepository(session)
        self.paths = BridgePathRepository(session).get_paths(run.id, limit=None)
        self.community_by_node = _community_map(_manifest_communities(manifest))
        self._chunk_cache: dict[int, list[DocumentChunk]] = {}
        self._paper_by_pmid_cache: dict[str, Paper | None] = {}

    def _chunks(self, paper_id: int) -> list[DocumentChunk]:
        if paper_id not in self._chunk_cache:
            self._chunk_cache[paper_id] = self.document_repo.get_chunks(paper_id)
        return self._chunk_cache[paper_id]

    def paper_for_pmid(self, pmid: str) -> Paper | None:
        if pmid in self.paper_by_pmid:
            return self.paper_by_pmid[pmid]
        if pmid in self._paper_by_pmid_cache:
            return self._paper_by_pmid_cache[pmid]
        paper = PaperRepository(self.session).get_by_source_id(PaperSource.PUBMED, pmid)
        self._paper_by_pmid_cache[pmid] = paper
        return paper

    def document_for_paper(
        self,
        paper: Paper,
        side: str | None = None,
    ) -> EvidenceDocumentView:
        resolved_side = side or self.side_by_paper_id.get(paper.id)
        document = _paper_document(paper, side=resolved_side)
        summary = _study_metadata_summary(self.session, paper.id)
        return document.model_copy(update={"study_metadata": summary}) if summary else document

    def document_for_pmid(self, pmid: str) -> EvidenceDocumentView | None:
        paper = self.paper_for_pmid(pmid)
        if paper is None:
            return None
        return self.document_for_paper(paper, side=self.side_by_pmid.get(pmid))

    def _locate_quote(self, paper: Paper, quote: str) -> dict[str, Any] | None:
        for chunk in self._chunks(paper.id):
            span = locate_chunk_evidence_span(quote, chunk, document_id=paper.id)
            if span is not None:
                return {
                    "chunk_index": span.chunk_index,
                    "section_index": span.section_index,
                    "page": span.page,
                    "start_char": span.start_char,
                    "end_char": span.end_char,
                    "document_start_offset": span.document_start_offset,
                    "document_end_offset": span.document_end_offset,
                    "verification_method": span.verification_method,
                    "grounding_status": _grounding_for_method(span.verification_method, True),
                    "verified": True,
                }
        full_text = f"{paper.title}\n{paper.abstract or ''}"
        span = locate_evidence_span(quote, full_text, chunk_index=0, allow_normalized=True)
        if span is None:
            return None
        return {
            "chunk_index": None,
            "section_index": None,
            "page": None,
            "start_char": span.start_char,
            "end_char": span.end_char,
            "document_start_offset": None,
            "document_end_offset": None,
            "verification_method": span.verification_method,
            "grounding_status": _grounding_for_method(span.verification_method, True),
            "verified": True,
        }

    def resolve_quote_for_pmid(
        self,
        *,
        root_id: str,
        relation: str,
        locator: str,
        pmid: str,
        quote: str,
        max_quote_chars: int,
        graph: EvidenceGraphContext | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> EvidenceRecord:
        paper = self.paper_for_pmid(pmid)
        if paper is None:
            quote_view = _quote_view(
                quote,
                locator,
                max_quote_chars,
                verification_method="not_checked",
                grounding_status="unresolved",
                verified=False,
            )
            issue = _issue(
                "missing_document",
                f"cited PMID {pmid} has no stored paper document",
                reference=f"pmid:{pmid}",
            )
            return EvidenceRecord(
                record_id=_record_id(root_id, relation, locator, f"pmid:{pmid}"),
                relation=relation,
                status="missing_document",
                quote=quote_view,
                document=None,
                graph=graph,
                attributes=dict(attributes or {}),
                issues=[issue],
            )
        document = self.document_for_paper(paper, side=self.side_by_pmid.get(pmid))
        located = self._locate_quote(paper, quote)
        if located is None:
            quote_view = _quote_view(
                quote,
                locator,
                max_quote_chars,
                verification_method="not_found",
                grounding_status="unverified",
                verified=False,
            )
            issue = _issue(
                "quote_not_found",
                f"quote could not be located in stored text for PMID {pmid}",
                reference=locator,
            )
            return EvidenceRecord(
                record_id=_record_id(root_id, relation, locator, document.id),
                relation=relation,
                status="unverified",
                quote=quote_view,
                document=document,
                graph=graph,
                attributes=dict(attributes or {}),
                issues=[issue],
            )
        quote_view = _quote_view(
            quote,
            locator,
            max_quote_chars,
            chunk_index=located["chunk_index"],
            section_index=located["section_index"],
            page=located["page"],
            start_char=located["start_char"],
            end_char=located["end_char"],
            document_start_offset=located["document_start_offset"],
            document_end_offset=located["document_end_offset"],
            verification_method=located["verification_method"],
            grounding_status=located["grounding_status"],
            verified=True,
        )
        return EvidenceRecord(
            record_id=_record_id(root_id, relation, locator, document.id),
            relation=relation,
            status="verified",
            quote=quote_view,
            document=document,
            graph=graph,
            attributes=dict(attributes or {}),
        )

    def resolve_pmid_citation(
        self,
        *,
        root_id: str,
        relation: str,
        locator: str,
        pmid: str,
        graph: EvidenceGraphContext | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> EvidenceRecord:
        document = self.document_for_pmid(pmid)
        issue = _issue(
            "missing_quote",
            f"PMID {pmid} is cited without a stored quote",
            reference=locator,
        )
        if document is None:
            doc_issue = _issue(
                "missing_document",
                f"cited PMID {pmid} has no stored paper document",
                reference=f"pmid:{pmid}",
            )
            return EvidenceRecord(
                record_id=_record_id(root_id, relation, locator, f"pmid:{pmid}"),
                relation=relation,
                status="missing_document",
                document=None,
                graph=graph,
                attributes=dict(attributes or {}),
                issues=[issue, doc_issue],
            )
        return EvidenceRecord(
            record_id=_record_id(root_id, relation, locator, document.id),
            relation=relation,
            status="missing_quote",
            document=document,
            graph=graph,
            attributes=dict(attributes or {}),
            issues=[issue],
        )

    def claim_graph(self, claim: StoredClaim) -> EvidenceGraphContext:
        subject_id = f"concept:{claim.subject_normalized}"
        object_id = f"concept:{claim.object_normalized}"
        node_ids = [subject_id, object_id]
        return EvidenceGraphContext(
            node_ids=node_ids,
            labels=[claim.subject, claim.object],
            kinds=["concept", "concept"],
            edge=EvidenceGraphEdge(
                source=subject_id,
                target=object_id,
                kind="claim",
                weight=float(claim.confidence),
                predicate=claim.predicate,
            ),
            community_ids=_merge_communities(self.community_by_node, node_ids),
        )

    def resolve_claim_records(
        self,
        *,
        root_id: str,
        relation: str,
        locator_prefix: str,
        claim: StoredClaim,
        max_quote_chars: int,
        graph: EvidenceGraphContext | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> list[EvidenceRecord]:
        records: list[EvidenceRecord] = []
        claim_view = _claim_view(claim)
        claim_graph = graph or self.claim_graph(claim)
        paper = self.paper_by_id.get(claim.document_id)
        if paper is None:
            paper = PaperRepository(self.session).get(claim.document_id)
        document = self.document_for_paper(paper) if paper is not None else None
        spans = list(claim.evidence)
        if not spans:
            spans = [
                EvidenceSpan(
                    document_id=claim.document_id,
                    chunk_index=claim.chunk_index,
                    quote=claim.evidence_quote,
                    quote_hash=quote_hash(claim.evidence_quote),
                    verified=False,
                )
            ]
        for index, span in enumerate(spans):
            locator = f"{locator_prefix}.evidence[{index}]" if claim.evidence else locator_prefix
            if document is None:
                quote_view = _quote_view(
                    span.quote,
                    locator,
                    max_quote_chars,
                    chunk_index=span.chunk_index,
                    verification_method="not_checked",
                    grounding_status="unresolved",
                    verified=False,
                )
                issue = _issue(
                    "dangling_document",
                    f"claim {claim_view.claim_key} references missing paper {claim.document_id}",
                    severity="error",
                    reference=str(claim.document_id),
                )
                records.append(
                    EvidenceRecord(
                        record_id=_record_id(
                            root_id, relation, locator, f"paper:{claim.document_id}"
                        ),
                        relation=relation,
                        status="dangling_reference",
                        quote=quote_view,
                        claim=claim_view,
                        document=None,
                        graph=claim_graph,
                        attributes=dict(attributes or {}),
                        issues=[issue],
                    )
                )
                continue
            located = self._locate_quote(paper, span.quote) if paper is not None else None
            if located is None:
                quote_view = _quote_view(
                    span.quote,
                    locator,
                    max_quote_chars,
                    chunk_index=span.chunk_index,
                    section_index=span.section_index,
                    page=span.page,
                    start_char=span.start_char,
                    end_char=span.end_char,
                    verification_method="not_found",
                    grounding_status="unverified",
                    verified=False,
                )
                issue = _issue(
                    "quote_not_found",
                    f"claim quote could not be located in stored paper {claim.document_id}",
                    reference=locator,
                )
                records.append(
                    EvidenceRecord(
                        record_id=_record_id(root_id, relation, locator, document.id),
                        relation=relation,
                        status="unverified",
                        quote=quote_view,
                        claim=claim_view,
                        document=document,
                        graph=claim_graph,
                        attributes=dict(attributes or {}),
                        issues=[issue],
                    )
                )
                continue
            quote_view = _quote_view(
                span.quote,
                locator,
                max_quote_chars,
                chunk_index=located["chunk_index"],
                section_index=located["section_index"],
                page=located["page"],
                start_char=located["start_char"],
                end_char=located["end_char"],
                document_start_offset=located["document_start_offset"],
                document_end_offset=located["document_end_offset"],
                verification_method=located["verification_method"],
                grounding_status=located["grounding_status"],
                verified=True,
            )
            records.append(
                EvidenceRecord(
                    record_id=_record_id(root_id, relation, locator, document.id),
                    relation=relation,
                    status="verified",
                    quote=quote_view,
                    claim=claim_view,
                    document=document,
                    graph=claim_graph,
                    attributes=dict(attributes or {}),
                )
            )
        return records

    def _node_id_for_label(self, label: str, bridge_name: str, bridge_id: str) -> str:
        normalized = " ".join(label.split()).strip().casefold()
        if bridge_name and normalized == " ".join(bridge_name.split()).strip().casefold():
            return bridge_id
        if self.run.entity_a_id and normalized == self.run.entity_a_text.strip().casefold():
            return self.run.entity_a_id
        if self.run.entity_c_id and normalized == self.run.entity_c_text.strip().casefold():
            return self.run.entity_c_id
        for path in self.paths:
            for index, path_label in enumerate(path.labels):
                if " ".join(path_label.split()).strip().casefold() == normalized and index < len(
                    path.nodes
                ):
                    return path.nodes[index]
        return f"concept:{normalized}"

    def _step_graph(
        self,
        *,
        from_entity: str,
        to_entity: str,
        direction: str | None = None,
        confidence: float | None = None,
        kind: str = "hypothesis_step",
        step_index: int | None = None,
        path: BridgePath | None = None,
    ) -> EvidenceGraphContext:
        bridge = self.dossier.hypothesis.bridge
        from_id = self._node_id_for_label(from_entity, bridge.name, bridge.entity_id)
        to_id = self._node_id_for_label(to_entity, bridge.name, bridge.entity_id)
        node_ids = [from_id, to_id]
        selected_path = path
        if selected_path is None:
            for candidate in self.paths:
                if bridge.entity_id in candidate.nodes:
                    selected_path = candidate
                    break
        community_ids = _merge_communities(self.community_by_node, node_ids)
        if selected_path is not None:
            community_ids = sorted(
                {*community_ids, *(cid for cid in selected_path.community_ids if cid)}
            )
        return EvidenceGraphContext(
            node_ids=node_ids,
            labels=[from_entity, to_entity],
            kinds=["entity", "entity"],
            edge=EvidenceGraphEdge(
                source=from_id,
                target=to_id,
                kind=kind,
                weight=confidence,
                predicate=direction,
            ),
            community_ids=community_ids,
            path_hash=selected_path.path_hash if selected_path is not None else None,
            path_rank=selected_path.rank if selected_path is not None else None,
            path_kind=selected_path.path_kind if selected_path is not None else None,
            step_index=step_index,
            bridge_entity_id=bridge.entity_id,
            bridge_rank=bridge.rank,
        )

    def _path_graph(self, path: BridgePath) -> EvidenceGraphContext:
        return EvidenceGraphContext(
            node_ids=list(path.nodes),
            labels=list(path.labels or path.nodes),
            kinds=["graph_node"] * len(path.nodes),
            community_ids=sorted({cid for cid in path.community_ids if cid}),
            path_hash=path.path_hash,
            path_rank=path.rank,
            path_kind=path.path_kind,
        )

    def _claims_matching_quote(self, quote: str) -> list[StoredClaim]:
        matches: list[StoredClaim] = []
        for claim in self.claims:
            quotes = {claim.evidence_quote, *(span.quote for span in claim.evidence)}
            if quote in quotes:
                matches.append(claim)
        matches.sort(key=lambda item: (item.document_id, _claim_key(item), item.chunk_index))
        return matches

    def _path_evidence_records(
        self,
        *,
        root_id: str,
        locator: str,
        evidence: str,
        supporting_pmids: Sequence[str],
        supporting_paper_ids: Sequence[int],
        max_quote_chars: int,
        graph: EvidenceGraphContext,
        step_index: int | None = None,
        relation: str = "path_evidence",
    ) -> list[EvidenceRecord]:
        records: list[EvidenceRecord] = []
        matches = self._claims_matching_quote(evidence)
        for claim in matches:
            records.extend(
                self.resolve_claim_records(
                    root_id=root_id,
                    relation=relation,
                    locator_prefix=locator,
                    claim=claim,
                    max_quote_chars=max_quote_chars,
                    graph=graph,
                    attributes={"step_index": step_index} if step_index is not None else {},
                )
            )
        if records:
            return records
        candidate_papers: list[Paper] = []
        seen_papers: set[int] = set()
        for pmid in sorted(set(supporting_pmids)):
            paper = self.paper_for_pmid(pmid)
            if paper is not None and paper.id not in seen_papers:
                seen_papers.add(paper.id)
                candidate_papers.append(paper)
        for paper_id in sorted(set(supporting_paper_ids)):
            paper = self.paper_by_id.get(paper_id) or PaperRepository(self.session).get(paper_id)
            if paper is not None and paper.id not in seen_papers:
                seen_papers.add(paper.id)
                candidate_papers.append(paper)
        for paper in sorted(candidate_papers, key=lambda item: item.id):
            if self._locate_quote(paper, evidence) is not None:
                records.append(
                    self.resolve_quote_for_pmid(
                        root_id=root_id,
                        relation=relation,
                        locator=locator,
                        pmid=(paper.pmid or paper.source_id).strip(),
                        quote=evidence,
                        max_quote_chars=max_quote_chars,
                        graph=graph,
                        attributes={"step_index": step_index} if step_index is not None else {},
                    )
                )
        if records:
            return records
        quote_view = _quote_view(
            evidence,
            locator,
            max_quote_chars,
            verification_method="not_found",
            grounding_status="unverified",
            verified=False,
        )
        issue = _issue(
            "quote_not_found",
            "path supporting evidence could not be located in stored documents",
            reference=locator,
        )
        return [
            EvidenceRecord(
                record_id=_record_id(root_id, relation, locator),
                relation=relation,
                status="unverified",
                quote=quote_view,
                graph=graph,
                attributes={"step_index": step_index} if step_index is not None else {},
                issues=[issue],
            )
        ]

    def build_roots(self, query: EvidenceTrailQuery) -> list[EvidenceChain]:
        roots: list[EvidenceChain] = []

        # Hypothesis chain steps.
        for step_index, step in enumerate(self.dossier.hypothesis.chain):
            step_graph = self._step_graph(
                from_entity=step.from_entity,
                to_entity=step.to_entity,
                direction=step.direction,
                confidence=step.confidence,
                step_index=step.step,
            )
            records: list[EvidenceRecord] = []
            quote_pmids = {quote.pmid for quote in step.evidence_quotes}
            for quote_index, quote in enumerate(step.evidence_quotes):
                locator = f"hypothesis.chain[{step_index}].evidence_quotes[{quote_index}]"
                records.append(
                    self.resolve_quote_for_pmid(
                        root_id=f"chain_step:{step.step}",
                        relation="chain_quote",
                        locator=locator,
                        pmid=quote.pmid,
                        quote=quote.quote,
                        max_quote_chars=query.max_quote_chars,
                        graph=step_graph,
                        attributes={"step": step.step, "role": step.role},
                    )
                )
            for pmid_index, pmid in enumerate(step.pmids):
                if pmid in quote_pmids:
                    continue
                locator = f"hypothesis.chain[{step_index}].pmids[{pmid_index}]"
                records.append(
                    self.resolve_pmid_citation(
                        root_id=f"chain_step:{step.step}",
                        relation="chain_pmid",
                        locator=locator,
                        pmid=pmid,
                        graph=step_graph,
                        attributes={"step": step.step, "role": step.role},
                    )
                )
            roots.append(
                EvidenceChain(
                    root_id=f"chain_step:{step.step}",
                    root_kind="chain_step",
                    title=(
                        f"Step {step.step}: {step.role} — {step.from_entity} → {step.to_entity}"
                    ),
                    summary=step.mechanism,
                    status=_aggregate_status(records),
                    attributes={
                        "step": step.step,
                        "role": step.role,
                        "from_entity": step.from_entity,
                        "to_entity": step.to_entity,
                        "direction": step.direction,
                        "confidence": step.confidence,
                        "confidence_rationale": step.confidence_rationale,
                        "pmids": list(step.pmids),
                    },
                    records=records,
                    graph=step_graph,
                )
            )

        # Protocol items with citation-only PMIDs.
        protocol_sections: tuple[tuple[str, str], ...] = (
            ("models", "Model"),
            ("cell_lines", "Cell line"),
            ("doses", "Dose"),
            ("controls", "Control"),
            ("readouts", "Readout"),
            ("falsification_criteria", "Falsification criterion"),
        )
        for section_name, section_label in protocol_sections:
            items = getattr(self.dossier.experimental_protocol, section_name)
            for item_index, item in enumerate(items):
                linked_steps = list(getattr(item, "linked_steps", []))
                step_graphs = [
                    self._step_graph(
                        from_entity=step.from_entity,
                        to_entity=step.to_entity,
                        direction=step.direction,
                        confidence=step.confidence,
                        step_index=step.step,
                    )
                    for step in self.dossier.hypothesis.chain
                    if step.step in linked_steps
                ]
                node_ids = sorted({node for graph in step_graphs for node in graph.node_ids})
                protocol_graph: EvidenceGraphContext | None = None
                if node_ids:
                    labels = [
                        label
                        for graph in step_graphs
                        for node, label in zip(graph.node_ids, graph.labels, strict=False)
                        if node in node_ids
                    ]
                    protocol_graph = EvidenceGraphContext(
                        node_ids=node_ids,
                        labels=list(dict.fromkeys(labels)),
                        kinds=["entity"] * len(node_ids),
                        community_ids=_merge_communities(self.community_by_node, node_ids),
                    )
                item_name = str(
                    getattr(item, "name", None)
                    or getattr(item, "criterion", None)
                    or getattr(item, "agent", None)
                    or f"{section_label} {item_index + 1}"
                )
                root_id = f"protocol_item:{section_name}:{item_index}"
                records = []
                for pmid_index, pmid in enumerate(item.pmids):
                    locator = (
                        f"experimental_protocol.{section_name}[{item_index}].pmids[{pmid_index}]"
                    )
                    records.append(
                        self.resolve_pmid_citation(
                            root_id=root_id,
                            relation="protocol_pmid",
                            locator=locator,
                            pmid=pmid,
                            graph=protocol_graph,
                            attributes={"section": section_name, "linked_steps": linked_steps},
                        )
                    )
                roots.append(
                    EvidenceChain(
                        root_id=root_id,
                        root_kind="protocol_item",
                        title=f"{section_label}: {item_name}",
                        summary=str(
                            getattr(item, "rationale", None)
                            or getattr(item, "description", None)
                            or ""
                        ),
                        status=_aggregate_status(records),
                        attributes={
                            "section": section_name,
                            "index": item_index,
                            "linked_steps": linked_steps,
                            "pmids": list(item.pmids),
                        },
                        records=records,
                        graph=protocol_graph,
                        issues=(
                            [
                                _issue(
                                    "missing_quote",
                                    "protocol item carries PMID citations but no quote",
                                    reference=root_id,
                                )
                            ]
                            if item.pmids and not records
                            else []
                        ),
                    )
                )

        # Extracted claims grouped by claim key.
        for claim_key in sorted(self.claims_by_key):
            claims = self.claims_by_key[claim_key]
            first = claims[0]
            claim_graph = self.claim_graph(first)
            root_id = f"claim:{claim_key}"
            records = []
            for claim in claims:
                records.extend(
                    self.resolve_claim_records(
                        root_id=root_id,
                        relation="claim_evidence",
                        locator_prefix=f"claims[{claim_key}]",
                        claim=claim,
                        max_quote_chars=query.max_quote_chars,
                    )
                )
            roots.append(
                EvidenceChain(
                    root_id=root_id,
                    root_kind="claim",
                    title=f"{first.subject} {first.predicate} {first.object}",
                    summary=f"Claim key {claim_key}",
                    status=_aggregate_status(records),
                    attributes={
                        "claim_key": claim_key,
                        "polarity": first.polarity,
                        "qualifiers": list(first.qualifiers or []),
                        "document_ids": sorted({claim.document_id for claim in claims}),
                    },
                    records=records,
                    graph=claim_graph,
                )
            )

        # Bridge candidates.
        for row in self.bridges:
            entity = self.entity_repo.get(row.entity_id)
            entity_name = entity.name if entity is not None else row.entity_id
            entity_type = (
                entity.entity_type.value
                if entity is not None
                else str((row.details or {}).get("entity_type") or "OTHER")
            )
            details = dict(row.details or {})
            pmids_a = [str(item) for item in details.get("pmids_a", []) if item]
            pmids_c = [str(item) for item in details.get("pmids_c", []) if item]
            root_id = f"bridge:{row.entity_id}"
            bridge_graph = EvidenceGraphContext(
                node_ids=[row.entity_id],
                labels=[entity_name],
                kinds=[entity_type],
                community_ids=_merge_communities(self.community_by_node, [row.entity_id]),
                bridge_entity_id=row.entity_id,
                bridge_rank=int(row.rank),
            )
            records = []
            for index, pmid in enumerate(pmids_a):
                records.append(
                    self.resolve_pmid_citation(
                        root_id=root_id,
                        relation="bridge_pmid",
                        locator=f"bridges[{row.rank}].pmids_a[{index}]",
                        pmid=pmid,
                        graph=bridge_graph,
                        attributes={"side": "A"},
                    )
                )
            for index, pmid in enumerate(pmids_c):
                records.append(
                    self.resolve_pmid_citation(
                        root_id=root_id,
                        relation="bridge_pmid",
                        locator=f"bridges[{row.rank}].pmids_c[{index}]",
                        pmid=pmid,
                        graph=bridge_graph,
                        attributes={"side": "C"},
                    )
                )
            normalized_name = " ".join(entity_name.split()).strip().casefold()
            matched_claims = [
                claim
                for claim in self.claims
                if " ".join(claim.subject.split()).strip().casefold() == normalized_name
                or " ".join(claim.object.split()).strip().casefold() == normalized_name
            ]
            matched_claims.sort(
                key=lambda item: (item.document_id, _claim_key(item), item.chunk_index)
            )
            for claim_index, claim in enumerate(matched_claims):
                records.extend(
                    self.resolve_claim_records(
                        root_id=root_id,
                        relation="bridge_claim",
                        locator_prefix=f"bridges[{row.rank}].supporting_claims[{claim_index}]",
                        claim=claim,
                        max_quote_chars=query.max_quote_chars,
                        graph=bridge_graph,
                    )
                )
            roots.append(
                EvidenceChain(
                    root_id=root_id,
                    root_kind="bridge",
                    title=f"Bridge {entity_name} ({row.entity_id})",
                    summary=(
                        f"Rank {row.rank} · score {row.score:.4g} · "
                        f"A/C papers {row.paper_count_a}/{row.paper_count_c}"
                    ),
                    status=_aggregate_status(records),
                    attributes={
                        "entity_id": row.entity_id,
                        "name": entity_name,
                        "entity_type": entity_type,
                        "rank": int(row.rank),
                        "score": float(row.score),
                        "novelty_flag": bool(row.novelty_flag),
                        "paper_count_a": int(row.paper_count_a),
                        "paper_count_c": int(row.paper_count_c),
                        "pmids_a": pmids_a,
                        "pmids_c": pmids_c,
                    },
                    records=records,
                    graph=bridge_graph,
                )
            )

        # Bridge paths.
        for path_index, path in enumerate(self.paths):
            root_id = f"bridge_path:{path.path_hash}"
            path_graph = self._path_graph(path)
            records = []
            covered_documents: set[str] = set()
            for claim_index, claim_key in enumerate(path.supporting_claims):
                locator = f"bridge_paths[{path_index}].supporting_claims[{claim_index}]"
                claims = self.claims_by_key.get(claim_key, [])
                if not claims:
                    dangling_issue = _issue(
                        "dangling_claim",
                        f"bridge path references missing claim {claim_key}",
                        severity="error",
                        reference=claim_key,
                    )
                    records.append(
                        EvidenceRecord(
                            record_id=_record_id(root_id, "path_claim", locator, claim_key),
                            relation="path_claim",
                            status="dangling_reference",
                            claim=EvidenceClaimView(claim_key=claim_key),
                            graph=path_graph,
                            issues=[dangling_issue],
                        )
                    )
                    continue
                for claim in claims:
                    claim_records = self.resolve_claim_records(
                        root_id=root_id,
                        relation="path_claim",
                        locator_prefix=locator,
                        claim=claim,
                        max_quote_chars=query.max_quote_chars,
                        graph=path_graph,
                    )
                    for record in claim_records:
                        if record.document is not None:
                            covered_documents.add(record.document.id)
                    records.extend(claim_records)
            for pmid_index, pmid in enumerate(path.supporting_pmids):
                locator = f"bridge_paths[{path_index}].supporting_pmids[{pmid_index}]"
                document = self.document_for_pmid(pmid)
                if document is not None and document.id in covered_documents:
                    continue
                records.append(
                    self.resolve_pmid_citation(
                        root_id=root_id,
                        relation="path_pmid",
                        locator=locator,
                        pmid=pmid,
                        graph=path_graph,
                    )
                )
            supporting_paper_ids: list[int] = []
            for document_index, document_ref in enumerate(path.supporting_documents):
                locator = f"bridge_paths[{path_index}].supporting_documents[{document_index}]"
                paper = None
                if document_ref.isdigit():
                    paper = self.paper_by_id.get(int(document_ref)) or PaperRepository(
                        self.session
                    ).get(int(document_ref))
                if paper is None:
                    paper = self.paper_for_pmid(document_ref)
                if paper is None:
                    dangling_issue = _issue(
                        "dangling_document",
                        f"bridge path references missing document {document_ref}",
                        severity="error",
                        reference=document_ref,
                    )
                    records.append(
                        EvidenceRecord(
                            record_id=_record_id(root_id, "path_document", locator, document_ref),
                            relation="path_document",
                            status="dangling_reference",
                            graph=path_graph,
                            issues=[dangling_issue],
                        )
                    )
                    continue
                supporting_paper_ids.append(paper.id)
                document = self.document_for_paper(paper)
                if document.id in covered_documents:
                    continue
                records.append(
                    EvidenceRecord(
                        record_id=_record_id(root_id, "path_document", locator, document.id),
                        relation="path_document",
                        status="missing_quote",
                        document=document,
                        graph=path_graph,
                        issues=[
                            _issue(
                                "missing_quote",
                                f"path document {paper.id} has no attached quote",
                                reference=locator,
                            )
                        ],
                    )
                )
            for evidence_index, evidence in enumerate(path.supporting_evidence):
                locator = f"bridge_paths[{path_index}].supporting_evidence[{evidence_index}]"
                records.extend(
                    self._path_evidence_records(
                        root_id=root_id,
                        locator=locator,
                        evidence=evidence,
                        supporting_pmids=path.supporting_pmids,
                        supporting_paper_ids=supporting_paper_ids,
                        max_quote_chars=query.max_quote_chars,
                        graph=path_graph,
                    )
                )
            for step_index, path_step in enumerate(path.steps):
                step_graph = path_graph.model_copy(update={"step_index": step_index})
                for evidence_index, step_evidence in enumerate(path_step.evidence):
                    locator = (
                        f"bridge_paths[{path_index}].steps[{step_index}].evidence[{evidence_index}]"
                    )
                    records.extend(
                        self._path_evidence_records(
                            root_id=root_id,
                            locator=locator,
                            evidence=step_evidence,
                            supporting_pmids=path.supporting_pmids,
                            supporting_paper_ids=supporting_paper_ids,
                            max_quote_chars=query.max_quote_chars,
                            graph=step_graph,
                            step_index=step_index,
                            relation="path_step_evidence",
                        )
                    )
            roots.append(
                EvidenceChain(
                    root_id=root_id,
                    root_kind="bridge_path",
                    title=(f"Path {path.rank}: " + " → ".join(path.labels or path.nodes)),
                    summary=(f"{path.path_kind} · hops {path.hops} · score {path.score:.4g}"),
                    status=_aggregate_status(records),
                    attributes={
                        "path_hash": path.path_hash,
                        "path_kind": path.path_kind,
                        "rank": path.rank,
                        "hops": path.hops,
                        "score": path.score,
                        "crosses_communities": path.crosses_communities,
                        "community_ids": list(path.community_ids),
                        "nodes": list(path.nodes),
                        "labels": list(path.labels),
                        "source_anchors": list(path.source_anchors),
                        "target_anchors": list(path.target_anchors),
                        "score_components": dict(path.score_components),
                    },
                    records=records,
                    graph=path_graph,
                )
            )
        return roots


def build_pipeline_evidence_trail(
    engine: Engine,
    run_id: str,
    query: EvidenceTrailQuery | None = None,
) -> EvidenceTrailView:
    """Build a bounded read-only evidence trail for a pipeline run."""
    resolved_query = query or EvidenceTrailQuery()
    with session_scope(engine) as session:
        run = RunRepository(session).get(run_id)
        if run is None:
            raise LookupError(f"run not found: {run_id}")
        hypotheses = HypothesisRepository(session).list_for_run(run_id)
        if not hypotheses or not isinstance(hypotheses[-1].dossier, dict):
            raise ValueError(f"run {run_id} has no validated dossier")
        try:
            dossier = Dossier.model_validate(hypotheses[-1].dossier)
        except Exception as exc:
            raise ValueError(f"run {run_id} dossier could not be validated: {exc}") from exc
        manifest = dict(run.manifest or {})
        resolver = _PipelineResolver(
            session=session,
            run=run,
            dossier=dossier,
            manifest=manifest,
        )
        roots = resolver.build_roots(resolved_query)
    accumulator = _Accumulator(resolved_query)
    return accumulator.build(
        subject_kind="pipeline_run",
        subject_id=run_id,
        roots=roots,
    )


class _LocalResolver:
    def __init__(
        self,
        *,
        session: Any,
        run: LocalRun,
        report: LocalDiscoveryReport,
    ) -> None:
        self.session = session
        self.run = run
        self.report = report
        document_ids = sorted({int(item) for item in report.document_ids})
        self.document_ids = document_ids
        paper_repo = PaperRepository(session)
        paper_by_id = {paper.id: paper for paper in paper_repo.get_many(document_ids)}
        ingestion_repo = IngestionRepository(session)
        jobs_by_id = {
            document_id: ingestion_repo.get_completed_by_document_id(document_id)
            for document_id in document_ids
        }
        self.paper_by_id = paper_by_id
        self.job_by_id = jobs_by_id
        self.document_by_id: dict[int, EvidenceDocumentView] = {}
        for document_id in document_ids:
            local_document = _local_document(
                document_id,
                paper_by_id.get(document_id),
                jobs_by_id.get(document_id),
            )
            summary = _study_metadata_summary(session, document_id)
            self.document_by_id[document_id] = (
                local_document.model_copy(update={"study_metadata": summary})
                if summary
                else local_document
            )
        self.document_repo = DocumentRepository(session)
        self._chunk_cache: dict[int, dict[int, DocumentChunk]] = {}
        self.claims = (
            LocalKnowledgeRepository(session).get_claims(document_ids) if document_ids else []
        )
        self.claims_by_key: dict[str, list[StoredClaim]] = {}
        for claim in self.claims:
            self.claims_by_key.setdefault(_claim_key(claim), []).append(claim)
        for values in self.claims_by_key.values():
            values.sort(key=lambda item: (item.document_id, item.chunk_index, _claim_key(item)))
        self.community_by_node = _community_map(report.communities)
        self.graph_available = bool(report.communities or report.bridge_paths)
        self.paper_by_pmid: dict[str, Paper] = {}
        for paper in paper_by_id.values():
            pmid = (paper.pmid or "").strip()
            if pmid:
                self.paper_by_pmid[pmid] = paper

    def chunks_for(self, document_id: int) -> dict[int, DocumentChunk]:
        if document_id not in self._chunk_cache:
            self._chunk_cache[document_id] = {
                chunk.chunk_index: chunk for chunk in self.document_repo.get_chunks(document_id)
            }
        return self._chunk_cache[document_id]

    def graph_warning(self) -> list[EvidenceIssue]:
        if self.graph_available:
            return []
        return [
            _issue(
                "graph_unavailable",
                "stored report has no persisted community or bridge-path graph context",
            )
        ]

    def resolve_local_quote(
        self,
        *,
        root_id: str,
        relation: str,
        locator: str,
        document_id: int,
        chunk_index: int,
        quote: str,
        max_quote_chars: int,
        graph: EvidenceGraphContext | None = None,
        claim: EvidenceClaimView | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> EvidenceRecord:
        document = self.document_by_id.get(document_id)
        if document is None:
            issue = _issue(
                "dangling_document",
                f"evidence references missing document {document_id}",
                severity="error",
                reference=str(document_id),
            )
            return EvidenceRecord(
                record_id=_record_id(root_id, relation, locator, f"document:{document_id}"),
                relation=relation,
                status="dangling_reference",
                quote=_quote_view(
                    quote,
                    locator,
                    max_quote_chars,
                    chunk_index=chunk_index,
                    grounding_status="unresolved",
                    verification_method="not_checked",
                ),
                claim=claim,
                document=None,
                graph=graph,
                attributes=dict(attributes or {}),
                issues=[issue],
            )
        chunk = self.chunks_for(document_id).get(chunk_index)
        if chunk is None:
            issue = _issue(
                "dangling_chunk",
                f"evidence references missing chunk {chunk_index} of document {document_id}",
                severity="error",
                reference=f"document:{document_id}:chunk:{chunk_index}",
            )
            return EvidenceRecord(
                record_id=_record_id(
                    root_id,
                    relation,
                    locator,
                    f"{document.id}:chunk:{chunk_index}",
                ),
                relation=relation,
                status="dangling_reference",
                quote=_quote_view(
                    quote,
                    locator,
                    max_quote_chars,
                    chunk_index=chunk_index,
                    grounding_status="unresolved",
                    verification_method="not_checked",
                ),
                claim=claim,
                document=document,
                graph=graph,
                attributes=dict(attributes or {}),
                issues=[issue],
            )
        span = locate_chunk_evidence_span(
            quote,
            chunk,
            document_id=document_id,
            chunk_index=chunk_index,
        )
        if span is None:
            issue = _issue(
                "quote_not_found",
                f"quote could not be located in document {document_id} chunk {chunk_index}",
                reference=locator,
            )
            return EvidenceRecord(
                record_id=_record_id(root_id, relation, locator, document.id),
                relation=relation,
                status="unverified",
                quote=_quote_view(
                    quote,
                    locator,
                    max_quote_chars,
                    chunk_index=chunk_index,
                    section_index=chunk.section_index,
                    page=chunk.page,
                    verification_method="not_found",
                    grounding_status="unverified",
                    verified=False,
                ),
                claim=claim,
                document=document,
                graph=graph,
                attributes=dict(attributes or {}),
                issues=[issue],
            )
        quote_view = _quote_from_span(span, locator, max_quote_chars)
        return EvidenceRecord(
            record_id=_record_id(root_id, relation, locator, document.id),
            relation=relation,
            status="verified",
            quote=quote_view,
            claim=claim,
            document=document,
            graph=graph,
            attributes=dict(attributes or {}),
        )

    def resolve_pmid_reference(
        self,
        *,
        root_id: str,
        relation: str,
        locator: str,
        pmid: str,
        quote: str | None,
        max_quote_chars: int,
        graph: EvidenceGraphContext | None = None,
    ) -> EvidenceRecord:
        paper = self.paper_by_pmid.get(pmid)
        if paper is None:
            paper = PaperRepository(self.session).get_by_source_id(PaperSource.PUBMED, pmid)
        document: EvidenceDocumentView | None = None
        if paper is not None:
            document = EvidenceDocumentView(
                kind="paper",
                id=f"pmid:{pmid}",
                paper_id=paper.id,
                title=paper.title,
                authors=list(paper.authors or []),
                year=paper.pub_year,
                journal=paper.journal,
                pmid=paper.pmid,
                doi=paper.doi,
                content_hash=paper.content_hash,
            )
        if quote:
            if document is None or paper is None:
                return EvidenceRecord(
                    record_id=_record_id(root_id, relation, locator, f"pmid:{pmid}"),
                    relation=relation,
                    status="missing_document",
                    quote=_quote_view(
                        quote,
                        locator,
                        max_quote_chars,
                        grounding_status="unresolved",
                        verification_method="not_checked",
                    ),
                    graph=graph,
                    issues=[
                        _issue(
                            "missing_document",
                            f"cited PMID {pmid} has no stored paper document",
                            reference=f"pmid:{pmid}",
                        )
                    ],
                )
            chunks = self.chunks_for(paper.id)
            located = None
            for chunk_index in sorted(chunks):
                span = locate_chunk_evidence_span(
                    quote,
                    chunks[chunk_index],
                    document_id=paper.id,
                    chunk_index=chunk_index,
                )
                if span is not None:
                    located = span
                    break
            if located is None and not chunks:
                full_text = f"{paper.title}\n{paper.abstract or ''}"
                span = locate_evidence_span(quote, full_text, chunk_index=0)
                if span is not None:
                    located = span
            if located is None:
                return EvidenceRecord(
                    record_id=_record_id(root_id, relation, locator, document.id),
                    relation=relation,
                    status="unverified",
                    quote=_quote_view(
                        quote,
                        locator,
                        max_quote_chars,
                        verification_method="not_found",
                        grounding_status="unverified",
                        verified=False,
                    ),
                    document=document,
                    graph=graph,
                    issues=[
                        _issue(
                            "quote_not_found",
                            f"quote could not be located in stored paper {pmid}",
                            reference=locator,
                        )
                    ],
                )
            return EvidenceRecord(
                record_id=_record_id(root_id, relation, locator, document.id),
                relation=relation,
                status="verified",
                quote=_quote_from_span(located, locator, max_quote_chars),
                document=document,
                graph=graph,
            )
        if document is None:
            return EvidenceRecord(
                record_id=_record_id(root_id, relation, locator, f"pmid:{pmid}"),
                relation=relation,
                status="missing_document",
                graph=graph,
                issues=[
                    _issue(
                        "missing_document",
                        f"cited PMID {pmid} has no stored paper document",
                        reference=f"pmid:{pmid}",
                    )
                ],
            )
        return EvidenceRecord(
            record_id=_record_id(root_id, relation, locator, document.id),
            relation=relation,
            status="missing_quote",
            document=document,
            graph=graph,
            issues=[
                _issue(
                    "missing_quote",
                    f"PMID {pmid} is cited without a stored quote",
                    reference=locator,
                )
            ],
        )

    def claim_graph(self, claim: StoredClaim) -> EvidenceGraphContext:
        subject_id = f"concept:{claim.subject_normalized}"
        object_id = f"concept:{claim.object_normalized}"
        node_ids = [subject_id, object_id]
        return EvidenceGraphContext(
            node_ids=node_ids,
            labels=[claim.subject, claim.object],
            kinds=["concept", "concept"],
            edge=EvidenceGraphEdge(
                source=subject_id,
                target=object_id,
                kind="claim",
                weight=float(claim.confidence),
                predicate=claim.predicate,
            ),
            community_ids=_merge_communities(self.community_by_node, node_ids),
        )

    def resolve_claim_records(
        self,
        *,
        root_id: str,
        relation: str,
        locator_prefix: str,
        claim: StoredClaim,
        max_quote_chars: int,
        graph: EvidenceGraphContext | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> list[EvidenceRecord]:
        records: list[EvidenceRecord] = []
        claim_view = _claim_view(claim)
        claim_graph = graph or self.claim_graph(claim)
        spans = list(claim.evidence)
        if not spans:
            spans = [
                EvidenceSpan(
                    document_id=claim.document_id,
                    chunk_index=claim.chunk_index,
                    quote=claim.evidence_quote,
                    quote_hash=quote_hash(claim.evidence_quote),
                    verified=False,
                )
            ]
        for index, span in enumerate(spans):
            locator = f"{locator_prefix}.evidence[{index}]" if claim.evidence else locator_prefix
            document_id = span.document_id or claim.document_id
            record = self.resolve_local_quote(
                root_id=root_id,
                relation=relation,
                locator=locator,
                document_id=document_id,
                chunk_index=span.chunk_index,
                quote=span.quote,
                max_quote_chars=max_quote_chars,
                graph=claim_graph,
                claim=claim_view,
                attributes=dict(attributes or {}),
            )
            if (
                record.status == "verified"
                and span.quote_hash
                and record.quote is not None
                and record.quote.quote_sha256 != span.quote_hash
            ):
                record.issues.append(
                    _issue(
                        "quote_hash_mismatch",
                        "stored evidence quote hash does not match quote text",
                        reference=locator,
                    )
                )
                record.status = "unverified"
                record.quote = record.quote.model_copy(
                    update={"grounding_status": "unverified", "verified": False}
                )
            records.append(record)
        return records

    def _hypothesis_graph(self, hypothesis_index: int) -> EvidenceGraphContext:
        hypothesis = self.report.hypotheses[hypothesis_index]
        node_ids = [f"concept:{normalize_entity_name(name)}" for name in hypothesis.mechanism_chain]
        labels = list(hypothesis.mechanism_chain)
        first = node_ids[0] if node_ids else ""
        last = node_ids[-1] if node_ids else ""
        return EvidenceGraphContext(
            node_ids=node_ids,
            labels=labels,
            kinds=["concept"] * len(node_ids),
            edge=(
                EvidenceGraphEdge(
                    source=first,
                    target=last,
                    kind="hypothesis_chain",
                    weight=float(hypothesis.confidence),
                )
                if first and last and first != last
                else None
            ),
            community_ids=_merge_communities(self.community_by_node, node_ids),
        )

    def _pattern_graph(self, pattern_index: int) -> EvidenceGraphContext:
        pattern = self.report.patterns[pattern_index]
        concepts = list(dict.fromkeys([*pattern.concepts, pattern.subject, pattern.object]))
        node_ids = [f"concept:{normalize_entity_name(name)}" for name in concepts if name]
        subject_node = f"concept:{normalize_entity_name(pattern.subject)}"
        object_node = f"concept:{normalize_entity_name(pattern.object)}"
        edge = (
            EvidenceGraphEdge(
                source=subject_node,
                target=object_node,
                kind=f"pattern:{pattern.kind}",
                weight=float(pattern.score),
                predicate=pattern.relation or pattern.kind,
            )
            if subject_node and object_node
            else None
        )
        return EvidenceGraphContext(
            node_ids=node_ids,
            labels=concepts,
            kinds=["concept"] * len(node_ids),
            edge=edge,
            community_ids=_merge_communities(self.community_by_node, node_ids),
        )

    def _bridge_graph(self, bridge_index: int) -> EvidenceGraphContext:
        bridge = self.report.bridges[bridge_index]
        node_id = f"concept:{bridge.normalized_name}"
        return EvidenceGraphContext(
            node_ids=[node_id],
            labels=[bridge.concept],
            kinds=[bridge.concept_type],
            community_ids=_merge_communities(self.community_by_node, [node_id]),
        )

    def _path_graph(self, path_index: int) -> EvidenceGraphContext:
        path = self.report.bridge_paths[path_index]
        return EvidenceGraphContext(
            node_ids=list(path.nodes),
            labels=list(path.labels or path.nodes),
            kinds=["graph_node"] * len(path.nodes),
            community_ids=sorted({cid for cid in path.community_ids if cid}),
            path_hash=path.path_hash,
            path_rank=path.rank,
            path_kind=path.path_kind,
        )

    def _claims_matching_quote(self, quote: str) -> list[StoredClaim]:
        matches: list[StoredClaim] = []
        for claim in self.claims:
            quotes = {claim.evidence_quote, *(span.quote for span in claim.evidence)}
            if quote in quotes:
                matches.append(claim)
        matches.sort(key=lambda item: (item.document_id, _claim_key(item), item.chunk_index))
        return matches

    def _path_evidence_records(
        self,
        *,
        root_id: str,
        locator: str,
        evidence: str,
        supporting_document_ids: Sequence[int],
        max_quote_chars: int,
        graph: EvidenceGraphContext,
        step_index: int | None = None,
        relation: str = "path_evidence",
    ) -> list[EvidenceRecord]:
        records: list[EvidenceRecord] = []
        matches = self._claims_matching_quote(evidence)
        for claim in matches:
            records.extend(
                self.resolve_claim_records(
                    root_id=root_id,
                    relation=relation,
                    locator_prefix=locator,
                    claim=claim,
                    max_quote_chars=max_quote_chars,
                    graph=graph,
                    attributes={"step_index": step_index} if step_index is not None else {},
                )
            )
        if records:
            return records
        # If supporting_evidence is a document id rather than a quote, link to it.
        if evidence.isdigit():
            document_id = int(evidence)
            document = self.document_by_id.get(document_id)
            if document is not None:
                return [
                    EvidenceRecord(
                        record_id=_record_id(root_id, relation, locator, f"document:{document_id}"),
                        relation=relation,
                        status="missing_quote",
                        document=document,
                        graph=graph,
                        attributes={"step_index": step_index} if step_index is not None else {},
                        issues=[
                            _issue(
                                "missing_quote",
                                f"path references document {document_id} without a quote",
                                reference=locator,
                            )
                        ],
                    )
                ]
        for document_id in sorted(set(supporting_document_ids)):
            document = self.document_by_id.get(document_id)
            if document is None:
                continue
            chunks = self.chunks_for(document_id)
            for chunk_index in sorted(chunks):
                span = locate_chunk_evidence_span(
                    evidence,
                    chunks[chunk_index],
                    document_id=document_id,
                    chunk_index=chunk_index,
                )
                if span is not None:
                    records.append(
                        self.resolve_local_quote(
                            root_id=root_id,
                            relation=relation,
                            locator=locator,
                            document_id=document_id,
                            chunk_index=chunk_index,
                            quote=evidence,
                            max_quote_chars=max_quote_chars,
                            graph=graph,
                            attributes=(
                                {"step_index": step_index} if step_index is not None else {}
                            ),
                        )
                    )
                    break
        if records:
            return records
        quote_view = _quote_view(
            evidence,
            locator,
            max_quote_chars,
            verification_method="not_found",
            grounding_status="unverified",
            verified=False,
        )
        return [
            EvidenceRecord(
                record_id=_record_id(root_id, relation, locator),
                relation=relation,
                status="unverified",
                quote=quote_view,
                graph=graph,
                attributes={"step_index": step_index} if step_index is not None else {},
                issues=[
                    _issue(
                        "quote_not_found",
                        "path supporting evidence could not be located in stored documents",
                        reference=locator,
                    )
                ],
            )
        ]

    def build_roots(self, query: EvidenceTrailQuery) -> list[EvidenceChain]:
        roots: list[EvidenceChain] = []

        for hypothesis_index, hypothesis in enumerate(self.report.hypotheses):
            hypothesis_graph = self._hypothesis_graph(hypothesis_index)
            root_id = f"hypothesis:{hypothesis_index + 1}"
            records = [
                self.resolve_local_quote(
                    root_id=root_id,
                    relation="hypothesis_evidence",
                    locator=f"hypotheses[{hypothesis_index}].evidence[{evidence_index}]",
                    document_id=evidence.document_id,
                    chunk_index=evidence.chunk_index,
                    quote=evidence.quote,
                    max_quote_chars=query.max_quote_chars,
                    graph=hypothesis_graph,
                )
                for evidence_index, evidence in enumerate(hypothesis.evidence)
            ]
            roots.append(
                EvidenceChain(
                    root_id=root_id,
                    root_kind="hypothesis",
                    title=f"Hypothesis {hypothesis_index + 1}: {hypothesis.statement}",
                    summary=hypothesis.rationale,
                    status=_aggregate_status(records),
                    attributes={
                        "confidence": hypothesis.confidence,
                        "mechanism_chain": list(hypothesis.mechanism_chain),
                        "assumptions": list(hypothesis.assumptions),
                        "limitations": list(hypothesis.limitations),
                        "validation_plan": list(hypothesis.validation_plan),
                    },
                    records=records,
                    graph=hypothesis_graph,
                    issues=self.graph_warning(),
                )
            )

            if hypothesis.structured_plan is not None:
                plan = hypothesis.structured_plan
                for section_index, section in enumerate(plan.sections):
                    for item_index, item in enumerate(section.items):
                        plan_root_id = (
                            f"structured_plan_item:{hypothesis_index + 1}:"
                            f"{section_index}:{item_index}"
                        )
                        plan_records: list[EvidenceRecord] = []
                        for evidence_index, reference in enumerate(item.evidence):
                            locator = (
                                f"hypotheses[{hypothesis_index}].structured_plan."
                                f"sections[{section_index}].items[{item_index}]."
                                f"evidence[{evidence_index}]"
                            )
                            if (
                                reference.document_id is not None
                                and reference.chunk_index is not None
                                and reference.quote
                            ):
                                plan_records.append(
                                    self.resolve_local_quote(
                                        root_id=plan_root_id,
                                        relation="structured_plan_evidence",
                                        locator=locator,
                                        document_id=reference.document_id,
                                        chunk_index=reference.chunk_index,
                                        quote=reference.quote,
                                        max_quote_chars=query.max_quote_chars,
                                        graph=hypothesis_graph,
                                    )
                                )
                            elif reference.pmid:
                                plan_records.append(
                                    self.resolve_pmid_reference(
                                        root_id=plan_root_id,
                                        relation="structured_plan_pmid",
                                        locator=locator,
                                        pmid=reference.pmid,
                                        quote=reference.quote,
                                        max_quote_chars=query.max_quote_chars,
                                        graph=hypothesis_graph,
                                    )
                                )
                        roots.append(
                            EvidenceChain(
                                root_id=plan_root_id,
                                root_kind="structured_plan_item",
                                title=(f"Plan: {section.title or section.name} / {item.title}"),
                                summary=item.description,
                                status=_aggregate_status(plan_records),
                                attributes={
                                    "hypothesis_index": hypothesis_index + 1,
                                    "section_name": section.name,
                                    "section_title": section.title,
                                    "item_title": item.title,
                                    "linked_steps": list(item.linked_steps),
                                    "pmids": list(item.pmids),
                                    "objective": plan.objective,
                                },
                                records=plan_records,
                                graph=hypothesis_graph,
                                issues=self.graph_warning(),
                            )
                        )

        for pattern_index, pattern in enumerate(self.report.patterns):
            pattern_graph = self._pattern_graph(pattern_index)
            root_id = f"pattern:{pattern.pattern_id}"
            pattern_records: list[EvidenceRecord] = []
            for evidence_index, pattern_evidence in enumerate(pattern.evidence):
                locator = f"patterns[{pattern_index}].evidence[{evidence_index}]"
                pattern_records.append(
                    self.resolve_local_quote(
                        root_id=root_id,
                        relation="pattern_evidence",
                        locator=locator,
                        document_id=pattern_evidence.document_id,
                        chunk_index=pattern_evidence.chunk_index,
                        quote=pattern_evidence.quote,
                        max_quote_chars=query.max_quote_chars,
                        graph=pattern_graph,
                        claim=EvidenceClaimView(
                            claim_key=pattern_evidence.claim_key,
                            subject=pattern_evidence.subject,
                            predicate=pattern_evidence.predicate,
                            object=pattern_evidence.object,
                            polarity=pattern_evidence.effective_polarity,
                            confidence=pattern_evidence.confidence,
                        ),
                        attributes={
                            "role": pattern_evidence.role,
                            "claim_polarity": pattern_evidence.claim_polarity,
                            "relation_polarity": pattern_evidence.relation_polarity,
                            "effective_polarity": pattern_evidence.effective_polarity,
                            "confidence": pattern_evidence.confidence,
                        },
                    )
                )
            roots.append(
                EvidenceChain(
                    root_id=root_id,
                    root_kind="pattern",
                    title=f"{pattern.kind}: {pattern.title}",
                    summary=pattern.summary,
                    status=_aggregate_status(pattern_records),
                    attributes={
                        "pattern_id": pattern.pattern_id,
                        "kind": pattern.kind,
                        "subject": pattern.subject,
                        "object": pattern.object,
                        "relation": pattern.relation,
                        "score": pattern.score,
                        "confidence": pattern.confidence,
                        "document_ids": list(pattern.document_ids),
                        "claim_keys": list(pattern.claim_keys),
                    },
                    records=pattern_records,
                    graph=pattern_graph,
                    issues=self.graph_warning(),
                )
            )

        for bridge_index, bridge in enumerate(self.report.bridges):
            bridge_graph = self._bridge_graph(bridge_index)
            root_id = f"bridge:{bridge.normalized_name}"
            bridge_records: list[EvidenceRecord] = []
            for claim_index, supporting_claim in enumerate(bridge.supporting_claims):
                locator = f"bridges[{bridge_index}].supporting_claims[{claim_index}]"
                claim_view = EvidenceClaimView(
                    claim_key=None,
                    subject=supporting_claim.subject,
                    predicate=supporting_claim.predicate,
                    object=supporting_claim.object,
                    polarity=supporting_claim.polarity,
                    qualifiers=list(supporting_claim.qualifiers),
                    confidence=supporting_claim.confidence,
                )
                if supporting_claim.evidence:
                    for span_index, span in enumerate(supporting_claim.evidence):
                        span_locator = f"{locator}.evidence[{span_index}]"
                        document = self.document_by_id.get(
                            span.document_id or supporting_claim.document_id
                        )
                        if document is None:
                            bridge_records.append(
                                EvidenceRecord(
                                    record_id=_record_id(
                                        root_id,
                                        "bridge_claim_quote",
                                        span_locator,
                                        f"document:{supporting_claim.document_id}",
                                    ),
                                    relation="bridge_claim_quote",
                                    status="dangling_reference",
                                    quote=_quote_view(
                                        span.quote,
                                        span_locator,
                                        query.max_quote_chars,
                                        chunk_index=span.chunk_index,
                                        grounding_status="unresolved",
                                        verification_method="not_checked",
                                    ),
                                    claim=claim_view,
                                    graph=bridge_graph,
                                    issues=[
                                        _issue(
                                            "dangling_document",
                                            f"bridge claim references missing document "
                                            f"{span.document_id or supporting_claim.document_id}",
                                            severity="error",
                                            reference=str(
                                                span.document_id or supporting_claim.document_id
                                            ),
                                        )
                                    ],
                                )
                            )
                        else:
                            record = self.resolve_local_quote(
                                root_id=root_id,
                                relation="bridge_claim_quote",
                                locator=span_locator,
                                document_id=span.document_id or supporting_claim.document_id,
                                chunk_index=span.chunk_index,
                                quote=span.quote,
                                max_quote_chars=query.max_quote_chars,
                                graph=bridge_graph,
                                claim=claim_view,
                            )
                            bridge_records.append(record)
                else:
                    bridge_records.append(
                        self.resolve_local_quote(
                            root_id=root_id,
                            relation="bridge_claim_quote",
                            locator=locator,
                            document_id=supporting_claim.document_id,
                            chunk_index=supporting_claim.chunk_index,
                            quote=supporting_claim.evidence_quote,
                            max_quote_chars=query.max_quote_chars,
                            graph=bridge_graph,
                            claim=claim_view,
                        )
                    )
            roots.append(
                EvidenceChain(
                    root_id=root_id,
                    root_kind="bridge",
                    title=f"Bridge {bridge.concept} ({bridge.concept_type})",
                    summary=(
                        f"Score {bridge.score:.4g} · documents {bridge.document_count} · "
                        f"mentions {bridge.mention_count} · claims {bridge.claim_count}"
                    ),
                    status=_aggregate_status(bridge_records),
                    attributes={
                        "concept": bridge.concept,
                        "normalized_name": bridge.normalized_name,
                        "concept_type": bridge.concept_type,
                        "score": bridge.score,
                        "document_count": bridge.document_count,
                        "document_ids": list(bridge.document_ids),
                        "mention_count": bridge.mention_count,
                        "claim_count": bridge.claim_count,
                    },
                    records=bridge_records,
                    graph=bridge_graph,
                    issues=self.graph_warning(),
                )
            )

        for path_index, path in enumerate(self.report.bridge_paths):
            root_id = f"bridge_path:{path.path_hash}"
            path_graph = self._path_graph(path_index)
            supporting_document_ids: list[int] = []
            for document_ref in path.supporting_documents:
                if document_ref.isdigit():
                    supporting_document_ids.append(int(document_ref))
            path_records: list[EvidenceRecord] = []
            covered_documents: set[str] = set()
            for claim_index, claim_key in enumerate(path.supporting_claims):
                locator = f"bridge_paths[{path_index}].supporting_claims[{claim_index}]"
                claims = self.claims_by_key.get(claim_key, [])
                if not claims:
                    path_records.append(
                        EvidenceRecord(
                            record_id=_record_id(root_id, "path_claim", locator, claim_key),
                            relation="path_claim",
                            status="dangling_reference",
                            claim=EvidenceClaimView(claim_key=claim_key),
                            graph=path_graph,
                            issues=[
                                _issue(
                                    "dangling_claim",
                                    f"bridge path references missing claim {claim_key}",
                                    severity="error",
                                    reference=claim_key,
                                )
                            ],
                        )
                    )
                    continue
                for matched_claim in claims:
                    claim_records = self.resolve_claim_records(
                        root_id=root_id,
                        relation="path_claim",
                        locator_prefix=locator,
                        claim=matched_claim,
                        max_quote_chars=query.max_quote_chars,
                        graph=path_graph,
                    )
                    for record in claim_records:
                        if record.document is not None:
                            covered_documents.add(record.document.id)
                    path_records.extend(claim_records)
            for document_index, document_ref in enumerate(path.supporting_documents):
                locator = f"bridge_paths[{path_index}].supporting_documents[{document_index}]"
                if not document_ref.isdigit():
                    continue
                document_id = int(document_ref)
                document = self.document_by_id.get(document_id)
                if document is None:
                    path_records.append(
                        EvidenceRecord(
                            record_id=_record_id(root_id, "path_document", locator, document_ref),
                            relation="path_document",
                            status="dangling_reference",
                            graph=path_graph,
                            issues=[
                                _issue(
                                    "dangling_document",
                                    f"bridge path references missing document {document_ref}",
                                    severity="error",
                                    reference=document_ref,
                                )
                            ],
                        )
                    )
                    continue
                if document.id in covered_documents:
                    continue
                path_records.append(
                    EvidenceRecord(
                        record_id=_record_id(root_id, "path_document", locator, document.id),
                        relation="path_document",
                        status="missing_quote",
                        document=document,
                        graph=path_graph,
                        issues=[
                            _issue(
                                "missing_quote",
                                f"path document {document_id} has no attached quote",
                                reference=locator,
                            )
                        ],
                    )
                )
            for pmid_index, pmid in enumerate(path.supporting_pmids):
                locator = f"bridge_paths[{path_index}].supporting_pmids[{pmid_index}]"
                path_records.append(
                    self.resolve_pmid_reference(
                        root_id=root_id,
                        relation="path_pmid",
                        locator=locator,
                        pmid=pmid,
                        quote=None,
                        max_quote_chars=query.max_quote_chars,
                        graph=path_graph,
                    )
                )
            for evidence_index, supporting_evidence in enumerate(path.supporting_evidence):
                locator = f"bridge_paths[{path_index}].supporting_evidence[{evidence_index}]"
                path_records.extend(
                    self._path_evidence_records(
                        root_id=root_id,
                        locator=locator,
                        evidence=supporting_evidence,
                        supporting_document_ids=supporting_document_ids,
                        max_quote_chars=query.max_quote_chars,
                        graph=path_graph,
                    )
                )
            for step_index, path_step in enumerate(path.steps):
                step_graph = path_graph.model_copy(update={"step_index": step_index})
                for evidence_index, step_evidence in enumerate(path_step.evidence):
                    locator = (
                        f"bridge_paths[{path_index}].steps[{step_index}].evidence[{evidence_index}]"
                    )
                    path_records.extend(
                        self._path_evidence_records(
                            root_id=root_id,
                            locator=locator,
                            evidence=step_evidence,
                            supporting_document_ids=supporting_document_ids,
                            max_quote_chars=query.max_quote_chars,
                            graph=step_graph,
                            step_index=step_index,
                            relation="path_step_evidence",
                        )
                    )
            roots.append(
                EvidenceChain(
                    root_id=root_id,
                    root_kind="bridge_path",
                    title=(f"Path {path.rank}: " + " → ".join(path.labels or path.nodes)),
                    summary=(f"{path.path_kind} · hops {path.hops} · score {path.score:.4g}"),
                    status=_aggregate_status(path_records),
                    attributes={
                        "path_hash": path.path_hash,
                        "path_kind": path.path_kind,
                        "rank": path.rank,
                        "hops": path.hops,
                        "score": path.score,
                        "crosses_communities": path.crosses_communities,
                        "community_ids": list(path.community_ids),
                        "nodes": list(path.nodes),
                        "labels": list(path.labels),
                        "source_anchors": list(path.source_anchors),
                        "target_anchors": list(path.target_anchors),
                        "score_components": dict(path.score_components),
                    },
                    records=path_records,
                    graph=path_graph,
                    issues=self.graph_warning(),
                )
            )

        for claim_key in sorted(self.claims_by_key):
            claims = self.claims_by_key[claim_key]
            first = claims[0]
            claim_graph = self.claim_graph(first)
            root_id = f"claim:{claim_key}"
            claim_root_records: list[EvidenceRecord] = []
            for claim_item in claims:
                claim_root_records.extend(
                    self.resolve_claim_records(
                        root_id=root_id,
                        relation="claim_evidence",
                        locator_prefix=f"claims[{claim_key}]",
                        claim=claim_item,
                        max_quote_chars=query.max_quote_chars,
                    )
                )
            roots.append(
                EvidenceChain(
                    root_id=root_id,
                    root_kind="claim",
                    title=f"{first.subject} {first.predicate} {first.object}",
                    summary=f"Claim key {claim_key}",
                    status=_aggregate_status(claim_root_records),
                    attributes={
                        "claim_key": claim_key,
                        "polarity": first.polarity,
                        "qualifiers": list(first.qualifiers or []),
                        "document_ids": sorted({claim.document_id for claim in claims}),
                    },
                    records=claim_root_records,
                    graph=claim_graph,
                    issues=self.graph_warning(),
                )
            )
        return roots


def build_local_evidence_trail(
    engine: Engine,
    run_id: str,
    query: EvidenceTrailQuery | None = None,
) -> EvidenceTrailView:
    """Build a bounded read-only evidence trail for a local discovery run."""
    resolved_query = query or EvidenceTrailQuery()
    with session_scope(engine) as session:
        run = LocalRunRepository(session).get(run_id)
        if run is None:
            raise LookupError(f"local run not found: {run_id}")
        if not isinstance(run.report, Mapping):
            raise ValueError(f"local run {run_id} has no verified report")
        try:
            report = LocalDiscoveryReport.model_validate(run.report)
        except Exception as exc:
            raise ValueError(f"local run {run_id} report could not be validated: {exc}") from exc
        resolver = _LocalResolver(session=session, run=run, report=report)
        roots = resolver.build_roots(resolved_query)
    accumulator = _Accumulator(resolved_query)
    return accumulator.build(
        subject_kind="local_run",
        subject_id=run_id,
        roots=roots,
    )
