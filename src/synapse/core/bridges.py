"""Stage 3: build the A-B-C bridge graph, score candidates, and persist top-K."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import networkx as nx
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from synapse.cancellation import CancellationToken, PipelineCancelledError
from synapse.core.bridge_paths import (
    BRIDGE_PATH_VERSION,
    BridgePath,
    BridgePathConstraints,
    find_bridge_paths,
)
from synapse.core.extraction import DEFAULT_ALLOWED_ENTITY_TYPES
from synapse.core.universal_graph import UniversalGraph
from synapse.db.base import EntityType, RunPaperSide, utcnow
from synapse.db.engine import session_scope
from synapse.db.models import Entity, Mention, Paper
from synapse.db.repositories import (
    BridgePathRepository,
    BridgeRecord,
    BridgeRepository,
    EntityRepository,
    LocalKnowledgeRepository,
    RunRepository,
)
from synapse.domains.base import DomainProfile, StoredClaim, resolve_concept_names

SCORING_VERSION = "bridge-score-v1"
PMI_CAP = 10.0


class BridgeConstraints(BaseModel):
    """Scoring, filtering, and ranking controls for Stage 3."""

    top_k: int = Field(default=20, ge=1)
    min_support_a: int = Field(default=1, ge=1)
    min_support_c: int = Field(default=1, ge=1)
    max_candidates: int = Field(default=300, ge=1)
    allowed_entity_types: frozenset[EntityType] = Field(
        default_factory=lambda: DEFAULT_ALLOWED_ENTITY_TYPES
    )
    allowed_concept_types: frozenset[str] | None = None
    specificity_lambda: float = Field(default=1.0, ge=0.0)
    freq_weight: float = Field(default=1.0, ge=0.0)
    pmi_weight: float = Field(default=1.0, ge=0.0)
    centrality_weight: float = Field(default=0.5, ge=0.0)


@dataclass(frozen=True)
class BridgeScoreComponents:
    freq_a: float
    freq_c: float
    freq_geom: float
    pmi_a: float
    pmi_c: float
    pmi_component: float
    ubiquity: float
    specificity_penalty: float
    centrality: float
    score: float


@dataclass(frozen=True)
class BridgeResult:
    run_id: str
    stage_manifest: dict[str, Any]
    bridges: list[BridgeRecord]
    paths: list[BridgePath] = field(default_factory=list)


def compute_bridge_metrics(
    *,
    a_count: int,
    c_count: int,
    total_a: int,
    total_c: int,
    background_df: int,
    background_papers: int,
    centrality: float,
    constraints: BridgeConstraints,
) -> BridgeScoreComponents:
    """Compute normalized frequency, PMI, specificity, and composite bridge score."""
    freq_a = a_count / total_a if total_a > 0 else 0.0
    freq_c = c_count / total_c if total_c > 0 else 0.0
    freq_geom = math.sqrt(freq_a * freq_c)

    if background_papers > 0 and background_df > 0:
        p_bg = background_df / background_papers
        pmi_a = math.log(freq_a / p_bg) if freq_a > 0 else 0.0
        pmi_c = math.log(freq_c / p_bg) if freq_c > 0 else 0.0
        pmi_component = min(max(0.0, min(pmi_a, pmi_c)), PMI_CAP)
        ubiquity = p_bg
        specificity_penalty = 1.0 / (1.0 + constraints.specificity_lambda * ubiquity)
    else:
        pmi_a = 0.0
        pmi_c = 0.0
        pmi_component = 0.0
        ubiquity = 0.0
        specificity_penalty = 1.0

    score = (
        (freq_geom**constraints.freq_weight)
        * ((1.0 + pmi_component) ** constraints.pmi_weight)
        * ((1.0 + centrality) ** constraints.centrality_weight)
        * specificity_penalty
    )
    return BridgeScoreComponents(
        freq_a=freq_a,
        freq_c=freq_c,
        freq_geom=freq_geom,
        pmi_a=pmi_a,
        pmi_c=pmi_c,
        pmi_component=pmi_component,
        ubiquity=ubiquity,
        specificity_penalty=specificity_penalty,
        centrality=centrality,
        score=score,
    )


def build_topic_graph(
    candidates: Mapping[str, tuple[int, int]],
    *,
    total_a: int,
    total_c: int,
) -> nx.Graph[Any]:
    """Build the bipartite A-B-C graph with topic nodes A/C and entity nodes."""
    graph: nx.Graph[Any] = nx.Graph()
    graph.add_node("A", bipartite=0, kind="topic")
    graph.add_node("C", bipartite=0, kind="topic")
    for entity_id in sorted(candidates):
        a_count, c_count = candidates[entity_id]
        graph.add_node(entity_id, bipartite=1, kind="entity")
        graph.add_edge(
            "A",
            entity_id,
            weight=a_count / total_a if total_a > 0 else 0.0,
            paper_count=a_count,
        )
        graph.add_edge(
            "C",
            entity_id,
            weight=c_count / total_c if total_c > 0 else 0.0,
            paper_count=c_count,
        )
    return graph


def build_paper_entity_graph(mentions: Iterable[tuple[int, str, str]]) -> nx.Graph[Any]:
    """Build a bipartite paper-entity graph from (paper_id, side, entity_id) triples."""
    graph: nx.Graph[Any] = nx.Graph()
    for paper_id, side, entity_id in sorted(set(mentions)):
        if side not in {"A", "C"}:
            raise ValueError(f"invalid corpus side: {side}")
        paper_node = f"paper:{paper_id}"
        entity_node = f"entity:{entity_id}"
        if paper_node in graph:
            existing_side = graph.nodes[paper_node].get("side")
            if existing_side != side:
                raise ValueError(f"paper {paper_id} appears on both sides")
        else:
            graph.add_node(
                paper_node,
                bipartite=0,
                kind="paper",
                side=side,
                paper_id=paper_id,
            )
        if entity_node not in graph:
            graph.add_node(
                entity_node,
                bipartite=1,
                kind="entity",
                entity_id=entity_id,
            )
        graph.add_edge(paper_node, entity_node)
    return graph


def compute_bridge_centrality(mentions: Sequence[tuple[int, str, str]]) -> dict[str, float]:
    """Compute normalized A-paper -> C-paper betweenness centrality per entity."""
    graph = build_paper_entity_graph(mentions)
    sources = sorted(
        str(node)
        for node, data in graph.nodes(data=True)
        if data.get("kind") == "paper" and data.get("side") == "A"
    )
    targets = sorted(
        str(node)
        for node, data in graph.nodes(data=True)
        if data.get("kind") == "paper" and data.get("side") == "C"
    )
    if not sources or not targets:
        return {}
    betweenness = nx.betweenness_centrality_subset(graph, sources, targets, normalized=True)
    centrality: dict[str, float] = {}
    for node, data in graph.nodes(data=True):
        if data.get("kind") == "entity":
            centrality[str(data["entity_id"])] = float(betweenness.get(node, 0.0))
    return dict(sorted(centrality.items()))


def _build_novelty(disjointness: Mapping[str, Any]) -> dict[str, Any]:
    direct_count = int(disjointness.get("direct_cooccurrence_count") or 0)
    direct_ratio = float(disjointness.get("direct_ratio") or 0.0)
    overlap_count = int(disjointness.get("overlap_count") or 0)
    status = str(disjointness.get("status") or "unknown")
    citation = disjointness.get("citation")
    citation_cross_links = 0
    citation_error: str | None = None
    if isinstance(citation, Mapping):
        citation_cross_links = int(citation.get("cross_link_count") or 0)
        raw_error = citation.get("error")
        citation_error = str(raw_error) if raw_error else None
    strictly_novel = direct_count == 0
    citation_novel = citation_cross_links == 0 and citation_error is None
    return {
        "direct_cooccurrence_count": direct_count,
        "direct_ratio": direct_ratio,
        "overlap_count": overlap_count,
        "disjointness_status": status,
        "citation_cross_link_count": citation_cross_links,
        "citation_error": citation_error,
        "strictly_novel": strictly_novel,
        "citation_novel": citation_novel,
        "novelty_flag": strictly_novel and citation_novel,
    }


@dataclass(frozen=True)
class _BridgeContext:
    manifest: dict[str, Any]
    scope_key: str
    novelty: dict[str, Any]
    paper_ids_a: list[int]
    paper_ids_c: list[int]
    side_by_paper: dict[int, str]
    excluded_entity_ids: set[str]
    query_entity_ids_a: set[str]
    query_entity_ids_c: set[str]


def _claim_key(claim: StoredClaim) -> str:
    return (
        claim.claim_key or f"{claim.subject_normalized}|{claim.predicate}|{claim.object_normalized}"
    )


def build_stage3_universal_graph(
    *,
    paper_mentions: Mapping[int, Mapping[str, int]],
    pmid_by_paper_id: Mapping[int, str],
    side_by_paper: Mapping[int, str],
    entity_names: Mapping[str, str],
    entity_types: Mapping[str, EntityType],
    selected_ids: Sequence[str],
    query_entity_ids_a: Sequence[str],
    query_entity_ids_c: Sequence[str],
    claims: Sequence[StoredClaim],
    resolve_entity_ids: Callable[[str], Sequence[str]],
    constraints: BridgePathConstraints,
) -> tuple[UniversalGraph, list[str], list[str], list[str]]:
    """Build a bounded universal graph of co-mentions, claims, and anchors."""
    universal = UniversalGraph()
    selected = set(selected_ids)
    query_ids = set(query_entity_ids_a) | set(query_entity_ids_c)
    mention_totals: Counter[str] = Counter()
    a_counts: Counter[str] = Counter()
    c_counts: Counter[str] = Counter()
    entity_pmids: dict[str, set[str]] = defaultdict(set)
    for paper_id in sorted(paper_mentions):
        pmid = pmid_by_paper_id.get(paper_id, str(paper_id))
        side = side_by_paper.get(paper_id)
        for entity_id, count in sorted(paper_mentions[paper_id].items()):
            mention_totals[entity_id] += int(count)
            entity_pmids[entity_id].add(pmid)
            if side == "A":
                a_counts[entity_id] += 1
            elif side == "C":
                c_counts[entity_id] += 1

    ordered_entities = sorted(
        entity_names,
        key=lambda entity_id: (
            0 if entity_id in selected or entity_id in query_ids else 1,
            -mention_totals.get(entity_id, 0),
            entity_id,
        ),
    )
    truncation_reasons: list[str] = []
    chosen_entities: list[str] = []
    for entity_id in ordered_entities:
        if len(chosen_entities) >= constraints.max_nodes:
            truncation_reasons.append("max_nodes")
            break
        chosen_entities.append(entity_id)
    entity_node_set = set(chosen_entities)
    for entity_id in chosen_entities:
        entity_type = entity_types.get(entity_id)
        universal.add_node(
            entity_id,
            kind="entity",
            label=entity_names.get(entity_id, entity_id),
            entity_id=entity_id,
            entity_type=entity_type.value if entity_type is not None else "OTHER",
            supporting_pmids=sorted(entity_pmids.get(entity_id, set())),
        )

    edge_limit_reached = False
    for paper_id in sorted(paper_mentions):
        if edge_limit_reached:
            break
        pmid = pmid_by_paper_id.get(paper_id, str(paper_id))
        mentioned = sorted(
            entity_id for entity_id in paper_mentions[paper_id] if entity_id in entity_node_set
        )
        for left, right in combinations(mentioned, 2):
            if not universal.graph.has_edge(left, right) and (
                universal.graph.number_of_edges() >= constraints.max_edges
            ):
                truncation_reasons.append("max_edges")
                edge_limit_reached = True
                break
            universal.add_edge(
                left,
                right,
                kind="co_mention",
                weight=1.0,
                supporting_pmids=[pmid],
            )

    def _claim_node_id(name: str, normalized: str) -> str:
        candidates = sorted(
            entity_id for entity_id in resolve_entity_ids(name) if entity_id in entity_node_set
        )
        if len(candidates) == 1:
            return candidates[0]
        return f"concept:{normalized}"

    def _normalize_claim_name(value: str) -> str:
        return " ".join(value.split()).strip().casefold()

    ordered_claims = sorted(
        claims,
        key=lambda claim: (
            claim.document_id,
            claim.chunk_index,
            _claim_key(claim),
            claim.subject_normalized,
            claim.predicate,
            claim.object_normalized,
        ),
    )
    for claim in ordered_claims:
        if edge_limit_reached:
            break
        subject_norm = claim.subject_normalized or _normalize_claim_name(claim.subject)
        object_norm = claim.object_normalized or _normalize_claim_name(claim.object)
        if not subject_norm or not object_norm or subject_norm == object_norm:
            continue
        subject_node = _claim_node_id(claim.subject, subject_norm)
        object_node = _claim_node_id(claim.object, object_norm)
        if subject_node == object_node:
            continue
        pmid = pmid_by_paper_id.get(claim.document_id, str(claim.document_id))
        claim_key = _claim_key(claim)
        evidence = sorted(
            {
                quote
                for quote in [
                    claim.evidence_quote,
                    *(span.quote for span in claim.evidence),
                ]
                if quote
            }
        )
        missing_nodes = [
            (node, label)
            for node, label in (
                (subject_node, claim.subject),
                (object_node, claim.object),
            )
            if not universal.has_node(node)
        ]
        if universal.graph.number_of_nodes() + len(missing_nodes) > constraints.max_nodes:
            truncation_reasons.append("max_nodes")
            continue
        for node, label in missing_nodes:
            universal.add_node(
                node,
                kind="concept",
                label=label,
                concept_type="CLAIM",
                supporting_pmids=[pmid],
                supporting_claims=[claim_key],
            )
        for node in (subject_node, object_node):
            if universal.has_node(node):
                universal.add_node(
                    node,
                    kind=str(universal.graph.nodes[node].get("kind", "concept")),
                    supporting_pmids=[pmid],
                    supporting_claims=[claim_key],
                )
        if not universal.graph.has_edge(subject_node, object_node) and (
            universal.graph.number_of_edges() >= constraints.max_edges
        ):
            truncation_reasons.append("max_edges")
            edge_limit_reached = True
            break
        universal.add_edge(
            subject_node,
            object_node,
            kind="claim",
            weight=1.0 + max(0.0, min(1.0, float(claim.confidence))),
            supporting_pmids=[pmid],
            supporting_claims=[claim_key],
            evidence=evidence,
            predicate=claim.predicate,
        )

    def _fallback_anchors(
        counts: Counter[str],
        other_counts: Counter[str],
    ) -> list[str]:
        exclusive = Counter(
            {
                entity_id: count
                for entity_id, count in counts.items()
                if entity_id in universal.graph and other_counts.get(entity_id, 0) == 0
            }
        )
        candidates = exclusive or Counter(
            {
                entity_id: count
                for entity_id, count in counts.items()
                if entity_id in universal.graph
            }
        )
        ordered = sorted(
            candidates,
            key=lambda entity_id: (
                -candidates[entity_id],
                -mention_totals.get(entity_id, 0),
                entity_id,
            ),
        )
        return ordered[:10]

    source_anchors = sorted(
        entity_id for entity_id in query_entity_ids_a if universal.has_node(entity_id)
    )
    if not source_anchors:
        source_anchors = _fallback_anchors(a_counts, c_counts)
    target_anchors = sorted(
        entity_id for entity_id in query_entity_ids_c if universal.has_node(entity_id)
    )
    if not target_anchors:
        target_anchors = _fallback_anchors(c_counts, a_counts)
    return universal, source_anchors, target_anchors, sorted(set(truncation_reasons))


class BridgeScoringStage:
    """Score A-B-C bridge candidates for a run and persist ranked results."""

    def __init__(
        self,
        *,
        engine: Engine,
        pipeline_version: str = "0.1.0",
        cancel_token: CancellationToken | None = None,
        domain_profile: DomainProfile | None = None,
    ) -> None:
        self._engine = engine
        self._pipeline_version = pipeline_version
        self._cancel_token = cancel_token
        if domain_profile is None:
            from synapse.domains.biomedical import BIOMEDICAL_PROFILE

            domain_profile = BIOMEDICAL_PROFILE
        self._domain_profile = domain_profile

    def _check_cancelled(self) -> None:
        if self._cancel_token is not None:
            self._cancel_token.raise_if_cancelled(stage="bridge_scoring")

    def _load_context(self, run_id: str) -> _BridgeContext:
        with session_scope(self._engine) as session:
            run_repo = RunRepository(session)
            run = run_repo.get(run_id)
            if run is None:
                raise LookupError(f"run not found: {run_id}")
            manifest = dict(run.manifest or {})
            corpus = manifest.get("corpus")
            if not isinstance(corpus, dict) or not corpus.get("scope_key"):
                raise ValueError(f"run {run_id} has no Stage 1 corpus scope_key in manifest")
            disjointness = manifest.get("disjointness")
            if not isinstance(disjointness, dict):
                raise ValueError(f"run {run_id} has no Stage 1 disjointness manifest")
            extraction = manifest.get("entity_extraction")
            if not isinstance(extraction, dict) or extraction.get("status") != "completed":
                raise ValueError(
                    f"run {run_id} has no completed Stage 2 entity_extraction manifest"
                )
            scope_key = str(corpus["scope_key"])

            paper_ids_a = run_repo.get_paper_ids(run_id, RunPaperSide.A)
            paper_ids_c = run_repo.get_paper_ids(run_id, RunPaperSide.C)
            side_by_paper: dict[int, str] = {paper_id: "A" for paper_id in paper_ids_a}
            for paper_id in paper_ids_c:
                if paper_id in side_by_paper:
                    raise ValueError(f"paper {paper_id} appears in both Stage 1 sides")
                side_by_paper[paper_id] = "C"

            excluded_entity_ids: set[str] = set()
            query_entity_ids_a: set[str] = set()
            query_entity_ids_c: set[str] = set()
            if run.entity_a_id:
                excluded_entity_ids.add(run.entity_a_id)
                query_entity_ids_a.add(run.entity_a_id)
            if run.entity_c_id:
                excluded_entity_ids.add(run.entity_c_id)
                query_entity_ids_c.add(run.entity_c_id)
            entities = EntityRepository(session)
            if not run.entity_a_id:
                matches_a = entities.resolve_alias(run.entity_a_text)
                query_entity_ids_a.update(match.entity_id for match in matches_a)
                if len(matches_a) == 1:
                    excluded_entity_ids.add(matches_a[0].entity_id)
            if not run.entity_c_id:
                matches_c = entities.resolve_alias(run.entity_c_text)
                query_entity_ids_c.update(match.entity_id for match in matches_c)
                if len(matches_c) == 1:
                    excluded_entity_ids.add(matches_c[0].entity_id)

        return _BridgeContext(
            manifest=manifest,
            scope_key=scope_key,
            novelty=_build_novelty(disjointness),
            paper_ids_a=paper_ids_a,
            paper_ids_c=paper_ids_c,
            side_by_paper=side_by_paper,
            excluded_entity_ids=excluded_entity_ids,
            query_entity_ids_a=query_entity_ids_a,
            query_entity_ids_c=query_entity_ids_c,
        )

    def _record_failure(self, run_id: str, error: str) -> None:
        with session_scope(self._engine) as session:
            repo = RunRepository(session)
            run = repo.get(run_id)
            if run is None:
                return
            manifest = dict(run.manifest or {})
            manifest["bridge_scoring"] = {
                "stage": "bridge_scoring",
                "status": "failed",
                "generated_at": utcnow().isoformat(),
                "pipeline_version": self._pipeline_version,
                "scoring_version": SCORING_VERSION,
                "error": error,
            }
            repo.set_manifest(run_id, manifest)

    def run(
        self,
        run_id: str,
        *,
        constraints: BridgeConstraints | None = None,
        path_constraints: BridgePathConstraints | None = None,
    ) -> BridgeResult:
        resolved = constraints or BridgeConstraints()
        resolved_paths = path_constraints or BridgePathConstraints()
        context = self._load_context(run_id)
        try:
            self._check_cancelled()
            return self._execute(run_id, context, resolved, resolved_paths)
        except PipelineCancelledError:
            raise
        except Exception as exc:
            self._record_failure(run_id, str(exc))
            raise

    def _execute(
        self,
        run_id: str,
        context: _BridgeContext,
        constraints: BridgeConstraints,
        path_constraints: BridgePathConstraints,
    ) -> BridgeResult:
        self._check_cancelled()
        allowed_concept_types = resolve_concept_names(
            explicit=constraints.allowed_concept_types,
            legacy_types=constraints.allowed_entity_types,
            legacy_default=frozenset(
                entity_type.value for entity_type in DEFAULT_ALLOWED_ENTITY_TYPES
            ),
            profile=self._domain_profile,
        )
        paper_ids = [*context.paper_ids_a, *context.paper_ids_c]
        with session_scope(self._engine) as session:
            papers_a_by_entity: dict[str, list[tuple[int, str]]] = {}
            papers_c_by_entity: dict[str, list[tuple[int, str]]] = {}
            mention_count_a: dict[str, int] = {}
            mention_count_c: dict[str, int] = {}
            entity_types: dict[str, EntityType] = {}
            entity_names: dict[str, str] = {}
            paper_mentions: dict[int, dict[str, int]] = {}
            pmid_by_paper_id: dict[int, str] = {}

            if paper_ids:
                stmt = (
                    select(
                        Mention.entity_id,
                        Mention.paper_id,
                        Mention.mention_count,
                        Paper.pmid,
                        Paper.source_id,
                        Entity.entity_type,
                        Entity.name,
                    )
                    .join(Paper, Paper.id == Mention.paper_id)
                    .join(Entity, Entity.entity_id == Mention.entity_id)
                    .where(Mention.paper_id.in_(paper_ids))
                    .order_by(Mention.entity_id, Mention.paper_id)
                )
                for row in session.execute(stmt).all():
                    entity_id = str(row.entity_id)
                    paper_id = int(row.paper_id)
                    side = context.side_by_paper.get(paper_id)
                    if side is None:
                        continue
                    pmid = str(row.pmid or row.source_id)
                    pmid_by_paper_id[paper_id] = pmid
                    entity_types.setdefault(entity_id, row.entity_type)
                    entity_names.setdefault(entity_id, str(row.name or entity_id))
                    paper_mentions.setdefault(paper_id, {})[entity_id] = int(row.mention_count)
                    if side == "A":
                        papers_a_by_entity.setdefault(entity_id, []).append((paper_id, pmid))
                        mention_count_a[entity_id] = mention_count_a.get(entity_id, 0) + int(
                            row.mention_count
                        )
                    else:
                        papers_c_by_entity.setdefault(entity_id, []).append((paper_id, pmid))
                        mention_count_c[entity_id] = mention_count_c.get(entity_id, 0) + int(
                            row.mention_count
                        )

            if paper_ids:
                missing_papers = sorted(set(paper_ids) - set(pmid_by_paper_id))
                if missing_papers:
                    paper_stmt = select(Paper.id, Paper.pmid, Paper.source_id).where(
                        Paper.id.in_(missing_papers)
                    )
                    for paper_id, raw_pmid, source_id in session.execute(paper_stmt).all():
                        pmid_by_paper_id[int(paper_id)] = str(raw_pmid or source_id)
            claims = LocalKnowledgeRepository(session).get_claims(paper_ids) if paper_ids else []

            candidates: list[tuple[str, int, int]] = []
            for entity_id in sorted(entity_types):
                if entity_id in context.excluded_entity_ids:
                    continue
                if entity_types[entity_id].value not in allowed_concept_types:
                    continue
                a_count = len(papers_a_by_entity.get(entity_id, []))
                c_count = len(papers_c_by_entity.get(entity_id, []))
                if a_count >= constraints.min_support_a and c_count >= constraints.min_support_c:
                    candidates.append((entity_id, a_count, c_count))
            candidates_total = len(candidates)
            candidates.sort(
                key=lambda item: (-(item[1] + item[2]), -min(item[1], item[2]), item[0])
            )
            candidates_truncated = candidates_total > constraints.max_candidates
            selected = candidates[: constraints.max_candidates]
            selected_ids = [entity_id for entity_id, _, _ in selected]

            mention_triples: list[tuple[int, str, str]] = []
            for entity_id, _, _ in selected:
                for paper_id, _ in papers_a_by_entity.get(entity_id, []):
                    mention_triples.append((paper_id, "A", entity_id))
                for paper_id, _ in papers_c_by_entity.get(entity_id, []):
                    mention_triples.append((paper_id, "C", entity_id))
            centrality = compute_bridge_centrality(mention_triples)

            background_papers = int(
                session.scalar(select(func.count(func.distinct(Mention.paper_id)))) or 0
            )
            global_df: dict[str, int] = {}
            if selected_ids:
                df_stmt = (
                    select(
                        Mention.entity_id,
                        func.count(func.distinct(Mention.paper_id)),
                    )
                    .where(Mention.entity_id.in_(selected_ids))
                    .group_by(Mention.entity_id)
                )
                for entity_id, count in session.execute(df_stmt).all():
                    global_df[str(entity_id)] = int(count)

            total_a = len(context.paper_ids_a)
            total_c = len(context.paper_ids_c)
            scored: list[tuple[str, int, int, BridgeScoreComponents]] = []
            for entity_id, a_count, c_count in selected:
                components = compute_bridge_metrics(
                    a_count=a_count,
                    c_count=c_count,
                    total_a=total_a,
                    total_c=total_c,
                    background_df=global_df.get(entity_id, 0),
                    background_papers=background_papers,
                    centrality=centrality.get(entity_id, 0.0),
                    constraints=constraints,
                )
                scored.append((entity_id, a_count, c_count, components))
            scored.sort(key=lambda item: (-item[3].score, -item[1], -item[2], item[0]))
            top = scored[: constraints.top_k]

            novelty_flag = bool(context.novelty["novelty_flag"])
            records: list[BridgeRecord] = []
            for rank, (entity_id, a_count, c_count, components) in enumerate(top, start=1):
                pmids_a = sorted({pmid for _, pmid in papers_a_by_entity.get(entity_id, [])})
                pmids_c = sorted({pmid for _, pmid in papers_c_by_entity.get(entity_id, [])})
                details: dict[str, Any] = {
                    "entity_type": entity_types[entity_id].value,
                    "freq_a": components.freq_a,
                    "freq_c": components.freq_c,
                    "freq_geom": components.freq_geom,
                    "pmi_a": components.pmi_a,
                    "pmi_c": components.pmi_c,
                    "pmi_component": components.pmi_component,
                    "centrality": components.centrality,
                    "ubiquity": components.ubiquity,
                    "specificity_penalty": components.specificity_penalty,
                    "global_df": global_df.get(entity_id, 0),
                    "background_papers": background_papers,
                    "mention_count_a": mention_count_a.get(entity_id, 0),
                    "mention_count_c": mention_count_c.get(entity_id, 0),
                    "pmids_a": pmids_a,
                    "pmids_c": pmids_c,
                    "scoring_version": SCORING_VERSION,
                }
                records.append(
                    BridgeRecord(
                        entity_id=entity_id,
                        rank=rank,
                        score=components.score,
                        paper_count_a=a_count,
                        paper_count_c=c_count,
                        novelty_flag=novelty_flag,
                        details=details,
                    )
                )

            entity_repo = EntityRepository(session)
            alias_cache: dict[str, list[str]] = {}

            def _resolve_entity_ids(alias: str) -> Sequence[str]:
                key = " ".join(alias.split()).strip().casefold()
                if key not in alias_cache:
                    alias_cache[key] = sorted(
                        match.entity_id for match in entity_repo.resolve_alias(alias)
                    )
                return alias_cache[key]

            universal, source_anchors, target_anchors, graph_truncation = (
                build_stage3_universal_graph(
                    paper_mentions=paper_mentions,
                    pmid_by_paper_id=pmid_by_paper_id,
                    side_by_paper=context.side_by_paper,
                    entity_names=entity_names,
                    entity_types=entity_types,
                    selected_ids=selected_ids,
                    query_entity_ids_a=sorted(context.query_entity_ids_a),
                    query_entity_ids_c=sorted(context.query_entity_ids_c),
                    claims=claims,
                    resolve_entity_ids=_resolve_entity_ids,
                    constraints=path_constraints,
                )
            )
            universal.detect_communities()
            path_result = find_bridge_paths(
                universal,
                source_nodes=source_anchors,
                target_nodes=target_anchors,
                constraints=path_constraints,
            )
            paths = path_result.paths
            graph_summary = universal.summary()
            bridge_paths_manifest: dict[str, Any] = {
                "version": BRIDGE_PATH_VERSION,
                "graph_version": universal.version,
                "constraints": path_constraints.model_dump(mode="json"),
                "graph": graph_summary.model_dump(mode="json"),
                "communities": [
                    community.model_dump(mode="json") for community in path_result.communities
                ],
                "anchors": {
                    "source": source_anchors,
                    "target": target_anchors,
                },
                "counts": {
                    "nodes": graph_summary.node_count,
                    "edges": graph_summary.edge_count,
                    "communities": len(path_result.communities),
                    "candidates_evaluated": path_result.candidates_evaluated,
                    "paths_stored": len(paths),
                },
                "truncated": bool(path_result.truncated or graph_truncation),
                "truncation_reasons": sorted({*path_result.truncation_reasons, *graph_truncation}),
                "paths": [path.model_dump(mode="json") for path in paths],
            }

            constraints_payload = constraints.model_dump(mode="json", exclude_none=True)
            constraints_payload["allowed_entity_types"] = sorted(allowed_concept_types)
            stage_manifest: dict[str, Any] = {
                "stage": "bridge_scoring",
                "status": "completed",
                "generated_at": utcnow().isoformat(),
                "pipeline_version": self._pipeline_version,
                "scoring_version": SCORING_VERSION,
                "concept_schema": {
                    "id": self._domain_profile.concepts.id,
                    "version": self._domain_profile.concepts.version,
                    "allowed_types": sorted(allowed_concept_types),
                },
                "constraints": constraints_payload,
                "corpus": {
                    "scope_key": context.scope_key,
                    "papers_a": total_a,
                    "papers_c": total_c,
                    "papers_total": total_a + total_c,
                    "background_papers": background_papers,
                },
                "counts": {
                    "candidates_total": candidates_total,
                    "candidates_scored": len(selected),
                    "candidates_truncated": candidates_truncated,
                    "bridges_stored": len(records),
                },
                "novelty": context.novelty,
                "query_entity_ids_excluded": sorted(context.excluded_entity_ids),
                "bridge_paths": bridge_paths_manifest,
                "error": None,
            }

            BridgeRepository(session).replace_bridges(run_id, records)
            BridgePathRepository(session).replace_paths(run_id, paths)
            manifest = dict(context.manifest)
            manifest["bridge_scoring"] = stage_manifest
            RunRepository(session).set_manifest(run_id, manifest)

        return BridgeResult(
            run_id=run_id,
            stage_manifest=stage_manifest,
            bridges=records,
            paths=paths,
        )
