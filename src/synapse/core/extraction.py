"""Stage 2: import PubTator3 entity mentions, aliases, and co-occurrence."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.engine import Engine

from synapse.cancellation import CancellationToken, PipelineCancelledError
from synapse.clients.models import EntityMention
from synapse.clients.pubtator3 import PubTator3Client
from synapse.db.base import EntityType, MentionSource, PaperSource, RunPaperSide, utcnow
from synapse.db.engine import session_scope
from synapse.db.repositories import (
    CooccurrenceRepository,
    EntityRepository,
    MentionRepository,
    PaperRepository,
    RunRepository,
)
from synapse.db.repositories.entities import normalize_alias
from synapse.domains.base import DomainProfile, resolve_concept_names

DEFAULT_ALLOWED_ENTITY_TYPES = frozenset(
    {
        EntityType.GENE,
        EntityType.CHEMICAL,
        EntityType.DISEASE,
        EntityType.PATHWAY,
    }
)
_CURIE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*:\S+$")


def is_valid_curie(entity_id: str) -> bool:
    """Return whether an entity identifier looks like a non-empty CURIE."""
    return bool(_CURIE_RE.match(entity_id.strip()))


class ExtractionConstraints(BaseModel):
    """Concept types accepted by Stage 2."""

    allowed_entity_types: frozenset[EntityType] = Field(
        default_factory=lambda: DEFAULT_ALLOWED_ENTITY_TYPES
    )
    allowed_concept_types: frozenset[str] | None = None


@dataclass(frozen=True)
class ExtractionResult:
    run_id: str
    stage_manifest: dict[str, Any]
    mention_count: int
    cooccurrence_pair_count: int


@dataclass(frozen=True)
class _RunExtractionContext:
    manifest: dict[str, Any]
    scope_key: str
    included_paper_ids: list[int]
    paper_id_by_pmid: dict[str, int]
    requested_pmids: list[str]
    skipped_non_pubmed_paper_ids: list[int]


class EntityExtractionStage:
    """Annotate a run's included papers and populate mentions, aliases, co-occurrence."""

    def __init__(
        self,
        *,
        engine: Engine,
        pubtator: PubTator3Client,
        pipeline_version: str = "0.1.0",
        cancel_token: CancellationToken | None = None,
        domain_profile: DomainProfile | None = None,
    ) -> None:
        self._engine = engine
        self._pubtator = pubtator
        self._pipeline_version = pipeline_version
        self._cancel_token = cancel_token
        if domain_profile is None:
            from synapse.domains.biomedical import BIOMEDICAL_PROFILE

            domain_profile = BIOMEDICAL_PROFILE
        self._domain_profile = domain_profile

    def _check_cancelled(self) -> None:
        if self._cancel_token is not None:
            self._cancel_token.raise_if_cancelled(stage="entity_extraction")

    def _load_context(self, run_id: str) -> _RunExtractionContext:
        with session_scope(self._engine) as session:
            run_repo = RunRepository(session)
            run = run_repo.get(run_id)
            if run is None:
                raise LookupError(f"run not found: {run_id}")
            manifest = dict(run.manifest or {})
            corpus = manifest.get("corpus")
            if not isinstance(corpus, dict) or not corpus.get("scope_key"):
                raise ValueError(f"run {run_id} has no Stage 1 corpus scope_key in manifest")
            scope_key = str(corpus["scope_key"])

            paper_ids = sorted(
                set(run_repo.get_paper_ids(run_id, RunPaperSide.A))
                | set(run_repo.get_paper_ids(run_id, RunPaperSide.C))
            )
            papers = PaperRepository(session).get_many(paper_ids)
            paper_id_by_pmid: dict[str, int] = {}
            skipped_non_pubmed: list[int] = []
            for paper in papers:
                if paper.source is not PaperSource.PUBMED:
                    skipped_non_pubmed.append(paper.id)
                    continue
                pmid = (paper.pmid or paper.source_id).strip()
                if pmid:
                    paper_id_by_pmid.setdefault(pmid, paper.id)

        requested_pmids = sorted(paper_id_by_pmid)
        return _RunExtractionContext(
            manifest=manifest,
            scope_key=scope_key,
            included_paper_ids=paper_ids,
            paper_id_by_pmid=paper_id_by_pmid,
            requested_pmids=requested_pmids,
            skipped_non_pubmed_paper_ids=skipped_non_pubmed,
        )

    def _record_failure(self, run_id: str, error: str) -> None:
        with session_scope(self._engine) as session:
            repo = RunRepository(session)
            run = repo.get(run_id)
            if run is None:
                return
            manifest = dict(run.manifest or {})
            manifest["entity_extraction"] = {
                "stage": "entity_extraction",
                "source": "pubtator3",
                "status": "failed",
                "generated_at": utcnow().isoformat(),
                "pipeline_version": self._pipeline_version,
                "error": error,
            }
            repo.set_manifest(run_id, manifest)

    def run(
        self,
        run_id: str,
        *,
        constraints: ExtractionConstraints | None = None,
    ) -> ExtractionResult:
        resolved = constraints or ExtractionConstraints()
        context = self._load_context(run_id)
        try:
            self._check_cancelled()
            annotations = (
                self._pubtator.fetch_annotations(context.requested_pmids)
                if context.requested_pmids
                else {}
            )
            self._check_cancelled()
            return self._persist(run_id, context, annotations, resolved)
        except PipelineCancelledError:
            raise
        except Exception as exc:
            self._record_failure(run_id, str(exc))
            raise

    def _persist(
        self,
        run_id: str,
        context: _RunExtractionContext,
        annotations: dict[str, list[EntityMention]],
        constraints: ExtractionConstraints,
    ) -> ExtractionResult:
        self._check_cancelled()
        allowed_concept_types = resolve_concept_names(
            explicit=constraints.allowed_concept_types,
            legacy_types=constraints.allowed_entity_types,
            legacy_default=frozenset(
                entity_type.value for entity_type in DEFAULT_ALLOWED_ENTITY_TYPES
            ),
            profile=self._domain_profile,
        )
        raw_mentions = 0
        kept: list[tuple[int, EntityMention]] = []
        skipped_by_type: Counter[str] = Counter()
        skipped_invalid_identifiers = 0

        for pmid in context.requested_pmids:
            paper_id = context.paper_id_by_pmid[pmid]
            mentions = annotations.get(pmid, [])
            raw_mentions += len(mentions)
            for mention in mentions:
                if mention.entity_type.value not in allowed_concept_types:
                    skipped_by_type[mention.entity_type.value] += 1
                    continue
                entity_id = mention.entity_id.strip()
                if not is_valid_curie(entity_id):
                    skipped_invalid_identifiers += 1
                    continue
                kept.append((paper_id, mention.model_copy(update={"entity_id": entity_id})))

        annotated_pmids = sorted(pmid for pmid in context.requested_pmids if annotations.get(pmid))
        without_annotations = sorted(
            pmid for pmid in context.requested_pmids if not annotations.get(pmid)
        )
        stage_manifest: dict[str, Any] = {
            "stage": "entity_extraction",
            "source": "pubtator3",
            "status": "completed",
            "generated_at": utcnow().isoformat(),
            "pipeline_version": self._pipeline_version,
            "requested_pmids": context.requested_pmids,
            "annotated_pmids": annotated_pmids,
            "papers_without_annotations": without_annotations,
            "skipped_non_pubmed_paper_ids": context.skipped_non_pubmed_paper_ids,
            "allowed_entity_types": sorted(allowed_concept_types),
            "concept_schema": {
                "id": self._domain_profile.concepts.id,
                "version": self._domain_profile.concepts.version,
                "allowed_types": sorted(allowed_concept_types),
            },
            "counts": {},
            "cooccurrence": {},
            "error": None,
        }

        with session_scope(self._engine) as session:
            entity_repo = EntityRepository(session)
            mention_repo = MentionRepository(session)
            entity_ids: set[str] = set()
            alias_keys: set[tuple[str, str]] = set()
            mention_count = 0

            for paper_id, mention in kept:
                entity_repo.upsert(
                    entity_id=mention.entity_id,
                    name=mention.name or mention.entity_id,
                    entity_type=mention.entity_type,
                    source_db="pubtator3",
                )
                entity_ids.add(mention.entity_id)
                alias_values = [mention.name, *mention.surface_forms]
                for alias in alias_values:
                    if not alias or not alias.strip():
                        continue
                    normalized = normalize_alias(alias)
                    if not normalized:
                        continue
                    entity_repo.add_alias(mention.entity_id, alias, "pubtator3")
                    alias_keys.add((mention.entity_id, normalized))
                mention_repo.upsert_mention(
                    paper_id=paper_id,
                    entity_id=mention.entity_id,
                    source=MentionSource.PUBTATOR3,
                    mention_count=mention.mention_count,
                    sample_text=mention.sample_text,
                    confidence=1.0,
                )
                mention_count += 1

            pair_count = CooccurrenceRepository(session).rebuild(
                context.scope_key, context.included_paper_ids
            )
            stage_manifest["counts"] = {
                "raw_mentions": raw_mentions,
                "filtered_mentions": len(kept),
                "skipped_by_type": dict(sorted(skipped_by_type.items())),
                "skipped_invalid_identifiers": skipped_invalid_identifiers,
                "entities_upserted": len(entity_ids),
                "aliases_added": len(alias_keys),
                "mentions_upserted": mention_count,
                "cooccurrence_pairs": pair_count,
            }
            stage_manifest["cooccurrence"] = {
                "scope_key": context.scope_key,
                "paper_count": len(context.included_paper_ids),
                "pair_count": pair_count,
            }
            manifest = dict(context.manifest)
            manifest["entity_extraction"] = stage_manifest
            RunRepository(session).set_manifest(run_id, manifest)

        return ExtractionResult(
            run_id=run_id,
            stage_manifest=stage_manifest,
            mention_count=mention_count,
            cooccurrence_pair_count=pair_count,
        )
