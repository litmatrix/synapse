"""Profile-driven ontology catalog persistence and graph/claim mapping service."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import delete, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from synapse.config import Settings, ensure_runtime_dirs, get_settings
from synapse.core.audit import sha256_json
from synapse.core.evidence import normalize_claim_part
from synapse.core.ontology import (
    ONTOLOGY_SCHEMA_VERSION,
    OntologyCatalog,
    OntologyMappingError,
    OntologyResolution,
    build_ontology_catalog,
    normalize_ontology_alias,
    resolve_ontology_surface,
    validate_ontology_spec,
)
from synapse.db.base import utcnow
from synapse.db.engine import create_db_engine, session_scope
from synapse.db.migrations import run_migrations
from synapse.db.models import (
    DocumentClaim,
    DocumentConcept,
    Entity,
    EntityAlias,
    Mention,
    OntologyAlias,
    OntologyMapping,
    OntologyTerm,
)
from synapse.db.repositories import LocalRunRepository, PaperRepository, RunRepository
from synapse.domains.base import DomainProfile, OntologyMappingSpec, OntologyTermSpec
from synapse.domains.registry import resolve_domain_profile

MAPPING_STATUSES = frozenset(
    {
        "mapped_exact",
        "mapped_synonym",
        "mapped_normalized",
        "manual_override",
        "ambiguous",
        "unmapped",
        "deprecated",
        "archived",
        "removed",
        "conflict",
    }
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OntologyAliasView(_StrictModel):
    alias: str
    normalized_alias: str
    source: str
    language: str = "en"
    confidence: float = 0.9
    status: str = "active"


class OntologyTermView(_StrictModel):
    canonical_id: str
    ontology: str
    preferred_label: str
    status: str
    replaced_by_canonical_id: str | None = None
    definition: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    aliases: list[OntologyAliasView] = Field(default_factory=list)


class OntologyMappingView(_StrictModel):
    id: str
    paper_id: int | None = None
    scope_kind: str
    scope_id: str | None = None
    target_kind: str
    target_ref: str
    surface_form: str
    normalized_surface: str
    canonical_id: str | None = None
    ontology: str | None = None
    status: str
    confidence: float = 0.0
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    mapping_profile_hash: str
    inputs_hash: str
    created_at: str


class OntologyValidationResult(_StrictModel):
    valid: bool
    profile_name: str
    profile_version: str
    mapping_profile_hash: str
    term_count: int = 0
    alias_count: int = 0
    override_count: int = 0
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _term_view(term: OntologyTermSpec) -> OntologyTermView:
    return OntologyTermView(
        canonical_id=term.canonical_id,
        ontology=term.ontology,
        preferred_label=term.preferred_label,
        status=term.status,
        replaced_by_canonical_id=term.replaced_by_canonical_id,
        definition=term.definition,
        metadata=dict(term.metadata),
        aliases=[
            OntologyAliasView(
                alias=alias.alias,
                normalized_alias=normalize_ontology_alias(alias.alias),
                source=alias.source,
                language=alias.language,
                confidence=alias.confidence,
                status=alias.status,
            )
            for alias in term.aliases
        ],
    )


def _mapping_view(row: OntologyMapping) -> OntologyMappingView:
    return OntologyMappingView(
        id=row.id,
        paper_id=int(row.paper_id) if row.paper_id is not None else None,
        scope_kind=row.scope_kind,
        scope_id=row.scope_id,
        target_kind=row.target_kind,
        target_ref=row.target_ref,
        surface_form=row.surface_form,
        normalized_surface=row.normalized_surface,
        canonical_id=row.canonical_id,
        ontology=row.ontology,
        status=row.status,
        confidence=float(row.confidence),
        candidates=[dict(item) for item in (row.candidates or [])],
        provenance=dict(row.provenance or {}),
        mapping_profile_hash=row.mapping_profile_hash,
        inputs_hash=row.inputs_hash,
        created_at=_iso(row.created_at) or "",
    )


class OntologyService:
    """Deterministic ontology normalization/resolution with persisted provenance."""

    def __init__(
        self,
        *,
        engine: Engine,
        clock: Any | None = None,
    ) -> None:
        self._engine = engine
        self._clock = clock

    def close(self) -> None:
        self._engine.dispose()

    def _now(self) -> datetime:
        value = self._clock() if self._clock is not None else utcnow()
        if value.tzinfo is None:
            raise ValueError("ontology clock must return timezone-aware datetimes")
        return value.astimezone(UTC)

    @staticmethod
    def _profile(profile_name: str = "biomedical") -> DomainProfile:
        try:
            return resolve_domain_profile(profile_name)
        except LookupError as exc:
            raise OntologyMappingError(str(exc), code="ontology_profile_incompatible") from exc

    def validate_profile(self, profile_name: str = "biomedical") -> OntologyValidationResult:
        profile = self._profile(profile_name)
        catalog = build_ontology_catalog(profile)
        return OntologyValidationResult(
            valid=True,
            profile_name=profile.name,
            profile_version=profile.version,
            mapping_profile_hash=catalog.mapping_profile_hash,
            term_count=len(profile.ontology_mapping.terms),
            alias_count=sum(len(term.aliases) for term in profile.ontology_mapping.terms),
            override_count=len(profile.ontology_mapping.manual_overrides),
            errors=[],
            warnings=[],
        )

    def validate_mapping_file(
        self,
        path: Path | str,
        *,
        profile_name: str = "biomedical",
    ) -> OntologyValidationResult:
        profile = self._profile(profile_name)
        file_path = Path(path)
        if not file_path.is_file():
            raise OntologyMappingError(
                f"ontology mapping file not found: {file_path}",
                code="ontology_mapping_invalid",
            )
        try:
            raw = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise OntologyMappingError(
                f"invalid ontology mapping JSON: {exc}", code="ontology_mapping_invalid"
            ) from exc
        if not isinstance(raw, Mapping):
            raise OntologyMappingError(
                "ontology mapping file must contain a JSON object",
                code="ontology_mapping_invalid",
            )
        payload = raw.get("ontology_mapping") if "ontology_mapping" in raw else raw
        if not isinstance(payload, Mapping):
            raise OntologyMappingError(
                "ontology_mapping payload must be an object",
                code="ontology_mapping_invalid",
            )
        try:
            spec = OntologyMappingSpec.model_validate(payload)
            overridden = profile.model_copy(update={"ontology_mapping": spec})
        except ValidationError as exc:
            raise OntologyMappingError(
                f"invalid ontology mapping specification: {exc}",
                code="ontology_mapping_invalid",
            ) from exc
        errors = validate_ontology_spec(overridden)
        catalog: OntologyCatalog | None = None
        if not errors:
            catalog = build_ontology_catalog(overridden)
        return OntologyValidationResult(
            valid=not errors,
            profile_name=overridden.name,
            profile_version=overridden.version,
            mapping_profile_hash=(
                catalog.mapping_profile_hash
                if catalog is not None
                else sha256_json(
                    {
                        "schema_version": ONTOLOGY_SCHEMA_VERSION,
                        "profile_name": overridden.name,
                        "profile_version": overridden.version,
                        "spec": spec.model_dump(mode="json"),
                    }
                )
            ),
            term_count=len(spec.terms),
            alias_count=sum(len(term.aliases) for term in spec.terms),
            override_count=len(spec.manual_overrides),
            errors=errors,
            warnings=[],
        )

    def list_catalog(
        self,
        *,
        profile_name: str = "biomedical",
        ontology: str | None = None,
        status: str | None = None,
    ) -> list[OntologyTermView]:
        profile = self._profile(profile_name)
        build_ontology_catalog(profile)
        terms = list(profile.ontology_mapping.terms)
        if ontology is not None:
            ontology_norm = ontology.strip().casefold()
            terms = [term for term in terms if term.ontology.casefold() == ontology_norm]
        if status is not None:
            status_norm = status.strip().casefold()
            if status_norm not in {"active", "deprecated", "archived", "removed"}:
                raise OntologyMappingError(
                    f"invalid ontology term status: {status}", code="invalid_argument"
                )
            terms = [term for term in terms if term.status == status_norm]
        terms.sort(key=lambda term: (term.ontology, term.canonical_id))
        return [_term_view(term) for term in terms]

    def sync_profile_terms(
        self,
        profile_name: str = "biomedical",
        *,
        force: bool = False,
    ) -> OntologyValidationResult:
        profile = self._profile(profile_name)
        catalog = build_ontology_catalog(profile)
        validation = self.validate_profile(profile_name)
        if catalog.spec.enabled:
            with session_scope(self._engine) as session:
                existing_terms = list(
                    session.scalars(
                        select(OntologyTerm).where(OntologyTerm.profile_name == profile.name)
                    )
                )
                up_to_date = (
                    bool(existing_terms)
                    and all(
                        term.mapping_profile_hash == catalog.mapping_profile_hash
                        for term in existing_terms
                    )
                    and len(existing_terms) == len(catalog.spec.terms)
                )
                if force or not up_to_date:
                    session.execute(
                        delete(OntologyAlias).where(OntologyAlias.profile_name == profile.name)
                    )
                    session.execute(
                        delete(OntologyTerm).where(OntologyTerm.profile_name == profile.name)
                    )
                    session.flush()
                    now = self._now()
                    for term in sorted(catalog.spec.terms, key=lambda item: item.canonical_id):
                        existing_global = session.get(OntologyTerm, term.canonical_id)
                        if existing_global is not None:
                            session.delete(existing_global)
                            session.flush()
                        session.add(
                            OntologyTerm(
                                canonical_id=term.canonical_id,
                                ontology=term.ontology,
                                preferred_label=term.preferred_label,
                                status=term.status,
                                replaced_by_canonical_id=term.replaced_by_canonical_id,
                                definition=term.definition,
                                term_metadata=dict(term.metadata),
                                source="profile",
                                source_version=profile.version,
                                profile_name=profile.name,
                                profile_version=profile.version,
                                mapping_profile_hash=catalog.mapping_profile_hash,
                                created_at=now,
                                updated_at=now,
                            )
                        )
                    session.flush()
                    for term in catalog.spec.terms:
                        for alias in term.aliases:
                            session.add(
                                OntologyAlias(
                                    id=str(uuid4()),
                                    canonical_id=term.canonical_id,
                                    alias=alias.alias,
                                    normalized_alias=normalize_ontology_alias(alias.alias),
                                    source=alias.source,
                                    language=alias.language,
                                    confidence=alias.confidence,
                                    status=alias.status,
                                    profile_name=profile.name,
                                    mapping_profile_hash=catalog.mapping_profile_hash,
                                    created_at=now,
                                )
                            )
                    session.flush()
        return validation

    def resolve_surface(
        self,
        surface_form: str,
        *,
        profile_name: str = "biomedical",
    ) -> OntologyResolution:
        profile = self._profile(profile_name)
        catalog = build_ontology_catalog(profile)
        return resolve_ontology_surface(surface_form, catalog=catalog)

    def _ensure_mapping(
        self,
        session: Session,
        *,
        catalog: OntologyCatalog,
        paper_id: int | None,
        scope_kind: str,
        scope_id: str | None,
        target_kind: str,
        target_ref: str,
        surface_form: str,
        resolution_cache: dict[str, OntologyResolution] | None = None,
        now: datetime,
    ) -> OntologyMapping:
        cache_key = surface_form
        if resolution_cache is not None and cache_key in resolution_cache:
            resolution = resolution_cache[cache_key]
        else:
            resolution = resolve_ontology_surface(surface_form, catalog=catalog)
            if resolution_cache is not None:
                resolution_cache[cache_key] = resolution
        inputs_hash = resolution.mapping_key
        existing = session.scalar(
            select(OntologyMapping).where(
                OntologyMapping.scope_kind == scope_kind,
                OntologyMapping.scope_id == scope_id,
                OntologyMapping.target_kind == target_kind,
                OntologyMapping.target_ref == target_ref,
                OntologyMapping.normalized_surface == resolution.normalized_surface,
                OntologyMapping.mapping_profile_hash == catalog.mapping_profile_hash,
                OntologyMapping.inputs_hash == inputs_hash,
            )
        )
        if existing is not None:
            return existing
        row = OntologyMapping(
            id=str(uuid4()),
            paper_id=paper_id,
            scope_kind=scope_kind,
            scope_id=scope_id,
            target_kind=target_kind,
            target_ref=target_ref,
            surface_form=surface_form,
            normalized_surface=resolution.normalized_surface,
            canonical_id=resolution.canonical_id,
            ontology=resolution.ontology,
            status=resolution.status,
            confidence=resolution.confidence,
            candidates=[item.model_dump(mode="json") for item in resolution.candidates],
            provenance={
                **resolution.provenance,
                "mapping_key": resolution.mapping_key,
                "preferred_label": resolution.preferred_label,
            },
            mapping_profile_hash=catalog.mapping_profile_hash,
            inputs_hash=inputs_hash,
            created_at=now,
        )
        session.add(row)
        session.flush()
        return row

    def _paper_mapping_targets(
        self,
        session: Session,
        paper_id: int,
    ) -> list[tuple[str, str, str]]:
        targets: list[tuple[str, str, str]] = []
        concepts = list(
            session.scalars(
                select(DocumentConcept)
                .where(DocumentConcept.document_id == paper_id)
                .order_by(DocumentConcept.id)
            )
        )
        for concept in concepts:
            targets.append(
                (
                    "concept",
                    f"concept:{concept.normalized_name}:{concept.concept_type}",
                    concept.name,
                )
            )
        claims = list(
            session.scalars(
                select(DocumentClaim)
                .where(DocumentClaim.document_id == paper_id)
                .order_by(DocumentClaim.id)
            )
        )
        for claim in claims:
            targets.append(("claim_subject", str(claim.id), claim.subject))
            targets.append(("claim_object", str(claim.id), claim.object))
        mentioned_entities = list(
            session.scalars(
                select(Entity)
                .join(Mention, Mention.entity_id == Entity.entity_id)
                .where(Mention.paper_id == paper_id)
                .order_by(Entity.entity_id)
            )
        )
        for entity in mentioned_entities:
            targets.append(("entity", f"entity:{entity.entity_id}", entity.name))
            aliases = list(
                session.scalars(
                    select(EntityAlias)
                    .where(EntityAlias.entity_id == entity.entity_id)
                    .order_by(EntityAlias.id)
                )
            )
            for alias in aliases:
                targets.append(
                    ("entity", f"entity:{entity.entity_id}:alias:{alias.id}", alias.alias)
                )
        paper = PaperRepository(session).get(paper_id)
        if paper is not None and paper.mesh_terms:
            for index, mesh_term in enumerate(paper.mesh_terms):
                if str(mesh_term).strip():
                    targets.append(
                        (
                            "concept",
                            f"mesh:{index}:{normalize_claim_part(str(mesh_term))}",
                            str(mesh_term),
                        )
                    )
        deduped: dict[tuple[str, str], tuple[str, str, str]] = {}
        for target_kind, target_ref, surface in targets:
            deduped.setdefault((target_kind, target_ref), (target_kind, target_ref, surface))
        return sorted(deduped.values(), key=lambda item: (item[0], item[1], item[2]))

    def map_paper(
        self,
        paper_id: int,
        *,
        domain_profile: str | None = None,
    ) -> list[OntologyMappingView]:
        profile = self._profile(domain_profile or "biomedical")
        catalog = build_ontology_catalog(profile)
        now = self._now()
        with session_scope(self._engine) as session:
            paper = PaperRepository(session).get(paper_id)
            if paper is None:
                raise OntologyMappingError(
                    f"paper not found: {paper_id}", code="ontology_mapping_failed"
                )
            targets = self._paper_mapping_targets(session, paper_id)
            resolution_cache: dict[str, OntologyResolution] = {}
            rows = [
                self._ensure_mapping(
                    session,
                    catalog=catalog,
                    paper_id=paper_id,
                    scope_kind="paper",
                    scope_id=str(paper_id),
                    target_kind=target_kind,
                    target_ref=target_ref,
                    surface_form=surface,
                    resolution_cache=resolution_cache,
                    now=now,
                )
                for target_kind, target_ref, surface in targets
            ]
            views = [_mapping_view(row) for row in rows]
            views.sort(
                key=lambda item: (
                    item.target_kind,
                    item.target_ref,
                    item.normalized_surface,
                    item.canonical_id or "",
                )
            )
            return views

    def map_run(
        self,
        run_id: str,
        *,
        local: bool = False,
        domain_profile: str | None = None,
    ) -> list[OntologyMappingView]:
        with session_scope(self._engine) as session:
            if local:
                local_run = LocalRunRepository(session).get(run_id)
                if local_run is None:
                    raise OntologyMappingError(
                        f"local run not found: {run_id}", code="run_not_found"
                    )
                profile = self._profile(domain_profile or local_run.domain_profile)
                scope_kind = "local_run"
                page_targets: list[tuple[str, str, str]] = []
                for document_id in sorted(
                    {int(item) for item in (local_run.document_ids or []) if isinstance(item, int)}
                ):
                    for target_kind, target_ref, surface in self._paper_mapping_targets(
                        session, document_id
                    ):
                        page_targets.append(
                            (f"{document_id}:{target_kind}", f"{document_id}:{target_ref}", surface)
                        )
                report = local_run.report if isinstance(local_run.report, Mapping) else {}
                raw_patterns = report.get("patterns")
                if isinstance(raw_patterns, list):
                    for pattern in raw_patterns:
                        if not isinstance(pattern, Mapping):
                            continue
                        pattern_id = str(pattern.get("pattern_id") or "pattern")
                        for field_name in ("subject", "object"):
                            raw_value = pattern.get(field_name)
                            if isinstance(raw_value, str) and raw_value.strip():
                                page_targets.append(
                                    (
                                        "pattern_concept",
                                        f"{pattern_id}:{field_name}",
                                        raw_value,
                                    )
                                )
            else:
                pipeline_run = RunRepository(session).get(run_id)
                if pipeline_run is None:
                    raise OntologyMappingError(f"run not found: {run_id}", code="run_not_found")
                config_snapshot = (
                    pipeline_run.config_snapshot
                    if isinstance(pipeline_run.config_snapshot, Mapping)
                    else {}
                )
                raw_config = config_snapshot.get("config")
                config = raw_config if isinstance(raw_config, Mapping) else config_snapshot
                configured = config.get("domain_profile") if isinstance(config, Mapping) else None
                profile = self._profile(
                    domain_profile
                    or (configured if isinstance(configured, str) and configured else "biomedical")
                )
                scope_kind = "run"
                paper_ids = sorted(
                    {int(item) for item in (RunRepository(session).get_paper_ids(run_id) or [])}
                )
                page_targets = []
                for paper_id in paper_ids:
                    for target_kind, target_ref, surface in self._paper_mapping_targets(
                        session, paper_id
                    ):
                        page_targets.append(
                            (
                                f"{paper_id}:{target_kind}",
                                f"{paper_id}:{target_ref}",
                                surface,
                            )
                        )
            catalog = build_ontology_catalog(profile)
            now = self._now()
            resolution_cache: dict[str, OntologyResolution] = {}
            rows: list[OntologyMapping] = []
            seen_keys: set[tuple[str, str, str]] = set()
            for raw_kind, raw_ref, surface in sorted(
                page_targets, key=lambda item: (item[0], item[1], item[2])
            ):
                mapping_paper_id: int | None = None
                if ":" in raw_kind and raw_kind.split(":", 1)[0].isdigit():
                    mapping_paper_id = int(raw_kind.split(":", 1)[0])
                    target_kind = raw_kind.split(":", 1)[1]
                else:
                    target_kind = raw_kind
                target_ref = raw_ref
                dedupe_key = (target_kind, target_ref, surface)
                if dedupe_key in seen_keys:
                    continue
                seen_keys.add(dedupe_key)
                rows.append(
                    self._ensure_mapping(
                        session,
                        catalog=catalog,
                        paper_id=mapping_paper_id,
                        scope_kind=scope_kind,
                        scope_id=run_id,
                        target_kind=target_kind,
                        target_ref=target_ref,
                        surface_form=surface,
                        resolution_cache=resolution_cache,
                        now=now,
                    )
                )
            views = [_mapping_view(row) for row in rows]
            views.sort(
                key=lambda item: (
                    item.paper_id if item.paper_id is not None else -1,
                    item.target_kind,
                    item.target_ref,
                    item.normalized_surface,
                    item.canonical_id or "",
                )
            )
            return views

    def list_mappings(
        self,
        *,
        paper_id: int | None = None,
        scope_kind: str | None = None,
        scope_id: str | None = None,
        run_id: str | None = None,
        local: bool = False,
        status: str | None = None,
        ontology: str | None = None,
        profile_name: str | None = None,
        limit: int = 500,
    ) -> list[OntologyMappingView]:
        if status is not None and status not in MAPPING_STATUSES:
            raise OntologyMappingError(
                f"invalid ontology mapping status: {status}", code="invalid_argument"
            )
        with session_scope(self._engine) as session:
            stmt = select(OntologyMapping)
            if paper_id is not None:
                stmt = stmt.where(OntologyMapping.paper_id == paper_id)
            if run_id is not None:
                stmt = stmt.where(
                    OntologyMapping.scope_kind == ("local_run" if local else "run"),
                    OntologyMapping.scope_id == run_id,
                )
            if scope_kind is not None:
                stmt = stmt.where(OntologyMapping.scope_kind == scope_kind)
            if scope_id is not None:
                stmt = stmt.where(OntologyMapping.scope_id == scope_id)
            if status is not None:
                stmt = stmt.where(OntologyMapping.status == status)
            if ontology is not None:
                stmt = stmt.where(OntologyMapping.ontology == ontology.strip().casefold())
            if profile_name is not None:
                profile = self._profile(profile_name)
                catalog = build_ontology_catalog(profile)
                stmt = stmt.where(
                    OntologyMapping.mapping_profile_hash == catalog.mapping_profile_hash
                )
            rows = list(session.scalars(stmt.limit(max(1, min(int(limit), 2000)))))
            views = [_mapping_view(row) for row in rows]
            views.sort(
                key=lambda item: (
                    item.scope_kind,
                    item.scope_id or "",
                    item.target_kind,
                    item.target_ref,
                    item.normalized_surface,
                    item.canonical_id or "",
                    item.inputs_hash,
                )
            )
            return views


def create_ontology_service(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
) -> OntologyService:
    if engine is not None:
        return OntologyService(engine=engine)
    resolved = settings or get_settings()
    ensure_runtime_dirs(resolved)
    run_migrations(resolved.db.url)
    return OntologyService(engine=create_db_engine(resolved.db.url))


__all__ = [
    "OntologyAliasView",
    "OntologyMappingError",
    "OntologyMappingView",
    "OntologyService",
    "OntologyTermView",
    "OntologyValidationResult",
    "create_ontology_service",
]
