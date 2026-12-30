"""RunConfig and canonical config fingerprints for pipeline runs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from synapse import __version__
from synapse.config import LLMSettings
from synapse.core.bridge_paths import BRIDGE_PATH_VERSION, BridgePathConstraints
from synapse.core.bridges import SCORING_VERSION, BridgeConstraints
from synapse.core.claims import (
    BIOMEDICAL_CLAIM_PROMPT_VERSION,
    CLAIM_SCHEMA_VERSION,
    ClaimExtractionConstraints,
)
from synapse.core.corpus_scope import CollectionScopeSnapshot
from synapse.core.dossier import PROTOCOL_PROMPT_VERSION, DossierConstraints
from synapse.core.extraction import ExtractionConstraints
from synapse.core.queries import RetrievalConstraints
from synapse.core.scoring import CONFIDENCE_RUBRIC_VERSION, NOVELTY_RUBRIC_VERSION
from synapse.core.seeds import (
    RetrievalMode,
    SeedExpansionConstraints,
    SeedPaper,
)
from synapse.core.similar_work import SimilarWorkConstraints
from synapse.core.synthesis import (
    CRITIC_PROMPT_VERSION,
    SYNTHESIS_PROMPT_VERSION,
    SynthesisConstraints,
)
from synapse.domains.base import DomainProfile, domain_profile_hash
from synapse.domains.registry import DEFAULT_DOMAIN_PROFILE
from synapse.domains.registry import resolve_domain_profile as load_resolved_domain_profile

PIPELINE_VERSION = __version__


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LLMRunOverrides(_StrictModel):
    model: str | None = None
    critic_model: str | None = None
    max_calls: int | None = Field(default=None, ge=1)
    max_tokens: int | None = Field(default=None, ge=1)
    max_cost_usd: float | None = Field(default=None, ge=0)


def code_versions() -> dict[str, str]:
    """Return prompt, rubric, and scoring versions that affect run outputs."""
    return {
        "scoring": SCORING_VERSION,
        "synthesis_prompt": SYNTHESIS_PROMPT_VERSION,
        "critic_prompt": CRITIC_PROMPT_VERSION,
        "protocol_prompt": PROTOCOL_PROMPT_VERSION,
        "confidence_rubric": CONFIDENCE_RUBRIC_VERSION,
        "novelty_rubric": NOVELTY_RUBRIC_VERSION,
    }


class RunConfig(_StrictModel):
    """Complete scientific and execution configuration for one pipeline run."""

    entity_a_text: str = ""
    entity_c_text: str = ""
    domain_profile: str = DEFAULT_DOMAIN_PROFILE
    domain_profile_file: Path | None = None
    domain_profile_overrides: dict[str, Any] = Field(default_factory=dict)
    a_synonyms: tuple[str, ...] = ()
    c_synonyms: tuple[str, ...] = ()
    retrieval_mode: RetrievalMode = RetrievalMode.ENTITY_PAIR
    seed_papers_a: tuple[SeedPaper, ...] = ()
    seed_papers_c: tuple[SeedPaper, ...] = ()
    seed_expansion: SeedExpansionConstraints = Field(default_factory=SeedExpansionConstraints)
    similar_work: SimilarWorkConstraints = Field(default_factory=SimilarWorkConstraints)
    retrieval: RetrievalConstraints = Field(default_factory=RetrievalConstraints)
    extraction: ExtractionConstraints = Field(default_factory=ExtractionConstraints)
    claims: ClaimExtractionConstraints = Field(default_factory=ClaimExtractionConstraints)
    bridges: BridgeConstraints = Field(default_factory=BridgeConstraints)
    bridge_paths: BridgePathConstraints = Field(default_factory=BridgePathConstraints)
    synthesis: SynthesisConstraints = Field(default_factory=SynthesisConstraints)
    dossier: DossierConstraints = Field(default_factory=DossierConstraints)
    llm: LLMRunOverrides = Field(default_factory=LLMRunOverrides)
    collection_scope: CollectionScopeSnapshot | None = None
    pipeline_version: str = PIPELINE_VERSION
    output_dir: Path | None = None

    @field_validator("entity_a_text", "entity_c_text")
    @classmethod
    def _strip_entity(cls, value: str) -> str:
        return value.strip()

    @field_validator("a_synonyms", "c_synonyms", mode="before")
    @classmethod
    def _normalize_synonyms(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            items: list[Any] = [value]
        else:
            items = list(value)
        cleaned = {str(item).strip().casefold() for item in items if str(item).strip()}
        return tuple(sorted(cleaned))

    @field_validator("seed_papers_a", "seed_papers_c", mode="before")
    @classmethod
    def _normalize_seed_papers(cls, value: Any) -> tuple[SeedPaper, ...]:
        if value is None:
            return ()
        if isinstance(value, (str, Mapping, SeedPaper)):
            items: list[Any] = [value]
        else:
            items = list(value)
        parsed: list[SeedPaper] = []
        for item in items:
            if isinstance(item, SeedPaper):
                parsed.append(item)
            elif isinstance(item, Mapping):
                parsed.append(SeedPaper.model_validate(item))
            else:
                parsed.append(SeedPaper.from_text(str(item)))
        unique = {seed.canonical: seed for seed in parsed}
        return tuple(sorted(unique.values(), key=lambda seed: seed.canonical))

    @model_validator(mode="after")
    def _validate_retrieval_mode(self) -> RunConfig:
        mode = self.retrieval_mode
        if mode is RetrievalMode.ENTITY_PAIR:
            if not self.entity_a_text or not self.entity_c_text:
                raise ValueError("entity_a_text and entity_c_text must not be empty")
            if self.seed_papers_a or self.seed_papers_c:
                raise ValueError("seed papers require seed_papers or hybrid retrieval mode")
        elif mode is RetrievalMode.SEED_PAPERS:
            if not self.seed_papers_a or not self.seed_papers_c:
                raise ValueError("seed_papers mode requires seed papers on both sides")
            if not self.entity_a_text:
                self.entity_a_text = "Seed literature A"
            if not self.entity_c_text:
                self.entity_c_text = "Seed literature C"
        else:
            if not self.entity_a_text or not self.entity_c_text:
                raise ValueError("hybrid retrieval mode requires entity labels for A and C")
            if not self.seed_papers_a and not self.seed_papers_c:
                raise ValueError("hybrid retrieval mode requires at least one seed paper")

        max_seeds = self.seed_expansion.max_seeds_per_side
        if len(self.seed_papers_a) > max_seeds:
            raise ValueError(f"side A has more than {max_seeds} seed papers")
        if len(self.seed_papers_c) > max_seeds:
            raise ValueError(f"side C has more than {max_seeds} seed papers")
        overlap = {seed.canonical for seed in self.seed_papers_a} & {
            seed.canonical for seed in self.seed_papers_c
        }
        if overlap:
            first = sorted(overlap)[0]
            raise ValueError(f"seed paper cannot appear on both sides: {first}")
        return self

    def resolve_domain_profile(self) -> DomainProfile:
        """Resolve the configured profile, file, and overrides."""
        return load_resolved_domain_profile(
            self.domain_profile,
            path=self.domain_profile_file,
            overrides=self.domain_profile_overrides,
        )

    @model_validator(mode="after")
    def _validate_domain_profile(self) -> RunConfig:
        try:
            self.resolve_domain_profile()
        except (LookupError, ValueError, OSError) as exc:
            raise ValueError(str(exc)) from exc
        return self

    def _fingerprint_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "entity_a_text": self.entity_a_text,
            "entity_c_text": self.entity_c_text,
            "a_synonyms": list(self.a_synonyms),
            "c_synonyms": list(self.c_synonyms),
            "retrieval": _canonicalize(self.retrieval.model_dump()),
            "extraction": _canonicalize(self.extraction.model_dump(exclude_none=True)),
            "bridges": _canonicalize(self.bridges.model_dump(exclude_none=True)),
            "synthesis": _canonicalize(self.synthesis.model_dump()),
            "dossier": _canonicalize(self.dossier.model_dump()),
            "llm": {
                "model": self.llm.model,
                "critic_model": self.llm.critic_model,
            },
            "pipeline_version": self.pipeline_version,
            "code_versions": code_versions(),
        }
        similar_entity_opt_in = (
            self.retrieval_mode is RetrievalMode.ENTITY_PAIR and self.similar_work.enabled is True
        )
        if (
            self.retrieval_mode is not RetrievalMode.ENTITY_PAIR
            or self.seed_expansion.chase_entity_roots
            or similar_entity_opt_in
        ):
            if self.retrieval_mode is not RetrievalMode.ENTITY_PAIR:
                extension_version = "seed-hybrid-v3"
            else:
                version_parts: list[str] = []
                if self.seed_expansion.chase_entity_roots:
                    version_parts.append("entity-citation-chase-v1")
                if similar_entity_opt_in:
                    version_parts.append("entity-similar-work-v1")
                extension_version = "+".join(version_parts) or "entity-retrieval-v1"
            payload.update(
                {
                    "retrieval_mode": self.retrieval_mode.value,
                    "seed_papers_a": [seed.canonical for seed in self.seed_papers_a],
                    "seed_papers_c": [seed.canonical for seed in self.seed_papers_c],
                    "seed_expansion": _canonicalize(self.seed_expansion.model_dump()),
                    "similar_work": _canonicalize(self.similar_work.model_dump()),
                    "retrieval_extension_version": extension_version,
                }
            )
        profile_overridden = bool(
            self.domain_profile_file is not None or self.domain_profile_overrides
        )
        if self.domain_profile != DEFAULT_DOMAIN_PROFILE or profile_overridden:
            profile = self.resolve_domain_profile()
            profile_payload: dict[str, Any] = {
                "name": profile.name,
                "version": profile.version,
            }
            if profile_overridden:
                profile_payload["overrides"] = _canonicalize(self.domain_profile_overrides)
                profile_payload["profile_hash"] = domain_profile_hash(profile)
            payload["domain_profile"] = profile_payload
        if self.claims != ClaimExtractionConstraints():
            payload["claims"] = {
                "constraints": _canonicalize(self.claims.model_dump(mode="json")),
                "prompt_template_version": BIOMEDICAL_CLAIM_PROMPT_VERSION,
                "schema_version": CLAIM_SCHEMA_VERSION,
            }
        if self.bridge_paths != BridgePathConstraints():
            payload["bridge_paths"] = {
                "constraints": _canonicalize(self.bridge_paths.model_dump(mode="json")),
                "version": BRIDGE_PATH_VERSION,
            }
        if self.collection_scope is not None:
            payload["collection_scope"] = {
                **self.collection_scope.fingerprint_payload(),
                "scope_extension_version": "collection-scope-v1",
            }
        return payload

    def fingerprint(self) -> str:
        """Hash scientific inputs, models, and code versions; ignore budgets and output path."""
        payload = self._fingerprint_payload()
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_snapshot(self) -> dict[str, Any]:
        return {
            "config_hash": self.fingerprint(),
            "config": self.model_dump(mode="json"),
        }

    def effective_llm_settings(self, base: LLMSettings) -> LLMSettings:
        updates: dict[str, Any] = {}
        if self.llm.model is not None:
            updates["model"] = self.llm.model
        if self.llm.critic_model is not None:
            updates["critic_model"] = self.llm.critic_model
        if self.llm.max_calls is not None:
            updates["max_calls"] = self.llm.max_calls
        if self.llm.max_tokens is not None:
            updates["max_tokens"] = self.llm.max_tokens
        if self.llm.max_cost_usd is not None:
            updates["max_cost_usd"] = self.llm.max_cost_usd
        if not updates:
            return base
        return base.model_copy(update=updates)


def _canonicalize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _canonicalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canonicalize(item) for item in value), key=str)
    return value
