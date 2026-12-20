"""RunConfig and canonical config fingerprints for pipeline runs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from synapse import __version__
from synapse.config import LLMSettings
from synapse.core.bridges import SCORING_VERSION, BridgeConstraints
from synapse.core.dossier import PROTOCOL_PROMPT_VERSION, DossierConstraints
from synapse.core.extraction import ExtractionConstraints
from synapse.core.queries import RetrievalConstraints
from synapse.core.scoring import CONFIDENCE_RUBRIC_VERSION, NOVELTY_RUBRIC_VERSION
from synapse.core.synthesis import (
    CRITIC_PROMPT_VERSION,
    SYNTHESIS_PROMPT_VERSION,
    SynthesisConstraints,
)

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

    entity_a_text: str
    entity_c_text: str
    a_synonyms: tuple[str, ...] = ()
    c_synonyms: tuple[str, ...] = ()
    retrieval: RetrievalConstraints = Field(default_factory=RetrievalConstraints)
    extraction: ExtractionConstraints = Field(default_factory=ExtractionConstraints)
    bridges: BridgeConstraints = Field(default_factory=BridgeConstraints)
    synthesis: SynthesisConstraints = Field(default_factory=SynthesisConstraints)
    dossier: DossierConstraints = Field(default_factory=DossierConstraints)
    llm: LLMRunOverrides = Field(default_factory=LLMRunOverrides)
    pipeline_version: str = PIPELINE_VERSION
    output_dir: Path | None = None

    @field_validator("entity_a_text", "entity_c_text")
    @classmethod
    def _strip_entity(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("entity text must not be empty")
        return stripped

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

    def _fingerprint_payload(self) -> dict[str, Any]:
        return {
            "entity_a_text": self.entity_a_text,
            "entity_c_text": self.entity_c_text,
            "a_synonyms": list(self.a_synonyms),
            "c_synonyms": list(self.c_synonyms),
            "retrieval": _canonicalize(self.retrieval.model_dump(mode="json")),
            "extraction": _canonicalize(self.extraction.model_dump(mode="json")),
            "bridges": _canonicalize(self.bridges.model_dump(mode="json")),
            "synthesis": _canonicalize(self.synthesis.model_dump(mode="json")),
            "dossier": _canonicalize(self.dossier.model_dump(mode="json")),
            "llm": {
                "model": self.llm.model,
                "critic_model": self.llm.critic_model,
            },
            "pipeline_version": self.pipeline_version,
            "code_versions": code_versions(),
        }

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
