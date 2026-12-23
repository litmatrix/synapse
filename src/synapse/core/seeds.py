"""Seed-paper identifiers and expansion settings for Stage 1 retrieval."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_DOI_PREFIXES = (
    "https://doi.org/",
    "http://doi.org/",
    "https://dx.doi.org/",
    "http://dx.doi.org/",
    "doi:",
)
_SEED_LINE_SPLIT_RE = re.compile(r"[\n\r]+")


class RetrievalMode(StrEnum):
    """How Stage 1 builds the A and C corpora."""

    ENTITY_PAIR = "entity_pair"
    SEED_PAPERS = "seed_papers"
    HYBRID = "hybrid"


def _default_expansion_directions() -> frozenset[Literal["references", "citations"]]:
    return frozenset({"references", "citations"})


class SeedExpansionConstraints(BaseModel):
    """Bounded citation expansion settings for explicit seed papers."""

    directions: frozenset[Literal["references", "citations"]] = Field(
        default_factory=_default_expansion_directions
    )
    max_hops: int = Field(default=1, ge=1, le=3)
    max_results_per_seed: int = Field(default=25, ge=1, le=500)
    max_seeds_per_side: int = Field(default=50, ge=1, le=500)


def normalize_pmid(value: str) -> str:
    """Normalize a PubMed identifier to its canonical digit string."""
    text = str(value).strip()
    if text.casefold().startswith("pmid:"):
        text = text[5:].strip()
    if not text or not text.isdigit():
        raise ValueError("PMID must contain digits only")
    number = int(text)
    if number <= 0:
        raise ValueError("PMID must be positive")
    return str(number)


def normalize_doi(value: str) -> str:
    """Normalize a DOI to a lowercase, prefix-free canonical string."""
    text = str(value).strip()
    stripped = True
    while stripped:
        stripped = False
        lowered = text.casefold()
        for prefix in _DOI_PREFIXES:
            if lowered.startswith(prefix):
                text = text[len(prefix) :].strip()
                stripped = True
                break
    if not text or any(char.isspace() for char in text):
        raise ValueError("DOI must not be empty or contain whitespace")
    lowered = text.casefold()
    if not lowered.startswith("10.") or "/" not in lowered:
        raise ValueError("DOI must look like 10.<registrant>/<suffix>")
    if lowered.startswith("10./") or lowered.endswith("/"):
        raise ValueError("DOI must include registrant and suffix")
    return lowered


class SeedPaper(BaseModel):
    """A normalized PMID or DOI seed paper identifier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["pmid", "doi"]
    value: str

    @field_validator("value", mode="before")
    @classmethod
    def _normalize_value(cls, value: Any, info: Any) -> str:
        kind = info.data.get("kind")
        text = str(value)
        if kind == "pmid":
            return normalize_pmid(text)
        if kind == "doi":
            return normalize_doi(text)
        return text.strip()

    @classmethod
    def from_text(cls, text: str) -> SeedPaper:
        """Parse a PMID/DOI identifier with optional prefix or DOI URL."""
        raw = text.strip()
        if not raw:
            raise ValueError("seed paper identifier must not be empty")
        lowered = raw.casefold()
        if lowered.startswith("pmid:"):
            return cls(kind="pmid", value=raw[5:])
        if lowered.startswith("doi:") or lowered.startswith(_DOI_PREFIXES[:4]):
            return cls(kind="doi", value=raw)
        if raw.isdigit():
            return cls(kind="pmid", value=raw)
        if lowered.startswith("10."):
            return cls(kind="doi", value=raw)
        raise ValueError(f"seed paper must be a PMID or DOI: {text!r}")

    @property
    def canonical(self) -> str:
        return f"{self.kind}:{self.value}"

    def __str__(self) -> str:
        return self.canonical


def parse_seed_expansion_directions(
    text: str,
) -> frozenset[Literal["references", "citations"]]:
    """Parse ``both``, ``none``, ``references``, or ``citations`` expansion modes."""
    normalized = text.strip().casefold()
    if normalized == "both":
        return frozenset({"references", "citations"})
    if normalized in {"none", ""}:
        return frozenset()
    parts = {part.strip() for part in normalized.split(",") if part.strip()}
    if parts <= {"references", "citations"}:
        parsed: set[Literal["references", "citations"]] = set()
        if "references" in parts:
            parsed.add("references")
        if "citations" in parts:
            parsed.add("citations")
        return frozenset(parsed)
    raise ValueError("seed expansion must be both, references, citations, or none")


def parse_seed_lines(text: str) -> tuple[SeedPaper, ...]:
    """Parse one PMID/DOI per non-empty line, ignoring ``#`` comments."""
    seeds: list[SeedPaper] = []
    seen: set[str] = set()
    for line in _SEED_LINE_SPLIT_RE.split(text):
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        seed = SeedPaper.from_text(cleaned)
        if seed.canonical in seen:
            continue
        seen.add(seed.canonical)
        seeds.append(seed)
    return tuple(sorted(seeds, key=lambda seed: seed.canonical))
