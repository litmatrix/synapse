"""PubTator3 BioC JSON entity annotation client."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from synapse.clients.base import (
    CachedHttpClient,
    RateLimiter,
    SourceError,
    SourceRequestError,
)
from synapse.clients.models import EntityMention
from synapse.config import PubTatorSettings, Settings
from synapse.db.base import EntityType
from synapse.db.repositories.cache import HttpCacheRepository

DEFAULT_CHUNK_SIZE = 100
_TYPE_MAP: dict[str, EntityType] = {
    "Chemical": EntityType.CHEMICAL,
    "Disease": EntityType.DISEASE,
    "Gene": EntityType.GENE,
    "Protein": EntityType.PROTEIN,
}


@dataclass
class _MentionAccumulator:
    name: str
    entity_type: EntityType
    count: int
    sample_text: str | None
    surface_forms: list[str]


def normalize_identifier(raw_type: str, identifier: str) -> str | None:
    """Convert a PubTator3 identifier into a canonical CURIE when possible."""
    cleaned = identifier.strip()
    if not cleaned:
        return None
    if ":" in cleaned:
        return cleaned
    if raw_type == "Gene" and cleaned.isdigit():
        return f"NCBIGene:{cleaned}"
    return None


def _document_pmid(document: dict[str, Any]) -> str | None:
    raw_id = document.get("id")
    if raw_id is None:
        raw_legacy_id = document.get("_id")
        if isinstance(raw_legacy_id, str):
            raw_id = raw_legacy_id.split("|", 1)[0]
    if raw_id is None:
        return None
    pmid = str(raw_id).strip()
    return pmid or None


def parse_biocjson(payload: Any) -> dict[str, list[EntityMention]]:
    """Parse a PubTator3 BioC JSON export into normalized per-paper mentions."""
    if not isinstance(payload, dict):
        raise SourceError("PubTator3 returned an unexpected payload")
    documents = payload.get("PubTator3")
    if documents is None:
        return {}
    if not isinstance(documents, list):
        raise SourceError("PubTator3 response has an invalid PubTator3 field")

    results: dict[str, list[EntityMention]] = {}
    for document in documents:
        if not isinstance(document, dict):
            continue
        pmid = _document_pmid(document)
        if pmid is None:
            continue
        aggregated: dict[str, _MentionAccumulator] = {}
        passages = document.get("passages") or []
        if not isinstance(passages, list):
            continue
        for passage in passages:
            if not isinstance(passage, dict):
                continue
            annotations = passage.get("annotations") or []
            if not isinstance(annotations, list):
                continue
            for annotation in annotations:
                if not isinstance(annotation, dict):
                    continue
                infons = annotation.get("infons") or {}
                if not isinstance(infons, dict):
                    continue
                raw_type = infons.get("type")
                raw_identifier = infons.get("identifier")
                if not isinstance(raw_type, str):
                    continue
                if not isinstance(raw_identifier, (str, int)):
                    continue
                entity_type = _TYPE_MAP.get(raw_type)
                if entity_type is None:
                    continue
                entity_id = normalize_identifier(raw_type, str(raw_identifier))
                if entity_id is None:
                    continue
                raw_name = infons.get("name")
                raw_text = annotation.get("text")
                sample_text = str(raw_text) if raw_text else None
                name = str(raw_name) if raw_name else (sample_text or entity_id)
                existing = aggregated.get(entity_id)
                if existing is None:
                    aggregated[entity_id] = _MentionAccumulator(
                        name=name,
                        entity_type=entity_type,
                        count=1,
                        sample_text=sample_text,
                        surface_forms=[sample_text] if sample_text is not None else [],
                    )
                else:
                    existing.count += 1
                    if existing.sample_text is None and sample_text is not None:
                        existing.sample_text = sample_text
                    if sample_text is not None and sample_text not in existing.surface_forms:
                        existing.surface_forms.append(sample_text)
        results[pmid] = [
            EntityMention(
                entity_id=entity_id,
                name=accumulator.name,
                entity_type=accumulator.entity_type,
                mention_count=accumulator.count,
                sample_text=accumulator.sample_text,
                surface_forms=list(accumulator.surface_forms),
            )
            for entity_id, accumulator in sorted(aggregated.items())
        ]
    return results


class PubTator3Client:
    def __init__(self, settings: PubTatorSettings, *, http: CachedHttpClient) -> None:
        self._settings = settings
        self._http = http

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        cache: HttpCacheRepository | None = None,
    ) -> PubTator3Client:
        http = CachedHttpClient(
            source="pubtator3",
            base_url=settings.pubtator.base_url,
            cache=cache,
            rate_limiter=RateLimiter(settings.pubtator.requests_per_second),
            timeout=settings.http.timeout_seconds,
            max_retries=settings.http.max_retries,
            backoff_base=settings.http.backoff_base_seconds,
        )
        return cls(settings.pubtator, http=http)

    def close(self) -> None:
        self._http.close()

    def fetch_annotations(
        self,
        pmids: Sequence[str],
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> dict[str, list[EntityMention]]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        unique_pmids = [pmid for pmid in dict.fromkeys(str(p) for p in pmids) if pmid]
        results: dict[str, list[EntityMention]] = {}
        for start in range(0, len(unique_pmids), chunk_size):
            chunk = unique_pmids[start : start + chunk_size]
            results.update(self._fetch_chunk(chunk))
        return results

    def _fetch_chunk(self, chunk: list[str]) -> dict[str, list[EntityMention]]:
        try:
            response = self._http.get(
                "publications/export/biocjson",
                params={"pmids": ",".join(chunk)},
            )
        except SourceRequestError as exc:
            if exc.status_code == 400:
                if len(chunk) <= 1:
                    return {}
                midpoint = len(chunk) // 2
                merged = self._fetch_chunk(chunk[:midpoint])
                merged.update(self._fetch_chunk(chunk[midpoint:]))
                return merged
            raise
        try:
            payload = response.json()
        except ValueError as exc:
            raise SourceError("PubTator3 returned invalid JSON") from exc
        return parse_biocjson(payload)
