"""Europe PMC REST client for citation and reference links."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from synapse.clients.base import CachedHttpClient, RateLimiter, SourceError
from synapse.clients.models import CitationRecord
from synapse.config import EuropePMCSettings, Settings
from synapse.db.repositories.cache import HttpCacheRepository

DEFAULT_PAGE_SIZE = 100
DEFAULT_MAX_PAGES = 10
_LIST_KEYS: dict[str, tuple[str, str]] = {
    "citations": ("citationList", "citation"),
    "references": ("referenceList", "reference"),
}


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text or None


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_record(item: dict[str, Any]) -> CitationRecord | None:
    source = _optional_str(item.get("source"))
    record_id = _optional_str(item.get("id"))
    if source is None or record_id is None:
        return None
    raw_pmid = item.get("pmid")
    if source == "MED" and record_id.isdigit():
        pmid: str | None = record_id
    else:
        pmid = _optional_str(raw_pmid)
    journal = _optional_str(item.get("journalAbbreviation")) or _optional_str(
        item.get("journalTitle")
    )
    return CitationRecord(
        source=source,
        id=record_id,
        pmid=pmid,
        title=_optional_str(item.get("title")),
        author_string=_optional_str(item.get("authorString")),
        journal=journal,
        pub_year=_optional_int(item.get("pubYear")),
        doi=_optional_str(item.get("doi")),
    )


class EuropePMCClient:
    def __init__(self, settings: EuropePMCSettings, *, http: CachedHttpClient) -> None:
        self._settings = settings
        self._http = http

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        cache: HttpCacheRepository | None = None,
    ) -> EuropePMCClient:
        http = CachedHttpClient(
            source="europepmc",
            base_url=settings.europepmc.base_url,
            cache=cache,
            rate_limiter=RateLimiter(settings.europepmc.requests_per_second),
            timeout=settings.http.timeout_seconds,
            max_retries=settings.http.max_retries,
            backoff_base=settings.http.backoff_base_seconds,
        )
        return cls(settings.europepmc, http=http)

    def close(self) -> None:
        self._http.close()

    def citations(
        self,
        pmid: str,
        *,
        page_size: int = DEFAULT_PAGE_SIZE,
        max_pages: int = DEFAULT_MAX_PAGES,
    ) -> list[CitationRecord]:
        """Return papers citing ``pmid`` according to Europe PMC."""
        return self._fetch_links("citations", pmid, page_size=page_size, max_pages=max_pages)

    def references(
        self,
        pmid: str,
        *,
        page_size: int = DEFAULT_PAGE_SIZE,
        max_pages: int = DEFAULT_MAX_PAGES,
    ) -> list[CitationRecord]:
        """Return papers referenced by ``pmid`` according to Europe PMC."""
        return self._fetch_links("references", pmid, page_size=page_size, max_pages=max_pages)

    def _fetch_links(
        self,
        kind: str,
        pmid: str,
        *,
        page_size: int,
        max_pages: int,
    ) -> list[CitationRecord]:
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        if max_pages <= 0:
            raise ValueError("max_pages must be positive")
        cleaned_pmid = pmid.strip()
        if not cleaned_pmid:
            return []

        list_key, item_key = _LIST_KEYS[kind]
        endpoint = f"MED/{quote(cleaned_pmid, safe='')}/{kind}"
        records: list[CitationRecord] = []
        for page in range(1, max_pages + 1):
            response = self._http.get(
                endpoint,
                params={
                    "format": "json",
                    "pageSize": str(page_size),
                    "page": str(page),
                },
            )
            try:
                payload = response.json()
            except ValueError as exc:
                raise SourceError("Europe PMC returned invalid JSON") from exc
            if not isinstance(payload, dict):
                raise SourceError("Europe PMC returned an unexpected payload")

            container = payload.get(list_key)
            items: list[dict[str, Any]] = []
            if isinstance(container, dict):
                raw_items = container.get(item_key) or []
                if isinstance(raw_items, list):
                    items = [item for item in raw_items if isinstance(item, dict)]

            for item in items:
                parsed = _parse_record(item)
                if parsed is not None:
                    records.append(parsed)

            hit_count = _optional_int(payload.get("hitCount"))
            if not items:
                break
            if hit_count is not None and len(records) >= hit_count:
                break
            if hit_count is None and len(items) < page_size:
                break
        return records
