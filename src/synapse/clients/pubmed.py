"""NCBI PubMed E-utilities client."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from defusedxml import ElementTree as ET
from defusedxml.common import DefusedXmlException

from synapse.clients.base import CachedHttpClient, RateLimiter, SourceError
from synapse.clients.models import PubMedArticle, PubMedSearchResult
from synapse.config import PubMedSettings, Settings
from synapse.db.repositories.cache import HttpCacheStore

PUBMED_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
DEFAULT_FETCH_CHUNK_SIZE = 200
_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")


def _element_text(element: Any | None) -> str | None:
    if element is None:
        return None
    text = "".join(element.itertext()).strip()
    return text or None


def _parse_pub_year(article: Any) -> int | None:
    candidates = [
        article.findtext("./MedlineCitation/Article/Journal/JournalIssue/PubDate/Year"),
        article.findtext("./MedlineCitation/Article/Journal/JournalIssue/PubDate/MedlineDate"),
        article.findtext("./MedlineCitation/Article/ArticleDate/Year"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        match = _YEAR_RE.search(candidate)
        if match:
            return int(match.group(1))
    return None


def _parse_abstract(article: Any) -> str | None:
    parts: list[str] = []
    for node in article.findall("./MedlineCitation/Article/Abstract/AbstractText"):
        text = _element_text(node)
        if text is None:
            continue
        label = node.get("Label")
        parts.append(f"{label}: {text}" if label else text)
    return " ".join(parts) if parts else None


def _parse_authors(article: Any) -> list[str]:
    authors: list[str] = []
    for author in article.findall("./MedlineCitation/Article/AuthorList/Author"):
        collective = _element_text(author.find("CollectiveName"))
        if collective:
            authors.append(collective)
            continue
        last_name = _element_text(author.find("LastName")) or ""
        initials = _element_text(author.find("Initials")) or _element_text(author.find("ForeName"))
        display = " ".join(part for part in (last_name, initials) if part)
        if display:
            authors.append(display)
    return authors


def _parse_identifiers(article: Any) -> tuple[str | None, str | None]:
    doi: str | None = None
    pmcid: str | None = None
    for identifier in article.findall("./PubmedData/ArticleIdList/ArticleId"):
        id_type = identifier.get("IdType")
        value = _element_text(identifier)
        if id_type == "doi" and doi is None:
            doi = value
        elif id_type == "pmc" and pmcid is None:
            pmcid = value
    if doi is None:
        for location in article.findall("./MedlineCitation/Article/ELocationID"):
            if location.get("EIdType") == "doi":
                doi = _element_text(location)
                break
    return doi, pmcid


def _parse_article(article: Any) -> PubMedArticle | None:
    pmid = _element_text(article.find("./MedlineCitation/PMID"))
    if pmid is None:
        return None
    doi, pmcid = _parse_identifiers(article)
    mesh_terms = [
        text
        for node in article.findall("./MedlineCitation/MeshHeadingList/MeshHeading/DescriptorName")
        if (text := _element_text(node)) is not None
    ]
    publication_types = [
        text
        for node in article.findall("./MedlineCitation/Article/PublicationTypeList/PublicationType")
        if (text := _element_text(node)) is not None
    ]
    return PubMedArticle(
        pmid=pmid,
        title=_element_text(article.find("./MedlineCitation/Article/ArticleTitle")) or "",
        abstract=_parse_abstract(article),
        authors=_parse_authors(article),
        journal=_element_text(article.find("./MedlineCitation/Article/Journal/Title")),
        pub_year=_parse_pub_year(article),
        doi=doi,
        pmcid=pmcid,
        mesh_terms=mesh_terms,
        publication_types=publication_types,
    )


def parse_pubmed_xml(content: bytes) -> list[PubMedArticle]:
    """Parse an EFetch XML payload into article records."""
    try:
        root = ET.fromstring(content)
    except (ET.ParseError, DefusedXmlException) as exc:
        raise SourceError("PubMed efetch returned invalid or unsafe XML") from exc
    articles: list[PubMedArticle] = []
    for node in root.findall(".//PubmedArticle"):
        parsed = _parse_article(node)
        if parsed is not None:
            articles.append(parsed)
    return articles


class PubMedClient:
    def __init__(self, settings: PubMedSettings, *, http: CachedHttpClient) -> None:
        self._settings = settings
        self._http = http

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        cache: HttpCacheStore | None = None,
    ) -> PubMedClient:
        http = CachedHttpClient(
            source="pubmed",
            base_url=PUBMED_BASE_URL,
            cache=cache,
            rate_limiter=RateLimiter(settings.pubmed.effective_requests_per_second),
            timeout=settings.http.timeout_seconds,
            max_retries=settings.http.max_retries,
            backoff_base=settings.http.backoff_base_seconds,
        )
        return cls(settings.pubmed, http=http)

    def close(self) -> None:
        self._http.close()

    def _common_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {"db": "pubmed"}
        if self._settings.tool:
            params["tool"] = self._settings.tool
        if self._settings.email:
            params["email"] = self._settings.email
        if self._settings.api_key is not None:
            params["api_key"] = self._settings.api_key.get_secret_value()
        return params

    def _esearch(
        self,
        term: str,
        *,
        mindate: str | None,
        maxdate: str | None,
        datetype: str,
        retmax: int,
        retstart: int,
    ) -> PubMedSearchResult:
        params = self._common_params()
        params.update(
            {
                "term": term,
                "retmode": "json",
                "retmax": str(retmax),
                "retstart": str(retstart),
            }
        )
        if mindate is not None:
            params["mindate"] = mindate
        if maxdate is not None:
            params["maxdate"] = maxdate
        if mindate is not None or maxdate is not None:
            params["datetype"] = datetype

        response = self._http.get("esearch.fcgi", params=params)
        try:
            payload = response.json()
        except ValueError as exc:
            raise SourceError("PubMed esearch returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise SourceError("PubMed esearch returned an unexpected payload")
        result = payload.get("esearchresult")
        if not isinstance(result, dict):
            raise SourceError("PubMed esearch response is missing esearchresult")
        raw_ids = result.get("idlist") or []
        pmids = [str(pmid) for pmid in raw_ids]
        translation = result.get("querytranslation")
        return PubMedSearchResult(
            count=int(result.get("count") or 0),
            pmids=pmids,
            query_translation=str(translation) if translation is not None else None,
        )

    def count(
        self,
        term: str,
        *,
        mindate: str | None = None,
        maxdate: str | None = None,
        datetype: str = "pdat",
    ) -> int:
        return self._esearch(
            term,
            mindate=mindate,
            maxdate=maxdate,
            datetype=datetype,
            retmax=0,
            retstart=0,
        ).count

    def search(
        self,
        term: str,
        *,
        mindate: str | None = None,
        maxdate: str | None = None,
        datetype: str = "pdat",
        retmax: int = 500,
        retstart: int = 0,
    ) -> PubMedSearchResult:
        return self._esearch(
            term,
            mindate=mindate,
            maxdate=maxdate,
            datetype=datetype,
            retmax=retmax,
            retstart=retstart,
        )

    def fetch(
        self,
        pmids: Sequence[str],
        *,
        chunk_size: int = DEFAULT_FETCH_CHUNK_SIZE,
    ) -> list[PubMedArticle]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        unique_pmids = [pmid for pmid in dict.fromkeys(pmids) if pmid]
        if not unique_pmids:
            return []
        articles: list[PubMedArticle] = []
        for start in range(0, len(unique_pmids), chunk_size):
            chunk = unique_pmids[start : start + chunk_size]
            params = self._common_params()
            params.update({"id": ",".join(chunk), "retmode": "xml"})
            response = self._http.get("efetch.fcgi", params=params)
            articles.extend(parse_pubmed_xml(response.content))
        return articles
