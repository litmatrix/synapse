"""Repository for cached papers and full-text search."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from synapse.db.base import PaperSource, utcnow
from synapse.db.models import Paper

_FTS_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def compute_content_hash(title: str, abstract: str | None) -> str:
    """Hash normalized title and abstract content to detect paper updates."""
    normalized = f"{title.strip()}\n{(abstract or '').strip()}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _build_fts_query(query: str) -> str:
    tokens = _FTS_TOKEN_RE.findall(query)
    return " ".join(f'"{token}"' for token in tokens)


class PaperRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, paper_id: int) -> Paper | None:
        return self.session.get(Paper, paper_id)

    def get_by_source_id(self, source: PaperSource, source_id: str) -> Paper | None:
        stmt = select(Paper).where(Paper.source == source, Paper.source_id == source_id)
        return self.session.scalar(stmt)

    def get_many(self, paper_ids: Sequence[int]) -> list[Paper]:
        if not paper_ids:
            return []
        stmt = select(Paper).where(Paper.id.in_(paper_ids)).order_by(Paper.id)
        return list(self.session.scalars(stmt))

    def upsert(
        self,
        *,
        source: PaperSource,
        source_id: str,
        title: str,
        abstract: str | None = None,
        pmid: str | None = None,
        doi: str | None = None,
        authors: list[str] | None = None,
        mesh_terms: list[str] | None = None,
        journal: str | None = None,
        pub_year: int | None = None,
        fetched_at: datetime | None = None,
    ) -> Paper:
        now = utcnow()
        content_hash = compute_content_hash(title, abstract)
        paper = self.get_by_source_id(source, source_id)
        if paper is None:
            paper = Paper(
                source=source,
                source_id=source_id,
                title=title,
                abstract=abstract,
                pmid=pmid,
                doi=doi,
                authors=authors,
                mesh_terms=mesh_terms,
                journal=journal,
                pub_year=pub_year,
                content_hash=content_hash,
                fetched_at=fetched_at or now,
                created_at=now,
                updated_at=now,
            )
            self.session.add(paper)
        else:
            paper.title = title
            paper.abstract = abstract
            paper.pmid = pmid
            paper.doi = doi
            paper.authors = authors
            paper.mesh_terms = mesh_terms
            paper.journal = journal
            paper.pub_year = pub_year
            paper.content_hash = content_hash
            paper.fetched_at = fetched_at or now
            paper.updated_at = now
        self.session.flush()
        return paper

    def delete(self, paper_id: int) -> bool:
        paper = self.get(paper_id)
        if paper is None:
            return False
        self.session.delete(paper)
        self.session.flush()
        return True

    def count(self) -> int:
        total = self.session.scalar(select(func.count()).select_from(Paper))
        return int(total or 0)

    def search_fts(self, query: str, limit: int = 20) -> list[Paper]:
        """Search cached papers using FTS5 with safely quoted tokens."""
        match = _build_fts_query(query)
        if not match:
            return []
        stmt = text(
            "SELECT rowid FROM papers_fts WHERE papers_fts MATCH :match "
            "ORDER BY bm25(papers_fts) LIMIT :limit"
        )
        paper_ids = list(self.session.execute(stmt, {"match": match, "limit": limit}).scalars())
        if not paper_ids:
            return []
        papers = {
            paper.id: paper
            for paper in self.session.scalars(select(Paper).where(Paper.id.in_(paper_ids)))
        }
        return [papers[paper_id] for paper_id in paper_ids if paper_id in papers]
