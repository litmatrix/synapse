"""Tests for generic document structure persistence."""

from __future__ import annotations

import pytest
from sqlalchemy.engine import Engine

from synapse.core.documents import document_structure_from_abstract
from synapse.db.base import PaperSource
from synapse.db.engine import session_scope
from synapse.db.models import DocumentChunk, DocumentSection
from synapse.db.repositories import DocumentRepository, PaperRepository
from synapse.domains.base import DocumentChunk as DocumentChunkData
from synapse.domains.base import DocumentSection as DocumentSectionData


def test_document_repository_roundtrip_and_source_view(engine: Engine) -> None:
    with session_scope(engine) as session:
        paper = PaperRepository(session).upsert(
            source=PaperSource.MANUAL,
            source_id="doc-1",
            title="Engineering notes",
            abstract="Abstract text.",
            authors=["Ada Lovelace"],
            journal="Internal",
            pub_year=2026,
            doi="10.1000/doc-1",
        )
        sections, chunks = document_structure_from_abstract(paper.abstract)
        repo = DocumentRepository(session)
        assert repo.has_chunks(paper.id) is False
        repo.replace_structure(paper.id, sections=sections, chunks=chunks)
        assert repo.has_chunks(paper.id) is True
        document = repo.get_source_document(paper.id)
        assert document is not None
        assert document.source == "manual"
        assert document.source_id == "doc-1"
        assert document.title == "Engineering notes"
        assert document.publication_year == 2026
        assert document.metadata == {"journal": "Internal"}
        assert len(document.sections) == 1
        assert document.sections[0].title == "Abstract"
        assert len(document.chunks) == 1
        assert document.chunks[0].text == "Abstract text."
        paper_id = paper.id

    with session_scope(engine) as session:
        repo = DocumentRepository(session)
        repo.replace_structure(
            paper_id,
            sections=[
                DocumentSectionData(
                    section_index=0,
                    title="Introduction",
                    text="New text",
                    start_offset=0,
                    end_offset=8,
                )
            ],
            chunks=[
                DocumentChunkData(
                    chunk_index=0,
                    section_index=0,
                    text="New text",
                    start_offset=0,
                    end_offset=8,
                    page=2,
                )
            ],
        )
        sections = repo.get_sections(paper_id)
        chunks = repo.get_chunks(paper_id)
        assert [(s.title, s.text) for s in sections] == [("Introduction", "New text")]
        assert [(c.text, c.page) for c in chunks] == [("New text", 2)]
        assert session.query(DocumentSection).count() == 1
        assert session.query(DocumentChunk).count() == 1

    with session_scope(engine) as session:
        repo = DocumentRepository(session)
        with pytest.raises(LookupError):
            repo.replace_structure(9999, sections=[], chunks=[])
        assert repo.get_source_document(9999) is None
