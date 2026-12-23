"""Repository for generic document sections, chunks, and source documents."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from synapse.db.models import DocumentChunk as DocumentChunkRow
from synapse.db.models import DocumentSection as DocumentSectionRow
from synapse.db.models import Paper
from synapse.domains.base import DocumentChunk, DocumentSection, SourceDocument


class DocumentRepository:
    """Read/write domain-neutral sections and chunks for a source document."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def has_chunks(self, document_id: int) -> bool:
        stmt = (
            select(DocumentChunkRow.id).where(DocumentChunkRow.document_id == document_id).limit(1)
        )
        return self.session.scalar(stmt) is not None

    def replace_structure(
        self,
        document_id: int,
        *,
        sections: Sequence[DocumentSection],
        chunks: Sequence[DocumentChunk],
    ) -> None:
        if self.session.get(Paper, document_id) is None:
            raise LookupError(f"document not found: {document_id}")
        self.session.execute(
            delete(DocumentChunkRow).where(DocumentChunkRow.document_id == document_id)
        )
        self.session.execute(
            delete(DocumentSectionRow).where(DocumentSectionRow.document_id == document_id)
        )
        self.session.flush()
        for section in sections:
            self.session.add(
                DocumentSectionRow(
                    document_id=document_id,
                    section_index=section.section_index,
                    title=section.title,
                    level=section.level,
                    text=section.text,
                    start_offset=section.start_offset,
                    end_offset=section.end_offset,
                )
            )
        for chunk in chunks:
            self.session.add(
                DocumentChunkRow(
                    document_id=document_id,
                    chunk_index=chunk.chunk_index,
                    section_index=chunk.section_index,
                    text=chunk.text,
                    start_offset=chunk.start_offset,
                    end_offset=chunk.end_offset,
                    page=chunk.page,
                )
            )
        self.session.flush()

    def get_sections(self, document_id: int) -> list[DocumentSection]:
        stmt = (
            select(DocumentSectionRow)
            .where(DocumentSectionRow.document_id == document_id)
            .order_by(DocumentSectionRow.section_index)
        )
        rows = list(self.session.scalars(stmt))
        return [
            DocumentSection(
                section_index=row.section_index,
                title=row.title,
                level=row.level,
                text=row.text,
                start_offset=row.start_offset,
                end_offset=row.end_offset,
            )
            for row in rows
        ]

    def get_chunks(self, document_id: int) -> list[DocumentChunk]:
        stmt = (
            select(DocumentChunkRow)
            .where(DocumentChunkRow.document_id == document_id)
            .order_by(DocumentChunkRow.chunk_index)
        )
        rows = list(self.session.scalars(stmt))
        return [
            DocumentChunk(
                chunk_index=row.chunk_index,
                section_index=row.section_index,
                text=row.text,
                start_offset=row.start_offset,
                end_offset=row.end_offset,
                page=row.page,
            )
            for row in rows
        ]

    def get_source_document(self, document_id: int) -> SourceDocument | None:
        paper = self.session.get(Paper, document_id)
        if paper is None:
            return None
        metadata: dict[str, object] = {}
        if paper.journal:
            metadata["journal"] = paper.journal
        if paper.mesh_terms:
            metadata["mesh_terms"] = list(paper.mesh_terms)
        return SourceDocument(
            document_id=paper.id,
            source=paper.source.value,
            source_id=paper.source_id,
            title=paper.title,
            abstract=paper.abstract,
            authors=list(paper.authors or []),
            publication_year=paper.pub_year,
            doi=paper.doi,
            pmid=paper.pmid,
            metadata=metadata,
            sections=self.get_sections(document_id),
            chunks=self.get_chunks(document_id),
        )
