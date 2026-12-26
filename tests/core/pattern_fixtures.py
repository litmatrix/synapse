"""Reusable fixture loader for local-corpus pattern detector tests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from synapse.core.evidence import compute_claim_key
from synapse.core.local_corpus import LocalSourceDocument, normalize_entity_name
from synapse.domains.base import DocumentChunk, StoredClaim, StoredConcept


@dataclass(frozen=True)
class PatternCorpusFixture:
    documents: list[LocalSourceDocument]
    concepts: list[StoredConcept]
    claims: list[StoredClaim]
    community_by_node: dict[str, str]


def load_pattern_corpus() -> PatternCorpusFixture:
    path = Path(__file__).resolve().parents[1] / "fixtures" / "pattern_corpus.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    documents = [
        LocalSourceDocument(
            document_id=int(document["document_id"]),
            title=str(document["title"]),
            chunks=[
                DocumentChunk(
                    chunk_index=int(chunk["chunk_index"]),
                    text=str(chunk["text"]),
                )
                for chunk in document["chunks"]
            ],
        )
        for document in data["documents"]
    ]
    concepts = [
        StoredConcept(
            document_id=int(concept["document_id"]),
            normalized_name=normalize_entity_name(str(concept["name"])),
            name=str(concept["name"]),
            concept_type=str(concept["concept_type"]),
            mention_count=int(concept["mention_count"]),
            confidence=float(concept["confidence"]),
            evidence_quotes=list(concept["evidence_quotes"]),
        )
        for concept in data["concepts"]
    ]
    claims: list[StoredClaim] = []
    for claim in data["claims"]:
        subject = str(claim["subject"])
        obj = str(claim["object"])
        predicate = str(claim["predicate"])
        polarity = str(claim.get("polarity", "positive"))
        subject_normalized = normalize_entity_name(subject)
        object_normalized = normalize_entity_name(obj)
        claims.append(
            StoredClaim(
                document_id=int(claim["document_id"]),
                subject=subject,
                predicate=predicate,
                object=obj,
                subject_normalized=subject_normalized,
                object_normalized=object_normalized,
                confidence=float(claim["confidence"]),
                chunk_index=int(claim["chunk_index"]),
                evidence_quote=str(claim["evidence_quote"]),
                claim_key=compute_claim_key(
                    subject=subject_normalized,
                    predicate=predicate,
                    object=object_normalized,
                    polarity=polarity,
                ),
                polarity=polarity,
            )
        )
    return PatternCorpusFixture(
        documents=documents,
        concepts=concepts,
        claims=claims,
        community_by_node={
            str(key): str(value) for key, value in data["community_by_node"].items()
        },
    )
