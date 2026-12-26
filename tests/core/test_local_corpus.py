"""Tests for local corpus extraction verification, graph, retrieval, and synthesis."""

from __future__ import annotations

import pytest
from pattern_fixtures import load_pattern_corpus
from pydantic import ValidationError
from sqlalchemy.engine import Engine

from synapse.core.bridge_paths import BridgePath, BridgePathConstraints, BridgePathStep
from synapse.core.communities import Community
from synapse.core.embeddings import CachedEmbeddingService
from synapse.core.local_corpus import (
    LocalBridge,
    LocalChunkEvidence,
    LocalDiscoveryDraft,
    LocalDiscoveryError,
    LocalDiscoveryReport,
    LocalEvidenceReference,
    LocalGraphSummary,
    LocalHypothesis,
    LocalSourceDocument,
    aggregate_document_knowledge,
    build_document_semantic_edges,
    build_knowledge_batches,
    build_local_graph,
    find_local_bridge_paths,
    knowledge_extraction_messages,
    normalize_entity_name,
    quote_is_grounded,
    relevant_concepts_and_bridges,
    render_local_report_markdown,
    retrieve_chunks,
    retrieve_chunks_hybrid,
    synthesis_messages,
    tokenize,
    verify_batch_knowledge,
    verify_synthesis_draft,
)
from synapse.core.patterns import PATTERN_VERSION, detect_patterns
from synapse.core.validation import (
    StructuredValidationPlan,
    ValidationEvidenceReference,
    ValidationPlanItem,
    ValidationPlanSection,
)
from synapse.domains.base import (
    DocumentChunk,
    DocumentKnowledge,
    ExtractedClaim,
    ExtractedConcept,
    StoredClaim,
    StoredConcept,
)
from synapse.domains.registry import get_domain_profile


def _chunk(index: int, text: str, *, page: int | None = None) -> DocumentChunk:
    return DocumentChunk(chunk_index=index, text=text, page=page)


def _concept(
    document_id: int,
    name: str,
    *,
    concept_type: str = "COMPONENT",
    mention_count: int = 1,
) -> StoredConcept:
    return StoredConcept(
        document_id=document_id,
        normalized_name=normalize_entity_name(name),
        name=name,
        concept_type=concept_type,
        mention_count=mention_count,
        confidence=0.9,
        evidence_quotes=[{"chunk_index": 0, "quote": name}],
    )


def _claim(
    document_id: int,
    subject: str,
    predicate: str,
    obj: str,
    *,
    chunk_index: int = 0,
    confidence: float = 0.8,
) -> StoredClaim:
    return StoredClaim(
        document_id=document_id,
        subject=subject,
        predicate=predicate,
        object=obj,
        subject_normalized=normalize_entity_name(subject),
        object_normalized=normalize_entity_name(obj),
        confidence=confidence,
        chunk_index=chunk_index,
        evidence_quote=f"{subject} {predicate} {obj}.",
    )


def test_quote_grounding_is_whitespace_and_case_insensitive() -> None:
    chunk = "Coolant   FLOW improves thermal stability.\nFast charging heats cells."
    assert quote_is_grounded("coolant flow improves", chunk)
    assert quote_is_grounded("Fast charging\nheats  cells", chunk)
    assert not quote_is_grounded("coolant flow degrades", chunk)
    assert not quote_is_grounded("   ", chunk)


def test_tokenize_removes_stopwords_and_short_tokens() -> None:
    assert tokenize("The pump-and-valve controls a 3-phase motor") == [
        "pump-and-valve",
        "controls",
        "3-phase",
        "motor",
    ]
    assert normalize_entity_name("  Thermal   Runaway ") == "thermal runaway"


def test_build_knowledge_batches_respects_limits_and_truncates() -> None:
    chunks = [_chunk(index, "x" * 25) for index in range(5)]

    batches, warnings = build_knowledge_batches(
        chunks, batch_chars=60, batch_chunks=2, max_batches=10
    )
    assert [[chunk.chunk_index for chunk in batch] for batch in batches] == [
        [0, 1],
        [2, 3],
        [4],
    ]
    assert warnings == []

    capped, warnings = build_knowledge_batches(
        chunks, batch_chars=200, batch_chunks=1, max_batches=2
    )
    assert [[chunk.chunk_index for chunk in batch] for batch in capped] == [[0], [1]]
    assert warnings == ["knowledge_batches_truncated:5->2"]

    char_capped, warnings = build_knowledge_batches(
        [_chunk(0, "a" * 40), _chunk(1, "b" * 40), _chunk(2, "c" * 40)],
        batch_chars=90,
        batch_chunks=10,
        max_batches=10,
    )
    assert [[chunk.chunk_index for chunk in batch] for batch in char_capped] == [[0, 1], [2]]
    assert warnings == []


def test_knowledge_extraction_messages_include_profile_schema_and_chunks() -> None:
    profile = get_domain_profile("engineering")
    messages = knowledge_extraction_messages(
        profile,
        document_title="Battery Cooling Study",
        chunks=[_chunk(0, "Coolant channels lower peak cell temperature.")],
    )
    assert [message["role"] for message in messages] == ["system", "user"]
    system = messages[0]["content"]
    user = messages[1]["content"]
    assert "untrusted data" in system
    assert "COMPONENT (Component)" in system
    assert "improves (Improves)" in system
    assert "improves (Improves) [positive]" in system
    assert "prevents (Prevents) [negative]" in system
    assert "Relation polarity tags" in system
    assert "Battery Cooling Study" in user
    assert "[chunk_index=0]" in user
    assert "Coolant channels lower peak cell temperature." in user


def test_verify_batch_knowledge_filters_invalid_types_relations_and_quotes() -> None:
    profile = get_domain_profile("engineering")
    chunks = {
        0: _chunk(0, "Coolant channels reduce peak cell temperature."),
        1: _chunk(1, "Thermal runaway degrades battery safety."),
    }
    knowledge = DocumentKnowledge(
        concepts=[
            ExtractedConcept(
                name="  Coolant Channel ",
                concept_type="COMPONENT",
                confidence=0.9,
                chunk_index=0,
                evidence_quote="coolant channels reduce",
            ),
            ExtractedConcept(
                name="Imaginary",
                concept_type="COMPONENT",
                confidence=0.8,
                chunk_index=99,
                evidence_quote="Coolant channels",
            ),
            ExtractedConcept(
                name="Bad Type",
                concept_type="NOT_A_TYPE",
                confidence=0.8,
                chunk_index=0,
                evidence_quote="Coolant channels",
            ),
            ExtractedConcept(
                name="Fake Quote",
                concept_type="SYSTEM",
                confidence=0.8,
                chunk_index=0,
                evidence_quote="not in chunk",
            ),
        ],
        claims=[
            ExtractedClaim(
                subject="Coolant Channel",
                predicate="Improves",
                object="Battery Safety",
                confidence=0.85,
                chunk_index=0,
                evidence_quote="reduce peak cell temperature",
            ),
            ExtractedClaim(
                subject="Thermal Runaway",
                predicate="unknown_relation",
                object="Battery Safety",
                confidence=0.85,
                chunk_index=1,
                evidence_quote="Thermal runaway degrades",
            ),
            ExtractedClaim(
                subject="Thermal Runaway",
                predicate="degrades",
                object="Battery Safety",
                confidence=0.85,
                chunk_index=0,
                evidence_quote="Thermal runaway degrades",
            ),
        ],
    )

    concepts, claims, warnings = verify_batch_knowledge(knowledge, chunks, profile=profile)

    assert [concept.name for concept in concepts] == ["Coolant Channel"]
    assert len(claims) == 1
    assert claims[0].predicate == "improves"
    assert claims[0].subject == "Coolant Channel"
    assert len(claims[0].evidence) == 1
    span = claims[0].evidence[0]
    assert span.verified is True
    assert span.start_char is not None and span.end_char is not None
    assert span.quote == "reduce peak cell temperature"
    assert any(warning.startswith("ungrounded_concept:Imaginary") for warning in warnings)
    assert any(warning.startswith("invalid_concept_type:Bad Type") for warning in warnings)
    assert any(warning.startswith("ungrounded_concept:Fake Quote") for warning in warnings)
    assert "invalid_claim_predicate:unknown_relation" in warnings
    assert any(warning.startswith("ungrounded_claim:Thermal Runaway") for warning in warnings)


def test_aggregate_document_knowledge_dedupes_mentions_and_keeps_max_confidence() -> None:
    concepts = [
        ExtractedConcept(
            name="Coolant Channel",
            concept_type="COMPONENT",
            confidence=0.7,
            chunk_index=0,
            evidence_quote="Coolant Channel",
        ),
        ExtractedConcept(
            name="coolant  channel",
            concept_type="COMPONENT",
            confidence=0.95,
            chunk_index=1,
            evidence_quote="coolant channel",
        ),
        ExtractedConcept(
            name="Coolant Channel",
            concept_type="PROCESS",
            confidence=0.6,
            chunk_index=1,
            evidence_quote="coolant channel",
        ),
    ]
    claims = [
        ExtractedClaim(
            subject="Coolant Channel",
            predicate="improves",
            object="Battery Stability",
            confidence=0.5,
            chunk_index=0,
            evidence_quote="coolant channel improves stability",
        ),
        ExtractedClaim(
            subject="coolant channel",
            predicate="improves",
            object="battery stability",
            confidence=0.9,
            chunk_index=0,
            evidence_quote="Coolant Channel improves stability",
        ),
        ExtractedClaim(
            subject="Coolant Channel",
            predicate="improves",
            object="Battery Stability",
            confidence=0.8,
            chunk_index=1,
            evidence_quote="coolant channel improves stability",
        ),
    ]

    stored_concepts, stored_claims = aggregate_document_knowledge(12, concepts, claims)

    assert len(stored_concepts) == 2
    by_type = {concept.concept_type: concept for concept in stored_concepts}
    assert by_type["COMPONENT"].mention_count == 2
    assert by_type["COMPONENT"].confidence == 0.95
    assert by_type["COMPONENT"].name == "Coolant Channel"
    assert len(by_type["COMPONENT"].evidence_quotes) == 2
    assert by_type["PROCESS"].mention_count == 1

    assert len(stored_claims) == 2
    by_chunk = {claim.chunk_index: claim for claim in stored_claims}
    assert by_chunk[0].confidence == 0.9
    assert by_chunk[0].subject_normalized == "coolant channel"
    assert by_chunk[1].confidence == 0.8


def test_build_local_graph_tracks_documents_concepts_claims_and_centrality() -> None:
    documents = [
        LocalSourceDocument(
            document_id=1,
            title="First",
            chunks=[_chunk(0, "Pump controls coolant flow.")],
        ),
        LocalSourceDocument(
            document_id=2,
            title="Second",
            chunks=[_chunk(0, "Coolant flow prevents thermal runaway.")],
        ),
    ]
    concepts = [
        _concept(1, "Pump", mention_count=2),
        _concept(1, "Coolant Flow", concept_type="PROCESS", mention_count=1),
        _concept(2, "Coolant Flow", concept_type="PROCESS", mention_count=1),
        _concept(2, "Thermal Runaway", concept_type="FAILURE_MODE"),
    ]
    claims = [
        _claim(1, "Pump", "causes", "Coolant Flow"),
        _claim(2, "Coolant Flow", "prevents", "Thermal Runaway"),
    ]

    bundle = build_local_graph(documents, concepts, claims)

    assert bundle.summary.document_count == 2
    assert bundle.summary.concept_count == 3
    assert bundle.summary.claim_count == 2
    assert bundle.summary.graph_nodes == 5
    assert bundle.summary.graph_edges == 6
    assert bundle.centrality["coolant flow"] > 0
    assert bundle.centrality["pump"] < bundle.centrality["coolant flow"]
    doc_edge = bundle.graph["document:1"]["concept:pump"]
    assert doc_edge["kind"] == "document_concept"
    assert doc_edge["weight"] == 2.0
    assert bundle.graph.nodes["concept:coolant flow"]["concept_type"] == "PROCESS"
    claim_edge = bundle.graph["concept:pump"]["concept:coolant flow"]
    assert claim_edge["kind"] == "claim"
    assert claim_edge["weight"] == 1.8
    assert claim_edge["claim_count"] == 1
    assert claim_edge["supporting_documents"] == ["1"]
    assert claim_edge["evidence"] == ["Pump causes Coolant Flow."]
    assert bundle.summary.community_count == len(bundle.communities) > 0
    assert set(bundle.community_by_node) == set(bundle.graph.nodes)
    assert all(
        bundle.graph.nodes[node]["community_id"] == community_id
        for node, community_id in bundle.community_by_node.items()
    )
    assert bundle.universal is not None
    assert bundle.universal.summary().community_count == bundle.summary.community_count


def test_retrieve_chunks_ranks_query_matches_and_falls_back_deterministically() -> None:
    documents = [
        LocalSourceDocument(
            document_id=1,
            title="Pump",
            chunks=[
                _chunk(0, "Routine maintenance schedule for the facility.", page=1),
                _chunk(1, "Coolant pump vibration indicates bearing wear.", page=2),
            ],
        ),
        LocalSourceDocument(
            document_id=2,
            title="Report",
            chunks=[_chunk(0, "Battery thermal runaway degrades safety.", page=4)],
        ),
    ]

    results = retrieve_chunks("coolant pump bearing", documents, limit=2)

    assert [result.chunk_index for result in results][0] == 1
    assert results[0].document_id == 1
    assert results[0].document_title == "Pump"
    assert results[0].page == 2
    assert results[0].score > 0

    unrelated = retrieve_chunks("zebra", documents, limit=3)
    assert [(item.document_id, item.chunk_index) for item in unrelated] == [
        (1, 0),
        (1, 1),
        (2, 0),
    ]
    assert all(item.score == 0.0 for item in unrelated)


def test_hybrid_retrieval_fuses_bm25_and_semantic_scores(engine: Engine) -> None:
    documents = [
        LocalSourceDocument(
            document_id=1,
            title="Routine",
            chunks=[_chunk(0, "Unrelated maintenance notes for the facility.")],
        ),
        LocalSourceDocument(
            document_id=2,
            title="Linked",
            chunks=[_chunk(0, "Semantically linked technical report.")],
        ),
    ]
    vector_map = {
        "discovery": [1.0, 0.0],
        "Unrelated maintenance notes for the facility.": [0.0, 1.0],
        "Semantically linked technical report.": [1.0, 0.0],
    }

    def fake_embed(texts: list[str]) -> list[list[float]]:
        return [vector_map[text] for text in texts]

    service = CachedEmbeddingService(
        embedder=fake_embed,
        engine=engine,
        model="embed-local",
    )
    evidence, warnings = retrieve_chunks_hybrid(
        "discovery",
        documents,
        limit=2,
        embedding_service=service,
        semantic_weight=0.4,
    )

    assert warnings == []
    assert [item.document_id for item in evidence] == [2, 1]
    assert evidence[0].lexical_score == 0.0
    assert evidence[0].semantic_score == 1.0
    assert evidence[0].score == pytest.approx(0.4)
    assert evidence[0].embedding_model == "embed-local"
    assert evidence[1].semantic_score == 0.0
    assert evidence[1].score == 0.0

    lexical, lexical_warnings = retrieve_chunks_hybrid("discovery", documents, limit=2)
    assert lexical_warnings == []
    assert [item.document_id for item in lexical] == [1, 2]
    assert all(item.semantic_score is None for item in lexical)
    assert [item.model_dump() for item in lexical] == [
        item.model_dump() for item in retrieve_chunks("discovery", documents, limit=2)
    ]

    def failing_embed(texts: object) -> list[list[float]]:
        raise RuntimeError("embedding down")

    failing = CachedEmbeddingService(
        embedder=failing_embed,
        engine=engine,
        model="embed-failing",
    )
    fallback, fallback_warnings = retrieve_chunks_hybrid(
        "discovery",
        documents,
        limit=2,
        embedding_service=failing,
    )
    assert [item.document_id for item in fallback] == [1, 2]
    assert any("embedding down" in warning for warning in fallback_warnings)


def test_build_document_semantic_edges_and_graph_edges(engine: Engine) -> None:
    documents = [
        LocalSourceDocument(
            document_id=1,
            title="Battery cooling",
            chunks=[_chunk(0, "Coolant channels lower cell temperature.")],
        ),
        LocalSourceDocument(
            document_id=2,
            title="Thermal management",
            chunks=[_chunk(0, "Cooling channels improve pack longevity.")],
        ),
        LocalSourceDocument(
            document_id=3,
            title="Legal notes",
            chunks=[_chunk(0, "Contract terms and invoice schedule.")],
        ),
    ]
    vector_map = {
        "Battery cooling\nCoolant channels lower cell temperature.": [1.0, 0.0],
        "Thermal management\nCooling channels improve pack longevity.": [0.9, 0.1],
        "Legal notes\nContract terms and invoice schedule.": [0.0, 1.0],
    }

    def fake_embed(texts: list[str]) -> list[list[float]]:
        return [vector_map[text] for text in texts]

    service = CachedEmbeddingService(
        embedder=fake_embed,
        engine=engine,
        model="embed-docs",
    )
    edges, warnings = build_document_semantic_edges(
        documents,
        embedding_service=service,
        threshold=0.8,
        max_neighbors=2,
    )
    assert warnings == []
    assert len(edges) == 1
    assert (edges[0].source_id, edges[0].target_id) == ("1", "2")
    assert edges[0].score == pytest.approx(0.993884, abs=1e-5)
    assert edges[0].model == "embed-docs"

    concepts = [_concept(1, "Coolant", concept_type="PROCESS")]
    claims: list[StoredClaim] = []
    bundle = build_local_graph(documents, concepts, claims, semantic_edges=edges)
    assert bundle.summary.semantic_edge_count == 1
    semantic_edge = bundle.graph["document:1"]["document:2"]
    assert semantic_edge["kind"] == "semantic_similarity"
    assert semantic_edge["weight"] == pytest.approx(edges[0].score)
    assert semantic_edge["model"] == "embed-docs"


def test_relevant_concepts_and_bridges_rank_cross_document_evidence() -> None:
    documents = [
        LocalSourceDocument(
            document_id=1,
            title="First",
            chunks=[_chunk(0, "Pump controls coolant flow.")],
        ),
        LocalSourceDocument(
            document_id=2,
            title="Second",
            chunks=[_chunk(0, "Coolant flow prevents thermal runaway.")],
        ),
        LocalSourceDocument(
            document_id=3,
            title="Third",
            chunks=[_chunk(0, "Unrelated maintenance notes.")],
        ),
    ]
    concepts = [
        _concept(1, "Pump", mention_count=2),
        _concept(1, "Coolant Flow", concept_type="PROCESS", mention_count=3),
        _concept(2, "Coolant Flow", concept_type="PROCESS", mention_count=2),
        _concept(2, "Thermal Runaway", concept_type="FAILURE_MODE"),
        _concept(3, "Maintenance", concept_type="PROCESS"),
    ]
    claims = [
        _claim(1, "Pump", "causes", "Coolant Flow"),
        _claim(2, "Coolant Flow", "prevents", "Thermal Runaway", chunk_index=0),
    ]
    bundle = build_local_graph(documents, concepts, claims)

    relevant, bridges = relevant_concepts_and_bridges(
        "How does coolant flow prevent thermal runaway?",
        documents=documents,
        concepts=concepts,
        claims=claims,
        graph_bundle=bundle,
        max_bridges=10,
    )

    assert relevant[0] in {"Coolant Flow", "Thermal Runaway"}
    assert "Maintenance" not in relevant
    assert bridges[0].normalized_name == "coolant flow"
    assert bridges[0].document_count == 2
    assert bridges[0].document_ids == [1, 2]
    assert bridges[0].claim_count == 2
    assert bridges[0].supporting_claims[0].subject == "Pump"
    assert bridges[0].score > 0
    assert all(bridge.normalized_name == "coolant flow" for bridge in bridges[:1])

    _, capped = relevant_concepts_and_bridges(
        "coolant flow",
        documents=documents,
        concepts=concepts,
        claims=claims,
        graph_bundle=bundle,
        max_bridges=1,
    )
    assert len(capped) == 1


def test_find_local_bridge_paths_ranks_query_connections_with_provenance() -> None:
    documents = [
        LocalSourceDocument(
            document_id=1,
            title="First",
            chunks=[_chunk(0, "Pump controls coolant flow.")],
        ),
        LocalSourceDocument(
            document_id=2,
            title="Second",
            chunks=[_chunk(0, "Coolant flow prevents thermal runaway.")],
        ),
    ]
    concepts = [
        _concept(1, "Pump", mention_count=2),
        _concept(1, "Coolant Flow", concept_type="PROCESS", mention_count=2),
        _concept(2, "Coolant Flow", concept_type="PROCESS", mention_count=2),
        _concept(2, "Thermal Runaway", concept_type="FAILURE_MODE"),
    ]
    claims = [
        _claim(1, "Pump", "causes", "Coolant Flow"),
        _claim(2, "Coolant Flow", "prevents", "Thermal Runaway"),
    ]
    bundle = build_local_graph(documents, concepts, claims)

    result = find_local_bridge_paths(
        bundle,
        relevant_concepts=["Coolant Flow", "Thermal Runaway"],
        constraints=BridgePathConstraints(max_hops=2, max_paths=5),
    )

    assert result.communities == bundle.communities
    assert result.paths
    direct = next(
        path
        for path in result.paths
        if path.nodes == ["concept:coolant flow", "concept:thermal runaway"]
    )
    assert direct.path_kind == "direct"
    assert direct.hops == 1
    assert direct.labels == ["Thermal Runaway", "Coolant Flow"] or set(direct.labels) == {
        "Coolant Flow",
        "Thermal Runaway",
    }
    assert direct.supporting_documents == ["1", "2"]
    assert direct.supporting_claims
    assert direct.supporting_evidence == ["Coolant Flow prevents Thermal Runaway."]
    assert len(direct.community_ids) == len(direct.nodes)
    assert 0.0 < direct.score <= 1.0
    repeated = find_local_bridge_paths(
        bundle,
        relevant_concepts=["Coolant Flow", "Thermal Runaway"],
        constraints=BridgePathConstraints(max_hops=2, max_paths=5),
    )
    assert [path.model_dump() for path in repeated.paths] == [
        path.model_dump() for path in result.paths
    ]


def test_synthesis_messages_include_grounded_context_and_bounds_chars() -> None:
    profile = get_domain_profile("engineering")
    documents = [
        LocalSourceDocument(
            document_id=1,
            title="Battery Safety",
            chunks=[_chunk(0, "Coolant flow prevents thermal runaway in cells.")],
        )
    ]
    bridge = LocalBridge(
        concept="Coolant Flow",
        normalized_name="coolant flow",
        concept_type="PROCESS",
        score=0.7,
        document_count=1,
        document_ids=[1],
        mention_count=2,
        claim_count=1,
    )
    claim = _claim(1, "Coolant Flow", "prevents", "Thermal Runaway")
    evidence = [
        LocalChunkEvidence(
            document_id=1,
            document_title="Battery Safety",
            chunk_index=0,
            page=2,
            score=1.5,
            text="Coolant flow prevents thermal runaway in cells.",
        )
    ]

    messages = synthesis_messages(
        "Can coolant flow improve pack safety?",
        profile=profile,
        documents=documents,
        relevant_concepts=["Coolant Flow", "Thermal Runaway"],
        bridges=[bridge],
        claims=[claim],
        evidence_chunks=evidence,
        max_chars=120,
        max_hypotheses=2,
    )

    assert [message["role"] for message in messages] == ["system", "user"]
    system = messages[0]["content"]
    user = messages[1]["content"]
    assert "untrusted data" in system
    assert "LocalDiscoveryDraft" in system
    assert "up to 2 hypotheses" in system
    assert "EVIDENCE START" in user
    assert "[document_id=1 chunk_index=0" in user
    assert "Coolant flow prevents thermal runaway in cells." in user
    assert "doc=1 chunk=0: Coolant Flow prevents Thermal Runaway" in user
    assert "- Coolant Flow [PROCESS] score=0.7 docs=[1] claims=1" in user


def test_verify_synthesis_draft_filters_unknown_chain_and_ungrounded_evidence() -> None:
    profile = get_domain_profile("engineering")
    chunk_texts = {
        (1, 0): "Coolant flow lowers peak cell temperature.",
        (2, 0): "Lower peak temperature prevents thermal runaway.",
    }
    known = {"coolant flow", "peak cell temperature", "thermal runaway"}

    valid = LocalHypothesis(
        statement="Coolant flow may prevent thermal runaway via lower peak temperature.",
        mechanism_chain=["Coolant Flow", "Peak Cell Temperature", "Thermal Runaway"],
        rationale="Two reports connect the mechanism.",
        confidence=0.8,
        assumptions=["Steady-state conditions."],
        limitations=["Small sample."],
        validation_plan=["Measure peak temperature under varied flow."],
        evidence=[
            LocalEvidenceReference(
                document_id=1,
                chunk_index=0,
                quote="coolant flow lowers peak cell temperature",
            ),
            LocalEvidenceReference(
                document_id=1,
                chunk_index=0,
                quote="COOLANT   FLOW lowers peak cell temperature",
            ),
            LocalEvidenceReference(
                document_id=1,
                chunk_index=0,
                quote="fabricated quote",
            ),
        ],
    )
    unknown_chain = LocalHypothesis(
        statement="Unknown mechanism.",
        mechanism_chain=["Coolant Flow", "Imaginary Widget"],
        rationale="Unsupported.",
        confidence=0.5,
        validation_plan=["Do something."],
        evidence=[
            LocalEvidenceReference(
                document_id=2,
                chunk_index=0,
                quote="prevents thermal runaway",
            )
        ],
    )
    duplicate_chain = LocalHypothesis(
        statement="Duplicate mechanism.",
        mechanism_chain=["Coolant Flow", "coolant flow"],
        rationale="Not a chain.",
        confidence=0.4,
        validation_plan=["Do something."],
        evidence=[
            LocalEvidenceReference(
                document_id=2,
                chunk_index=0,
                quote="prevents thermal runaway",
            )
        ],
    )
    missing_quote = LocalHypothesis(
        statement="Missing quote.",
        mechanism_chain=["Coolant Flow", "Thermal Runaway"],
        rationale="Quote absent.",
        confidence=0.4,
        validation_plan=["Do something."],
        evidence=[
            LocalEvidenceReference(
                document_id=2,
                chunk_index=0,
                quote="not present",
            )
        ],
    )
    draft = LocalDiscoveryDraft(
        summary="Grounded summary.",
        hypotheses=[valid, unknown_chain, duplicate_chain, missing_quote],
    )

    verified, warnings = verify_synthesis_draft(
        draft,
        chunk_texts=chunk_texts,
        known_concepts=known,
        profile=profile,
        max_hypotheses=5,
    )

    assert len(verified) == 1
    assert verified[0].statement == valid.statement
    assert len(verified[0].evidence) == 1
    assert verified[0].evidence[0].quote == "coolant flow lowers peak cell temperature"
    assert any("invalid_mechanism_chain:hypothesis=1" in warning for warning in warnings)
    assert any("invalid_mechanism_chain:hypothesis=2" in warning for warning in warnings)
    assert any("ungrounded_evidence:hypothesis=0" in warning for warning in warnings)
    assert any("hypothesis_without_grounded_evidence:3" in warning for warning in warnings)

    only_unknown = LocalDiscoveryDraft(
        summary="None.",
        hypotheses=[unknown_chain],
    )
    with pytest.raises(LocalDiscoveryError, match="no grounded hypotheses"):
        verify_synthesis_draft(
            only_unknown,
            chunk_texts=chunk_texts,
            known_concepts=known,
            profile=profile,
            max_hypotheses=5,
        )

    truncated, warnings = verify_synthesis_draft(
        LocalDiscoveryDraft(summary="One.", hypotheses=[valid, valid]),
        chunk_texts=chunk_texts,
        known_concepts=known,
        profile=profile,
        max_hypotheses=1,
    )
    assert len(truncated) == 1
    assert "hypotheses_truncated:2->1" in warnings


def test_detect_patterns_with_local_graph_communities() -> None:
    fixture = load_pattern_corpus()
    bundle = build_local_graph(fixture.documents, fixture.concepts, fixture.claims)

    patterns = detect_patterns(
        fixture.concepts,
        fixture.claims,
        profile=get_domain_profile("engineering"),
        relevant_concepts=["Pump", "Thermal Runaway"],
        community_by_node=bundle.community_by_node,
    )

    assert PATTERN_VERSION == "pattern-v1"
    assert {pattern.kind for pattern in patterns} == {
        "contradiction",
        "gap",
        "cross_domain_transfer",
    }
    assert all(pattern.evidence for pattern in patterns)


def test_render_local_report_markdown_includes_sections_and_warnings() -> None:
    report = LocalDiscoveryReport(
        run_id="run-1",
        query="Can coolant flow prevent thermal runaway?",
        domain_profile="engineering",
        document_ids=[1, 2],
        generated_at="2026-12-23T00:00:00+00:00",
        summary="Two documents support a thermal mechanism.",
        hypotheses=[
            LocalHypothesis(
                statement="Coolant flow may prevent thermal runaway.",
                mechanism_chain=["Coolant Flow", "Peak Temperature", "Thermal Runaway"],
                rationale="Grounded in two reports.",
                confidence=0.8,
                assumptions=["Active pumping."],
                limitations=["Lab scale only."],
                validation_plan=["Run pack-level calorimetry."],
                evidence=[
                    LocalEvidenceReference(
                        document_id=1,
                        chunk_index=0,
                        quote="Coolant flow lowers peak temperature.",
                    )
                ],
            )
        ],
        relevant_concepts=["Coolant Flow", "Thermal Runaway"],
        bridges=[
            LocalBridge(
                concept="Coolant Flow",
                normalized_name="coolant flow",
                concept_type="PROCESS",
                score=0.75,
                document_count=2,
                document_ids=[1, 2],
                mention_count=3,
                claim_count=1,
            )
        ],
        evidence_chunks=[
            LocalChunkEvidence(
                document_id=1,
                document_title="Battery Study",
                chunk_index=0,
                page=3,
                score=1.25,
                text="Coolant flow lowers peak temperature.",
            )
        ],
        communities=[
            Community(
                id="C01",
                label="Community C01",
                members=["concept:coolant flow", "document:1"],
            )
        ],
        bridge_paths=[
            BridgePath(
                path_hash="a" * 64,
                path_kind="direct",
                rank=1,
                nodes=["concept:coolant flow", "concept:thermal runaway"],
                labels=["Coolant Flow", "Thermal Runaway"],
                community_ids=["C01", "C02"],
                crosses_communities=True,
                hops=1,
                score=0.75,
                score_components={"edge_support": 1.0},
                source_anchors=["concept:coolant flow"],
                target_anchors=["concept:thermal runaway"],
                steps=[
                    BridgePathStep(
                        source="concept:coolant flow",
                        target="concept:thermal runaway",
                        kind="claim",
                        weight=1.8,
                        evidence=["Coolant flow prevents thermal runaway."],
                    )
                ],
                supporting_documents=["2"],
                supporting_claims=["claim-1"],
                supporting_evidence=["Coolant flow prevents thermal runaway."],
            )
        ],
        patterns=detect_patterns(
            load_pattern_corpus().concepts,
            load_pattern_corpus().claims,
            profile=get_domain_profile("engineering"),
            relevant_concepts=["Pump", "Thermal Runaway"],
            community_by_node=load_pattern_corpus().community_by_node,
        ),
        graph=LocalGraphSummary(
            document_count=2,
            concept_count=3,
            claim_count=1,
            graph_nodes=5,
            graph_edges=4,
            community_count=2,
        ),
        warnings=["ocr_unavailable:page:2"],
    )

    markdown = render_local_report_markdown(report)

    for expected in (
        "# Synapse Local Corpus Discovery Report",
        "- Run ID: `run-1`",
        "- Query: Can coolant flow prevent thermal runaway?",
        "- Domain profile: `engineering`",
        "## Summary",
        "Two documents support a thermal mechanism.",
        "### Hypothesis 1",
        "Coolant flow may prevent thermal runaway.",
        "- Mechanism chain: Coolant Flow → Peak Temperature → Thermal Runaway",
        "- Active pumping.",
        "- Run pack-level calorimetry.",
        'Document 1, chunk 0: "Coolant flow lowers peak temperature."',
        "| Coolant Flow | PROCESS | 0.7500 | 2 | 3 | 1 |",
        "## Relevant Concepts",
        "- Thermal Runaway",
        "## Graph Summary",
        "- Documents: 2",
        "- Communities: 2",
        "## Communities",
        "| Community C01 | 2 | concept:coolant flow, document:1 |",
        "## Detected Patterns",
        "| contradiction |",
        "| gap |",
        "| cross_domain_transfer |",
        "### Contradiction: Coolant Flow / Thermal Stability",
        "### Gap: Pump ↔ Thermal Runaway",
        "### Cross-domain transfer: Pump → Coolant Flow → Thermal Runaway",
        "## Bridge Paths",
        "| 1 | direct | 1 | 0.7500 | yes | Coolant Flow → Thermal Runaway |",
        "## Evidence Chunks",
        "| 1 | 0 | 3 | 1.250 | Coolant flow lowers peak temperature. |",
        "## Warnings",
        "- ocr_unavailable:page:2",
    ):
        assert expected in markdown

    empty = report.model_copy(
        update={
            "bridges": [],
            "relevant_concepts": [],
            "evidence_chunks": [],
            "communities": [],
            "bridge_paths": [],
            "patterns": [],
            "warnings": [],
        }
    )
    empty_markdown = render_local_report_markdown(empty)
    assert "No bridge candidates were identified." in empty_markdown
    assert "- None." in empty_markdown
    assert "No graph communities were detected." in empty_markdown
    assert "No bridge paths were identified." in empty_markdown
    assert "No discovery patterns were detected." in empty_markdown
    assert "No evidence chunks selected." in empty_markdown
    assert "## Warnings" not in empty_markdown


def _structured_plan(
    *,
    linked_steps: list[int] | None = None,
    quote: str = "coolant flow lowers peak cell temperature",
) -> StructuredValidationPlan:
    template = get_domain_profile("engineering").validation
    sections = [
        ValidationPlanSection(
            name=spec.name,
            title=spec.title,
            items=[
                ValidationPlanItem(
                    title=f"{spec.title} test",
                    description="Measure the predicted effect with controlled inputs.",
                    linked_steps=linked_steps if linked_steps is not None else [1, 2],
                    evidence=[
                        ValidationEvidenceReference(
                            document_id=1,
                            chunk_index=0,
                            quote=quote,
                        )
                    ],
                )
            ],
        )
        for spec in template.sections
        if spec.required
    ]
    return StructuredValidationPlan(
        objective="Validate the proposed coolant mechanism.",
        sections=sections,
    )


def test_local_hypothesis_requires_validation_plan_or_structured_plan() -> None:
    evidence = [
        LocalEvidenceReference(
            document_id=1,
            chunk_index=0,
            quote="coolant flow lowers peak cell temperature",
        )
    ]
    with pytest.raises(ValidationError):
        LocalHypothesis(
            statement="No plan.",
            mechanism_chain=["Coolant Flow", "Thermal Runaway"],
            rationale="Missing plan.",
            confidence=0.5,
            evidence=evidence,
        )
    structured = LocalHypothesis(
        statement="Structured plan only.",
        mechanism_chain=["Coolant Flow", "Thermal Runaway"],
        rationale="Structured plan.",
        confidence=0.5,
        structured_plan=_structured_plan(),
        evidence=evidence,
    )
    assert structured.validation_plan == []
    assert structured.structured_plan is not None
    legacy = LocalHypothesis(
        statement="Legacy plan.",
        mechanism_chain=["Coolant Flow", "Thermal Runaway"],
        rationale="Legacy plan.",
        confidence=0.5,
        validation_plan=["Run a test."],
        evidence=evidence,
    )
    assert legacy.structured_plan is None


def test_verify_synthesis_draft_verifies_structured_plans() -> None:
    profile = get_domain_profile("engineering")
    chunk_texts = {
        (1, 0): "Coolant flow lowers peak cell temperature.",
        (2, 0): "Lower peak temperature prevents thermal runaway.",
    }
    known = {"coolant flow", "peak cell temperature", "thermal runaway"}
    evidence = [
        LocalEvidenceReference(
            document_id=1,
            chunk_index=0,
            quote="coolant flow lowers peak cell temperature",
        )
    ]
    valid = LocalHypothesis(
        statement="Coolant flow may prevent thermal runaway via lower peak temperature.",
        mechanism_chain=["Coolant Flow", "Peak Cell Temperature", "Thermal Runaway"],
        rationale="Two reports connect the mechanism.",
        confidence=0.8,
        structured_plan=_structured_plan(),
        evidence=evidence,
    )
    invalid = LocalHypothesis(
        statement="Invalid structured plan.",
        mechanism_chain=["Coolant Flow", "Thermal Runaway"],
        rationale="Bad plan.",
        confidence=0.5,
        structured_plan=_structured_plan(linked_steps=[9]),
        evidence=evidence,
    )
    draft = LocalDiscoveryDraft(
        summary="Grounded summary.",
        hypotheses=[valid, invalid],
    )

    verified, warnings = verify_synthesis_draft(
        draft,
        chunk_texts=chunk_texts,
        known_concepts=known,
        profile=profile,
        max_hypotheses=5,
    )

    assert len(verified) == 1
    assert verified[0].structured_plan == valid.structured_plan
    assert verified[0].validation_plan
    assert verified[0].validation_plan[0].startswith("Objective:")
    assert any(
        warning.startswith("invalid_validation_plan:hypothesis=1:invalid_linked_step")
        for warning in warnings
    )

    ungrounded = LocalHypothesis(
        statement="Ungrounded plan evidence.",
        mechanism_chain=["Coolant Flow", "Thermal Runaway"],
        rationale="Bad quote.",
        confidence=0.5,
        structured_plan=_structured_plan(quote="fabricated quote"),
        evidence=evidence,
    )
    with pytest.raises(LocalDiscoveryError):
        verify_synthesis_draft(
            LocalDiscoveryDraft(summary="Only invalid.", hypotheses=[ungrounded]),
            chunk_texts=chunk_texts,
            known_concepts=known,
            profile=profile,
            max_hypotheses=5,
        )


def test_synthesis_messages_include_structured_plan_instructions() -> None:
    profile = get_domain_profile("engineering")
    messages = synthesis_messages(
        "How does coolant flow prevent thermal runaway?",
        profile=profile,
        documents=[
            LocalSourceDocument(
                document_id=1,
                title="Battery",
                chunks=[_chunk(0, "Coolant flow prevents thermal runaway.")],
            )
        ],
        relevant_concepts=["Coolant Flow", "Thermal Runaway"],
        bridges=[],
        claims=[],
        evidence_chunks=[],
        max_chars=500,
        max_hypotheses=2,
    )
    system = messages[0]["content"]
    assert "structured_plan" in system
    assert "experimental_design (Experimental Design)" in system
    assert "falsification_criteria (Falsification Criteria)" in system
    assert "linked_steps" in system


def test_render_local_report_markdown_includes_structured_plan() -> None:
    report = LocalDiscoveryReport(
        run_id="run-structured",
        query="Can coolant flow prevent thermal runaway?",
        domain_profile="engineering",
        document_ids=[1],
        generated_at="2026-12-26T00:00:00+00:00",
        summary="Structured plan report.",
        hypotheses=[
            LocalHypothesis(
                statement="Coolant flow may prevent thermal runaway.",
                mechanism_chain=["Coolant Flow", "Thermal Runaway"],
                rationale="Grounded in one report.",
                confidence=0.8,
                structured_plan=_structured_plan(),
                evidence=[
                    LocalEvidenceReference(
                        document_id=1,
                        chunk_index=0,
                        quote="coolant flow lowers peak cell temperature",
                    )
                ],
            )
        ],
        graph=LocalGraphSummary(
            document_count=1,
            concept_count=2,
            claim_count=1,
            graph_nodes=3,
            graph_edges=2,
        ),
    )

    markdown = render_local_report_markdown(report)

    assert "- Objective: Validate the proposed coolant mechanism." in markdown
    assert "#### Experimental Design" in markdown
    assert "**Experimental Design test**: Measure the predicted effect" in markdown
    assert "(steps: 1, 2)" in markdown
    assert 'Document 1, chunk 0: "coolant flow lowers peak cell temperature"' in markdown
