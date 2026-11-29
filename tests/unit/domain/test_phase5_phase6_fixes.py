from __future__ import annotations

from pathlib import Path

import pytest

from offline_rag.application.ports import VectorIndexPort
from offline_rag.application.services import (
    DeduplicationPolicy,
    DocumentIngestionService,
    HierarchyApplicationService,
    KnowledgeApplicationService,
    KnowledgeDeduplicationService,
    TransferApplicationService,
)
from offline_rag.domain.knowledge import (
    ChunkingPolicy,
    DocumentFormat,
    KnowledgeChunk,
    KnowledgeItem,
    MetadataRecord,
    SourceReference,
)
from offline_rag.domain.organization import BoundaryType, Node
from offline_rag.domain.rag import RAGContextPackage, RetrievalQuery, RetrievedChunk
from offline_rag.domain.shared.errors import DomainValidationError
from offline_rag.domain.shared.value_objects import (
    KnowledgeScope,
    LayerIndex,
    NodeIdentifier,
    SimilarityScore,
    VersionTag,
    compute_persian_token_similarity,
)
from offline_rag.infrastructure import (
    DeterministicMockEmbeddingAdapter,
    FixtureConfigLoader,
    InMemoryVectorIndex,
)

FIXTURES_DIR = Path(__file__).resolve().parents[3] / "data" / "fixtures"
SAMPLES_DIR = Path(__file__).resolve().parents[3] / "data" / "sample-documents"


class _CountingEmbeddingAdapter(DeterministicMockEmbeddingAdapter):
    def __init__(self, dimension: int = 64) -> None:
        super().__init__(dimension=dimension)
        self.embed_batch_calls: list[list[str]] = []
        self.embed_text_calls: list[str] = []

    def embed_batch(self, texts):
        self.embed_batch_calls.append(list(texts))
        return super().embed_batch(texts)

    def embed_text(self, text: str) -> tuple[float, ...]:
        self.embed_text_calls.append(text)
        return super().embed_text(text)


def test_compute_persian_token_similarity_normalizes_arabic_and_zwnj() -> None:
    a = "سيستم مديريت دانش شركت"
    b = "سیستم مدیریت دانش شرکت"
    assert compute_persian_token_similarity(a, b) == 1.0
    assert compute_persian_token_similarity("هسته RAG آفلاین", "پاسخ شبکه") == 0.0
    assert compute_persian_token_similarity("", "متن") == 0.0


def test_knowledge_item_from_generated_answer_splits_long_text_by_policy() -> None:
    node_id = NodeIdentifier("N-200")
    long_sentence = "این یک گزاره تحلیلی معتبر درباره معماری سلسله‌مراتبی دانش سازمانی است."
    long_text = " ".join([long_sentence] * 12)
    policy = ChunkingPolicy(max_chunk_chars=220, chunk_overlap_chars=30)

    item = KnowledgeItem.from_generated_answer(
        item_id="ANS-LONG",
        title="خلاصه تحلیلی طولانی",
        answer_text=long_text,
        owner_node_id=node_id,
        domain="معماری سازمانی",
        source_citations=("DOC-1@v1:c0", "DOC-2@v1:c1"),
        confidentiality="internal",
        document_type="transfer_package_summary",
        tags=("derived", "summary"),
        chunking_policy=policy,
    )
    assert item.item_id == "ANS-LONG"
    assert item.document_format == DocumentFormat.STRUCTURED_MODEL
    assert item.metadata.document_type == "transfer_package_summary"
    assert item.metadata.tags == ("derived", "summary")
    assert len(item.active_chunks) > 1
    assert all(len(c.text) <= 220 for c in item.active_chunks)


def test_deduplication_reuses_cached_vectors_and_rejects_dimension_mismatch() -> None:
    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    embedding = _CountingEmbeddingAdapter(dimension=64)
    vector_index: VectorIndexPort = InMemoryVectorIndex()

    v1 = VersionTag.initial()
    node_id = NodeIdentifier("N-200")
    meta = MetadataRecord(
        domain="دانش",
        node_id=node_id,
        document_type="report",
        initial_version_tag=v1,
        active_version_tag=v1,
    )
    existing_chunk = KnowledgeChunk(
        chunk_id="DOC-EX:v1:chk-0000",
        source_item_id="DOC-EX",
        version_tag=v1,
        sequence_index=0,
        text="گزارش فنی معماری بازیابی برداری و نرمال‌سازی متون فارسی",
        inherited_metadata=meta,
        source_reference=SourceReference("DOC-EX", "v1", DocumentFormat.DOCX),
    )
    existing_item = KnowledgeItem(
        item_id="DOC-EX",
        title="موجود",
        scope=KnowledgeScope(owner_node_id=node_id),
        metadata=meta,
        initial_content_hash="hash-ex",
        initial_chunks=[existing_chunk],
    )
    with uow:
        uow.knowledge.save(existing_item)
        uow.commit()
    vector_index.index_chunk(existing_chunk, super(_CountingEmbeddingAdapter, embedding).embed_text(existing_chunk.text))

    dedup = KnowledgeDeduplicationService(
        uow=uow,
        embedding_port=embedding,
        policy=DeduplicationPolicy(near_duplicate_threshold=0.90, overlap_threshold=0.50),
        vector_index=vector_index,
    )
    cand_chunk = KnowledgeChunk(
        chunk_id="DOC-NEW:v1:chk-0000",
        source_item_id="DOC-NEW",
        version_tag=v1,
        sequence_index=0,
        text="گزارش فنی معماری بازیابی برداری و تحلیل متون فارسی",
        inherited_metadata=meta,
        source_reference=SourceReference("DOC-NEW", "v1", DocumentFormat.DOCX),
    )
    precomputed = [super(_CountingEmbeddingAdapter, embedding).embed_text(cand_chunk.text)]
    result = dedup.detect_for_chunks(
        node_id=node_id,
        candidate_chunks=[cand_chunk],
        content_hash="hash-new",
        candidate_vectors=precomputed,
    )
    assert result.has_any_duplicate
    assert len(embedding.embed_batch_calls) == 0

    with pytest.raises(DomainValidationError):
        dedup.detect_for_chunks(
            node_id=node_id,
            candidate_chunks=[cand_chunk],
            content_hash="hash-mismatch",
            candidate_vectors=[(1.0, 0.0, 0.0)],
        )


def test_document_ingestion_embeds_candidate_chunks_only_once() -> None:
    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    embedding = _CountingEmbeddingAdapter(dimension=64)
    vector_index = InMemoryVectorIndex()
    dedup = KnowledgeDeduplicationService(
        uow=uow,
        embedding_port=embedding,
        vector_index=vector_index,
    )
    ingestion = DocumentIngestionService(
        uow=uow,
        vector_index=vector_index,
        embedding_port=embedding,
        deduplication_service=dedup,
    )
    v1 = VersionTag.initial()
    node_id = NodeIdentifier("N-200")
    meta = MetadataRecord(
        domain="سیاست",
        node_id=node_id,
        document_type="pdf",
        initial_version_tag=v1,
        active_version_tag=v1,
    )
    sample_pdf = SAMPLES_DIR / "pdf" / "versioning-and-confidentiality-policy.pdf"
    res = ingestion.ingest_file(
        file_path=sample_pdf,
        owner_node_id=node_id,
        metadata=meta,
        document_id="POL-ONCE",
        deduplication_policy="warn",
    )
    assert len(res.chunks) >= 1
    assert len(embedding.embed_batch_calls) == 1
    assert len(embedding.embed_text_calls) == len(res.chunks)
    assert len(vector_index.get_item_vectors("POL-ONCE")) == len(res.chunks)


def test_hierarchy_layer4_ceiling_and_in_memory_lexical_search() -> None:
    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    hierarchy = HierarchyApplicationService(uow)
    hierarchy.register_node(
        Node(
            node_id=NodeIdentifier("N-401"),
            name="آرشیو محرمانه",
            layer_index=LayerIndex(4),
            parent_node_id=NodeIdentifier("N-200"),
            activity_domain="آرشیو خاص",
            boundary_type=BoundaryType.KNOWLEDGE_SOURCE,
            confidentiality="confidential",
            transfer=None,
        )
    )
    readable = hierarchy.resolve_readable_knowledge_node_ids(NodeIdentifier("N-200"))
    assert NodeIdentifier("N-200") in readable
    assert NodeIdentifier("N-400") in readable
    assert NodeIdentifier("N-401") not in readable
    assert NodeIdentifier("N-300") not in readable

    v1 = VersionTag.initial()
    meta_400 = MetadataRecord(
        domain="آرشیو",
        node_id=NodeIdentifier("N-400"),
        document_type="pdf",
        confidentiality="internal",
        initial_version_tag=v1,
        active_version_tag=v1,
    )
    chunk_400 = KnowledgeChunk(
        chunk_id="DOC-400:v1:chk-0000",
        source_item_id="DOC-400",
        version_tag=v1,
        sequence_index=0,
        text="سند آرشیو دانش داخلی لایه چهار برای N-300",
        inherited_metadata=meta_400,
        source_reference=SourceReference("DOC-400", "v1", DocumentFormat.PDF, page_number=1),
    )

    vector_index = InMemoryVectorIndex()
    emb = DeterministicMockEmbeddingAdapter(dimension=64)
    vector_index.index_chunk(chunk_400, emb.embed_text(chunk_400.text))

    query = RetrievalQuery(
        raw_text="آرشیو دانش N-300",
        requesting_node_id=NodeIdentifier("N-200"),
        top_k=5,
        max_confidentiality="internal",
    )
    lex_hits = vector_index.lexical_search(query, allowed_node_ids=readable)
    assert len(lex_hits) == 1
    assert lex_hits[0].chunk.chunk_id == "DOC-400:v1:chk-0000"

    with pytest.raises(DomainValidationError):
        vector_index.search(query, (1.0, 0.0), allowed_node_ids=readable)

    pkg = RAGContextPackage(
        query=query,
        retrieved_chunks=(RetrievedChunk(chunk=chunk_400, similarity=SimilarityScore(0.9)),),
        allowed_node_ids=readable,
    )
    assert pkg.source_references == ("DOC-400@v1#p1:c0",)


def test_update_knowledge_item_preserves_previous_vectors_if_embedding_fails() -> None:
    class _FailingOnSecondBatchEmbedding(DeterministicMockEmbeddingAdapter):
        def __init__(self) -> None:
            super().__init__(dimension=32)
            self.calls = 0

        def embed_batch(self, texts):
            self.calls += 1
            if self.calls >= 2:
                raise RuntimeError("embedding runtime unavailable")
            return super().embed_batch(texts)

    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    emb = _FailingOnSecondBatchEmbedding()
    vec_index = InMemoryVectorIndex()
    svc = KnowledgeApplicationService(uow=uow, vector_index=vec_index, embedding_port=emb)

    v1 = VersionTag.initial()
    node_id = NodeIdentifier("N-200")
    meta = MetadataRecord(
        domain="دانش",
        node_id=node_id,
        document_type="report",
        initial_version_tag=v1,
        active_version_tag=v1,
    )
    chk_v1 = KnowledgeChunk(
        chunk_id="DOC-SAFE:v1:chk-0000",
        source_item_id="DOC-SAFE",
        version_tag=v1,
        sequence_index=0,
        text="نسخه اول پایدار",
        inherited_metadata=meta,
        source_reference=SourceReference("DOC-SAFE", "v1", DocumentFormat.DOCX),
    )
    item = KnowledgeItem(
        item_id="DOC-SAFE",
        title="سند امن",
        scope=KnowledgeScope(owner_node_id=node_id),
        metadata=meta,
        initial_content_hash="h1",
        initial_chunks=[chk_v1],
    )
    svc.register_knowledge_item(item)
    v2 = v1.next_version()
    chk_v2 = chk_v1.with_version(v2, text="نسخه دوم با خطای امبدینگ")
    with pytest.raises(RuntimeError, match="embedding runtime unavailable"):
        svc.update_knowledge_item(
            item_id="DOC-SAFE",
            content_hash="h2",
            change_reason="update",
            chunks=[chk_v2],
        )
    assert "DOC-SAFE:v1:chk-0000" in vec_index.get_item_vectors("DOC-SAFE")


def test_accepted_transfer_package_registers_derived_knowledge_for_parent_node() -> None:
    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    vec_index = InMemoryVectorIndex()
    emb = DeterministicMockEmbeddingAdapter(dimension=64)
    transfer_svc = TransferApplicationService(
        uow=uow,
        vector_index=vec_index,
        embedding_port=emb,
    )
    rule = uow.layers.get_transfer_rule(LayerIndex(1))
    assert rule is not None
    payload = {field: f"مقدار معتبر برای {field}" for field in rule.required_fields}

    pkg = transfer_svc.prepare_and_judge_package(
        package_id="PKG-N200-P1",
        source_node_id=NodeIdentifier("N-200"),
        reporting_phase="phase-8",
        payload_sections=payload,
        source_references=("DOC-200@v1:c0",),
        criterion_scores={
            "source_faithfulness": 5.0,
            "completeness": 4.0,
            "detail_level_fit": 3.0,
            "uncertainty_handling": 3.0,
            "clarity_and_structure": 2.0,
            "source_citability": 2.0,
            "no_unsupported_claims": 1.0,
        },
        judge_explanation="امتیاز کامل داور",
    )
    assert pkg.is_accepted
    parent_items = uow.knowledge.list_by_node(NodeIdentifier("N-100"))
    assert any(i.metadata.document_type == "transfer_package_summary" for i in parent_items)

    q = RetrievalQuery(
        raw_text="مقدار معتبر",
        requesting_node_id=NodeIdentifier("N-100"),
        top_k=3,
        max_confidentiality="internal",
    )
    hits = vec_index.search(q, emb.embed_text(q.normalized_text))
    assert len(hits) >= 1
