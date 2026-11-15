"""Unit tests for Phase 5: versioning, exact/near-duplicate, and overlap detection."""

from __future__ import annotations

from pathlib import Path

import pytest

from offline_rag.application.services.knowledge_deduplication_service import (
    DeduplicationPolicy,
    KnowledgeDeduplicationService,
)
from offline_rag.domain.knowledge import (
    KnowledgeChunk,
    KnowledgeItem,
    KnowledgeScope,
    KnowledgeVersion,
)
from offline_rag.domain.knowledge.deduplication import (
    DuplicateDetectionResult,
    DuplicateKind,
    DuplicateMatch,
    ExactDuplicateDetector,
)
from offline_rag.domain.shared import (
    MetadataRecord,
    NodeIdentifier,
    SimilarityScore,
    VersionTag,
)
from offline_rag.infrastructure import (
    DeterministicMockEmbeddingAdapter,
    FixtureConfigLoader,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "data" / "fixtures"


def _meta(node: str = "N-300", v: str = "v1") -> MetadataRecord:
    return MetadataRecord(
        domain="فنی",
        node_id=NodeIdentifier(node),
        document_type="report",
        initial_version_id=v,
        active_version_id=v,
    )


def _make_chunk(
    chunk_id: str,
    item_id: str,
    text: str,
    version_tag: VersionTag | None = None,
    node: str = "N-300",
) -> KnowledgeChunk:
    v = version_tag or VersionTag.initial()
    return KnowledgeChunk(
        chunk_id=chunk_id,
        source_item_id=item_id,
        version_tag=v,
        sequence_index=0,
        text=text,
        inherited_metadata=_meta(node=node, v=v.tag),
    )


def _require_version(item: KnowledgeItem, tag: str) -> KnowledgeVersion:
    """Type-safe accessor: fail loudly if a version is unexpectedly missing."""
    v = item.get_version(tag)
    assert v is not None, f"version '{tag}' not found on {item.item_id}"
    return v


def test_duplicate_detection_result_rejects_empty_hash() -> None:
    with pytest.raises(Exception):
        DuplicateDetectionResult(query_content_hash="", is_exact_duplicate=False)


def test_duplicate_match_requires_valid_kind_and_similarity() -> None:
    with pytest.raises(Exception):
        DuplicateMatch(
            kind="exact",  # type: ignore[arg-type]
            existing_item_id="DOC-1",
            existing_version_id="v1",
            similarity=SimilarityScore(0.95),
        )

    with pytest.raises(Exception):
        DuplicateMatch(
            kind=DuplicateKind.NEAR,
            existing_item_id="",
            existing_version_id="v1",
            similarity=SimilarityScore(0.95),
        )


def test_exact_duplicate_is_detected_by_content_hash() -> None:
    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    node = NodeIdentifier("N-300")

    existing = KnowledgeItem(
        item_id="DOC-A",
        title="سند الف",
        scope=KnowledgeScope(owner_node_id=node),
        metadata=_meta(),
        initial_content_hash="HASH-SAME",
        initial_chunks=(_make_chunk("C-A1", "DOC-A", "محتوای یکسان برای تست تکرار."),),
    )
    uow.knowledge.save(existing)

    detector = ExactDuplicateDetector(uow.knowledge)
    result = detector.detect(content_hash="HASH-SAME")
    assert result.is_exact_duplicate is True
    assert result.exact_matches == ("DOC-A",)
    assert result.has_any_duplicate is True


def test_exact_duplicate_detector_can_exclude_self_on_update() -> None:
    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    node = NodeIdentifier("N-300")

    item = KnowledgeItem(
        item_id="DOC-SELF",
        title="سند خود",
        scope=KnowledgeScope(owner_node_id=node),
        metadata=_meta(),
        initial_content_hash="HASH-SELF",
        initial_chunks=(_make_chunk("C-S1", "DOC-SELF", "محتوای خودی."),),
    )
    uow.knowledge.save(item)

    detector = ExactDuplicateDetector(uow.knowledge)
    same = detector.detect(content_hash="HASH-SELF", exclude_item_id="DOC-SELF")
    assert same.is_exact_duplicate is False
    assert same.exact_matches == ()


def test_near_duplicate_detected_by_embedding_similarity() -> None:
    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    emb = DeterministicMockEmbeddingAdapter(dimension=64)
    node = NodeIdentifier("N-300")

    existing_chunk = _make_chunk(
        "C-EX",
        "DOC-EX",
        "هسته RAG سلسله‌مراتبی آفلاین برای مدیریت دانش سازمانی و انتقال دانش",
    )
    uow.knowledge.save(
        KnowledgeItem(
            item_id="DOC-EX",
            title="سند موجود",
            scope=KnowledgeScope(owner_node_id=node),
            metadata=_meta(),
            initial_content_hash="H1",
            initial_chunks=(existing_chunk,),
        )
    )

    svc = KnowledgeDeduplicationService(
        uow,
        emb,
        policy=DeduplicationPolicy(
            near_duplicate_threshold=0.60, overlap_threshold=0.30
        ),
    )

    candidate = _make_chunk(
        "C-NEW",
        "DOC-NEW",
        "هسته RAG سلسله‌مراتبی آفلاین برای مدیریت دانش سازمانی و انتقال دانش مدیریتی",
    )
    result = svc.detect_for_chunks(
        node_id=node,
        candidate_chunks=(candidate,),
        content_hash="H-NEW",
    )
    assert result.is_exact_duplicate is False
    assert result.has_any_duplicate is True
    assert result.near_duplicate_matches[0].existing_item_id == "DOC-EX"
    assert result.near_duplicate_matches[0].kind == DuplicateKind.NEAR


def test_overlap_detected_when_below_near_threshold() -> None:
    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    emb = DeterministicMockEmbeddingAdapter(dimension=64)
    node = NodeIdentifier("N-300")

    uow.knowledge.save(
        KnowledgeItem(
            item_id="DOC-A",
            title="سند الف",
            scope=KnowledgeScope(owner_node_id=node),
            metadata=_meta(),
            initial_content_hash="H1",
            initial_chunks=(
                _make_chunk("C-A1", "DOC-A", "معماری دامنه‌محور و مدیریت دانش سازمانی آفلاین"),
            ),
        )
    )

    svc = KnowledgeDeduplicationService(
        uow,
        emb,
        policy=DeduplicationPolicy(
            near_duplicate_threshold=0.99, overlap_threshold=0.20
        ),
    )
    candidate = _make_chunk(
        "C-N1", "DOC-N", "معماری دامنه‌محور و مدیریت دانش سازمانی آفلاین و امنیت"
    )
    result = svc.detect_for_chunks(
        node_id=node, candidate_chunks=(candidate,), content_hash="H-N"
    )
    assert result.has_any_duplicate is True
    assert len(result.overlap_matches) >= 1
    assert result.overlap_matches[0].existing_item_id == "DOC-A"


def test_deduplication_ignores_self_when_updating() -> None:
    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    emb = DeterministicMockEmbeddingAdapter(dimension=64)
    node = NodeIdentifier("N-300")

    uow.knowledge.save(
        KnowledgeItem(
            item_id="DOC-SELF",
            title="سند خود",
            scope=KnowledgeScope(owner_node_id=node),
            metadata=_meta(),
            initial_content_hash="H1",
            initial_chunks=(_make_chunk("C-S1", "DOC-SELF", "متن خودی برای به‌روزرسانی"),),
        )
    )

    svc = KnowledgeDeduplicationService(
        uow, emb, policy=DeduplicationPolicy(near_duplicate_threshold=0.60, overlap_threshold=0.20)
    )
    candidate = _make_chunk(
        "C-S1b", "DOC-SELF", "متن خودی برای به‌روزرسانی", VersionTag(2, "v2")
    )
    result = svc.detect_for_chunks(
        node_id=node,
        candidate_chunks=(candidate,),
        content_hash="H2",
        exclude_item_id="DOC-SELF",
    )
    assert result.is_exact_duplicate is False
    assert all(m.existing_item_id != "DOC-SELF" for m in result.near_duplicate_matches)
    assert all(m.existing_item_id != "DOC-SELF" for m in result.overlap_matches)


def test_add_version_preserves_history_and_switches_active() -> None:
    node = NodeIdentifier("N-300")
    v1 = VersionTag.initial()
    item = KnowledgeItem(
        item_id="DOC-V",
        title="سند نسخه‌دار",
        scope=KnowledgeScope(owner_node_id=node),
        metadata=_meta(),
        initial_content_hash="H1",
        initial_chunks=(
            KnowledgeChunk(
                chunk_id="C-V1",
                source_item_id="DOC-V",
                version_tag=v1,
                sequence_index=0,
                text="متن نسخه اول.",
                inherited_metadata=_meta(v="v1"),
            ),
        ),
    )

    v2 = item.add_version(content_hash="H2", change_reason="به‌روزرسانی محتوا")
    assert v2.version_tag.tag == "v2"
    assert len(item.versions) == 2

    old_v1 = _require_version(item, "v1")
    assert old_v1.is_active is False
    assert old_v1.version_tag.tag == "v1"

    assert item.active_version.version_tag.tag == "v2"
    assert item.metadata.active_version_tag == VersionTag(2, "v2")
    assert item.metadata.initial_version_tag == VersionTag(1, "v1")


def test_multi_chunk_consolidation_and_no_dual_near_overlap_listing() -> None:
    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    emb = DeterministicMockEmbeddingAdapter(dimension=64)
    node = NodeIdentifier("N-300")

    c1 = _make_chunk("C-M1", "DOC-MULTI", "معماری هسته RAG سلسله‌مراتبی آفلاین و مدیریت دانش")
    c2 = KnowledgeChunk(
        chunk_id="C-M2",
        source_item_id="DOC-MULTI",
        version_tag=VersionTag.initial(),
        sequence_index=1,
        text="معماری هسته RAG سلسله‌مراتبی آفلاین و کنترل نسخه",
        inherited_metadata=_meta(),
    )
    uow.knowledge.save(
        KnowledgeItem(
            item_id="DOC-MULTI",
            title="سند چندقطعه",
            scope=KnowledgeScope(owner_node_id=node),
            metadata=_meta(),
            initial_content_hash="H-MULTI",
            initial_chunks=(c1, c2),
        )
    )

    svc = KnowledgeDeduplicationService(
        uow,
        emb,
        policy=DeduplicationPolicy(near_duplicate_threshold=0.65, overlap_threshold=0.25),
    )
    cand = _make_chunk("C-CAND", "DOC-CAND", "معماری هسته RAG سلسله‌مراتبی آفلاین و مدیریت دانش")
    res = svc.detect_for_chunks(node_id=node, candidate_chunks=(cand,), content_hash="H-CAND")

    assert len(res.near_duplicate_matches) == 1
    assert res.overlap_matches == ()
    assert res.near_duplicate_matches[0].existing_item_id == "DOC-MULTI"
    assert set(res.near_duplicate_matches[0].matched_chunk_ids) == {"C-M1", "C-M2"}


def test_duplicate_detection_flags_metadata_divergence_and_persian_normalization() -> None:
    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    emb = DeterministicMockEmbeddingAdapter(dimension=64)
    node = NodeIdentifier("N-300")

    meta_a = MetadataRecord(
        domain="فنی",
        node_id=node,
        document_type="technical_report",
        confidentiality="internal",
        initial_version_id="v1",
        active_version_id="v1",
        project_id="PRJ-1",
    )
    meta_b = MetadataRecord(
        domain="مدیریتی",
        node_id=node,
        document_type="policy",
        confidentiality="restricted",
        initial_version_id="v1",
        active_version_id="v1",
        project_id="PRJ-2",
    )

    # Existing uses Arabic Yeh/Kaf ("ي" / "ك") and ZWNJ
    c_existing = KnowledgeChunk(
        chunk_id="C-AR",
        source_item_id="DOC-AR",
        version_tag=VersionTag.initial(),
        sequence_index=0,
        text="سيستم مديريت دانش سازمان‌هاي آفلاين",
        inherited_metadata=meta_a,
    )
    uow.knowledge.save(
        KnowledgeItem(
            item_id="DOC-AR",
            title="سند اول",
            scope=KnowledgeScope(owner_node_id=node, confidentiality="internal"),
            metadata=meta_a,
            initial_content_hash="H-AR",
            initial_chunks=(c_existing,),
        )
    )

    # Candidate uses standard Persian Yeh/Kaf ("ی" / "ک") and regular space, with different metadata
    c_cand = KnowledgeChunk(
        chunk_id="C-FA",
        source_item_id="DOC-FA",
        version_tag=VersionTag.initial(),
        sequence_index=0,
        text="سیستم مدیریت دانش سازمان های آفلاین",
        inherited_metadata=meta_b,
    )
    svc = KnowledgeDeduplicationService(uow, emb)
    res = svc.detect_for_chunks(
        node_id=node,
        candidate_chunks=(c_cand,),
        content_hash="H-FA-DIFFERENT-BYTES",
        candidate_metadata=meta_b,
    )
    assert res.is_exact_duplicate is True
    assert res.exact_matches == ("DOC-AR",)
    assert res.has_metadata_divergence is True
    assert "domain" in res.exact_match_details[0].differing_metadata_fields
    assert "document_type" in res.exact_match_details[0].differing_metadata_fields


def test_knowledge_application_service_version_update_reindexes_only_active_chunks() -> None:
    from offline_rag.application import KnowledgeApplicationService
    from offline_rag.domain.shared import RetrievalQuery
    from offline_rag.infrastructure import InMemoryVectorIndex

    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    vec_index = InMemoryVectorIndex()
    emb = DeterministicMockEmbeddingAdapter(dimension=64)
    app_svc = KnowledgeApplicationService(uow=uow, vector_index=vec_index, embedding_port=emb)

    node = NodeIdentifier("N-300")
    v1 = VersionTag.initial()
    c_v1 = _make_chunk("C-V1", "DOC-IDX", "محتوای قدیمی نسخه اول در مورد شبکه", v1, "N-300")
    item = KnowledgeItem(
        item_id="DOC-IDX",
        title="سند نمایه‌سازی",
        scope=KnowledgeScope(owner_node_id=node),
        metadata=_meta("N-300", "v1"),
        initial_content_hash="H-V1",
        initial_chunks=(c_v1,),
    )
    app_svc.register_knowledge_item(item)

    # Update to v2 with updated chunk and metadata
    v2_chunk = c_v1.with_version(
        VersionTag(2, "v2"),
        text="محتوای جدید نسخه دوم در مورد داوری هوشمند",
    )
    updated_meta = MetadataRecord(
        domain="هوش مصنوعی",
        node_id=node,
        document_type="technical_spec",
        initial_version_id="v1",
        active_version_id="v1",
    )
    updated_item = app_svc.update_knowledge_item(
        item_id="DOC-IDX",
        content_hash="H-V2",
        change_reason="ارتقا به نسخه دوم",
        chunks=(v2_chunk,),
        updated_metadata=updated_meta,
    )

    assert updated_item.active_version.version_tag.tag == "v2"
    assert updated_item.metadata.domain == "هوش مصنوعی"
    assert updated_item.metadata.initial_version_id == "v1"
    assert len(uow.knowledge.list_active_chunks_by_node(node)) == 1
    assert uow.knowledge.list_active_chunks_by_node(node)[0].version_tag.tag == "v2"

    # Vector index must only return v2 chunk, never deactivated v1 chunk
    q = RetrievalQuery(raw_text="داوری هوشمند", requesting_node_id=node)
    hits = vec_index.search(q, emb.embed_text(q.normalized_text))
    assert len(hits) == 1
    assert hits[0].chunk.version_tag.tag == "v2"