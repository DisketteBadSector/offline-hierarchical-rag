from __future__ import annotations

from offline_rag.domain.knowledge import (
    DocumentFormat,
    KnowledgeChunk,
    MetadataRecord,
    SourceReference,
)
from offline_rag.domain.rag import (
    CitationFirewall,
    HybridRanker,
    RAGContextPackage,
    RetrievalQuery,
    RetrievedChunk,
    StructureAwareContextPacker,
)
from offline_rag.domain.shared.value_objects import (
    NodeIdentifier,
    SimilarityScore,
    VersionTag,
)


def _chunk(
    cid: str,
    doc_id: str,
    seq: int,
    text: str,
    node_str: str = "N-200",
    headings: tuple[str, ...] = ("بخش ۱",),
    page: int | None = 1,
) -> KnowledgeChunk:
    v1 = VersionTag.initial()
    meta = MetadataRecord(
        domain="معماری",
        node_id=NodeIdentifier(node_str),
        document_type="pdf",
        initial_version_tag=v1,
        active_version_tag=v1,
    )
    return KnowledgeChunk(
        chunk_id=cid,
        source_item_id=doc_id,
        version_tag=v1,
        sequence_index=seq,
        text=text,
        inherited_metadata=meta,
        source_reference=SourceReference(
            document_id=doc_id,
            version_id="v1",
            file_format=DocumentFormat.PDF,
            page_number=page,
            heading_path=headings,
        ),
    )


def test_hybrid_ranker_pure_rrf_boosts_dual_hits() -> None:
    c1 = _chunk("C-1", "DOC-1", 0, "مدل امبدینگ BGE-M3")
    c2 = _chunk("C-2", "DOC-1", 1, "قاعده R-07 انتقال")
    c3 = _chunk("C-3", "DOC-2", 0, "سقف محرمانگی لایه")

    vec_hits = (
        RetrievedChunk(chunk=c1, similarity=SimilarityScore(0.91)),
        RetrievedChunk(chunk=c2, similarity=SimilarityScore(0.84)),
    )
    lex_hits = (
        RetrievedChunk(chunk=c2, similarity=SimilarityScore(0.88)),
        RetrievedChunk(chunk=c3, similarity=SimilarityScore(0.75)),
    )

    fused = HybridRanker.fuse(vec_hits, lex_hits, top_k=3, rrf_k=60)
    assert [rc.chunk.chunk_id for rc in fused] == ["C-2", "C-1", "C-3"]
    assert fused[0].similarity.value > fused[1].similarity.value > 0.65


def test_structure_aware_context_packer_default_4800_dedup_and_budget() -> None:
    default_packer = StructureAwareContextPacker()
    assert default_packer.max_context_chars == 4800

    q = RetrievalQuery(raw_text="پرسش معماری", requesting_node_id=NodeIdentifier("N-200"))
    c1 = _chunk("C-1", "DOC-1", 0, "الف ب پ ت ث ج چ ح خ د ذ ر ز ژ س ش")
    c1_dup = _chunk("C-1B", "DOC-1", 1, "الف ب پ ت ث ج چ ح خ د ذ ر ز ژ س ش")
    c2 = _chunk("C-2", "DOC-2", 0, "متن بسیار طولانی " * 40)

    small_packer = StructureAwareContextPacker(max_context_chars=180)
    pkg, packed_text = small_packer.pack(
        query=q,
        candidates=(
            RetrievedChunk(c1, SimilarityScore(0.95)),
            RetrievedChunk(c1_dup, SimilarityScore(0.92)),
            RetrievedChunk(c2, SimilarityScore(0.80)),
        ),
    )
    assert len(packed_text) <= 180
    assert "DOC-1@v1#p1§بخش ۱:c0" in pkg.source_references or "DOC-1@v1#p1:c0" in pkg.source_references
    assert len(pkg.retrieved_chunks) == 1


def test_citation_firewall_strips_phantom_ids_and_forces_uncertainty_when_empty() -> None:
    q = RetrievalQuery(raw_text="تست استناد", requesting_node_id=NodeIdentifier("N-200"))
    c1 = _chunk("C-1", "DOC-1", 0, "شواهد معتبر در سند اول")
    pkg = RAGContextPackage(
        query=q,
        retrieved_chunks=(RetrievedChunk(c1, SimilarityScore(0.9)),),
    )
    valid_ref = c1.citation_reference

    resp_partial = CitationFirewall.enforce(
        context_package=pkg,
        answer_text="پاسخ مستند.",
        raw_citations=(valid_ref, "PHANTOM-DOC@v9:c99"),
        uncertainty_declared=False,
        uncertainty_reason=None,
    )
    assert resp_partial.source_references == (valid_ref,)
    assert resp_partial.uncertainty_declared is False

    resp_all_phantom = CitationFirewall.enforce(
        context_package=pkg,
        answer_text="ادعای بدون سند واقعی.",
        raw_citations=("PHANTOM-ONLY@v1:c0",),
        uncertainty_declared=False,
        uncertainty_reason=None,
    )
    assert resp_all_phantom.source_references == ()
    assert resp_all_phantom.uncertainty_declared is True
    assert resp_all_phantom.uncertainty_reason is not None
