from __future__ import annotations

import json
from pathlib import Path

import pytest

from offline_rag.application.services import (
    DocumentIngestionService,
    IssueApplicationService,
    RAGApplicationService,
    TransferApplicationService,
)
from offline_rag.domain.knowledge import MetadataRecord
from offline_rag.domain.rag import RetrievalQuery
from offline_rag.domain.shared.errors import DomainValidationError, InvariantViolationError
from offline_rag.domain.shared.value_objects import (
    LayerIndex,
    NodeIdentifier,
    SimilarityScore,
    VersionTag,
)
from offline_rag.infrastructure import (
    DeterministicMockEmbeddingAdapter,
    DeterministicMockLLMAdapter,
    FixtureConfigLoader,
    InMemoryModelRuntime,
    LocalModelRuntimeAdapter,
    LocalhostOpenAICompatEmbeddingAdapter,
    LocalhostOpenAICompatLLMAdapter,
)

FIXTURES_DIR = Path(__file__).resolve().parents[3] / "data" / "fixtures"
SAMPLES_DIR = Path(__file__).resolve().parents[3] / "data" / "sample-documents"


def test_localhost_adapters_reject_non_loopback_urls_and_runtime_modes() -> None:
    for valid_url in (
        "http://localhost:1235/v1",
        "http://127.0.0.1:1235/v1",
        "http://[::1]:1235/v1",
    ):
        llm = LocalhostOpenAICompatLLMAdapter(endpoint_url=valid_url, model_id="diba-base")
        emb = LocalhostOpenAICompatEmbeddingAdapter(endpoint_url=valid_url, model_id="bge-m3")
        assert llm.model_id == "diba-base"
        assert emb.model_id == "bge-m3"

    for forbidden_url in (
        "https://api.openai.com/v1",
        "http://192.168.1.20:1235/v1",
        "http://example.com/v1",
    ):
        with pytest.raises(DomainValidationError):
            LocalhostOpenAICompatLLMAdapter(endpoint_url=forbidden_url, model_id="diba-base")
        with pytest.raises(DomainValidationError):
            LocalhostOpenAICompatEmbeddingAdapter(endpoint_url=forbidden_url, model_id="bge-m3")

    rt_strict = LocalModelRuntimeAdapter(allow_cpu_embedding_coexistence=False)
    rt_strict.load_model("bge-m3")
    rt_strict.load_model("diba-base")
    assert rt_strict.get_loaded_models() == ("diba-base",)

    rt_coexist = LocalModelRuntimeAdapter(
        allow_cpu_embedding_coexistence=True, cpu_embedding_model_ids=("bge-m3",)
    )
    rt_coexist.load_model("bge-m3")
    rt_coexist.load_model("diba-base")
    assert set(rt_coexist.get_loaded_models()) == {"bge-m3", "diba-base"}


def test_rag_service_layer4_access_sequential_vram_audit_and_promotion(tmp_path: Path) -> None:
    db_path = tmp_path / "phase8.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    emb = DeterministicMockEmbeddingAdapter(dimension=64)
    runtime = InMemoryModelRuntime(max_concurrent_models=1)

    try:
        v1 = VersionTag.initial()
        meta_400 = MetadataRecord(
            domain="مخزن دانش",
            node_id=NodeIdentifier("N-400"),
            document_type="pdf",
            confidentiality="internal",
            initial_version_tag=v1,
            active_version_tag=v1,
        )
        ing = DocumentIngestionService(
            uow=uow, vector_index=uow.vector_index, embedding_port=emb
        )
        ing_res = ing.ingest_file(
            file_path=SAMPLES_DIR / "pdf" / "versioning-and-confidentiality-policy.pdf",
            owner_node_id=NodeIdentifier("N-400"),
            metadata=meta_400,
            document_id="POL-400",
        )
        valid_citation = ing_res.chunks[0].citation_reference

        issue_svc = IssueApplicationService(uow=uow, embedding_port=emb)
        issue_svc.create_issue_with_analysis(
            issue_id="ISS-200-POL",
            node_id=NodeIdentifier("N-200"),
            title="سیاست نسخه‌بندی و محرمانگی دانش",
            description="بررسی الزامات نسخه‌بندی اسناد آرشیو لایه چهار",
            metadata=MetadataRecord(
                domain="پژوهش نرم‌افزار",
                node_id=NodeIdentifier("N-200"),
                document_type="issue",
                confidentiality="internal",
                initial_version_tag=v1,
                active_version_tag=v1,
            ),
        )

        llm_json = json.dumps(
            {
                "answer": "طبق سیاست نسخه‌بندی، نسخه‌های پیشین حفظ می‌شوند.",
                "source_references": [valid_citation, "FAKE-DOC@v9:c0"],
                "uncertainty_declared": False,
                "uncertainty_reason": "",
            },
            ensure_ascii=False,
        )
        llm = DeterministicMockLLMAdapter(canned_response=llm_json)
        runtime.operations_log.clear()

        rag_svc = RAGApplicationService(
            uow=uow,
            vector_index=uow.vector_index,
            embedding_port=emb,
            llm_port=llm,
            model_runtime=runtime,
        )

        q_n200 = RetrievalQuery(
            raw_text="سیاست نسخه‌بندی و محرمانگی دانش چیست؟",
            requesting_node_id=NodeIdentifier("N-200"),
            top_k=4,
            max_confidentiality="internal",
        )
        resp_200 = rag_svc.answer_query(q_n200)
        assert resp_200.uncertainty_declared is False
        assert resp_200.source_references == (valid_citation,)
        assert "ISS-200-POL" in resp_200.suggested_issue_ids
        assert runtime.operations_log == [
            ("load", "bge-m3"),
            ("unload", "bge-m3"),
            ("load", "diba-base"),
            ("unload", "diba-base"),
        ]
        rag_runs_cnt = uow.connection.execute("SELECT COUNT(*) FROM rag_runs").fetchone()[0]
        assert rag_runs_cnt == 1

        promoted = rag_svc.promote_response_to_knowledge(
            item_id="DERIVED-QA-200",
            title="پاسخ تاییدشده سیاست نسخه‌بندی",
            response=resp_200,
            domain="پژوهش نرم‌افزار",
        )
        assert uow.knowledge.get_by_id(promoted.item_id) is not None

        llm.call_history.clear()
        runtime.operations_log.clear()
        q_n301 = RetrievalQuery(
            raw_text="سیاست نسخه‌بندی و محرمانگی دانش چیست؟",
            requesting_node_id=NodeIdentifier("N-301"),
            top_k=4,
            max_confidentiality="restricted",
            min_similarity=SimilarityScore(0.05),
        )
        resp_301 = rag_svc.answer_query(q_n301)
        assert resp_301.uncertainty_declared is True
        assert resp_301.source_references == ()
        assert len(llm.call_history) == 0
        assert ("load", "diba-base") not in runtime.operations_log

        transfer_svc = TransferApplicationService(
            uow=uow, vector_index=uow.vector_index, embedding_port=emb
        )
        rule_1 = uow.layers.get_transfer_rule(LayerIndex(1))
        assert rule_1 is not None
        payload = {f: f"گزارش تاییدشده کلیدی درباره {f}" for f in rule_1.required_fields}
        transfer_svc.prepare_and_judge_package(
            package_id="PKG-200-TO-100",
            source_node_id=NodeIdentifier("N-200"),
            reporting_phase="phase-8",
            payload_sections=payload,
            source_references=(valid_citation,),
            criterion_scores={
                "source_faithfulness": 5.0,
                "completeness": 4.0,
                "detail_level_fit": 3.0,
                "uncertainty_handling": 3.0,
                "clarity_and_structure": 2.0,
                "source_citability": 2.0,
                "no_unsupported_claims": 1.0,
            },
            judge_explanation="مورد تایید داور",
        )

        parent_items = uow.knowledge.list_by_node(NodeIdentifier("N-100"))
        parent_ref = parent_items[0].active_chunks[0].citation_reference
        llm_parent = DeterministicMockLLMAdapter(
            canned_response=json.dumps(
                {
                    "answer": "بر اساس بسته انتقال تاییدشده N-200 وضعیت مطلوب است.",
                    "source_references": [parent_ref],
                    "uncertainty_declared": False,
                    "uncertainty_reason": "",
                },
                ensure_ascii=False,
            )
        )
        rag_parent = RAGApplicationService(
            uow=uow,
            vector_index=uow.vector_index,
            embedding_port=emb,
            llm_port=llm_parent,
        )
        q_n100 = RetrievalQuery(
            raw_text="گزارش تاییدشده کلیدی وضعیت پروژه چیست؟",
            requesting_node_id=NodeIdentifier("N-100"),
            top_k=3,
            max_confidentiality="internal",
        )
        resp_100 = rag_parent.answer_query(q_n100)
        assert resp_100.uncertainty_declared is False
        assert resp_100.source_references == (parent_ref,)
    finally:
        uow.close()


def test_rag_clamps_query_confidentiality_to_node_ceiling(tmp_path: Path) -> None:
    from offline_rag.domain.knowledge import (
        DocumentFormat,
        KnowledgeChunk,
        KnowledgeItem,
        SourceReference,
    )
    from offline_rag.domain.shared.value_objects import KnowledgeScope

    db_path = tmp_path / "clamp_conf.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    emb = DeterministicMockEmbeddingAdapter(dimension=64)
    try:
        v1 = VersionTag.initial()
        meta_restricted = MetadataRecord(
            domain="پژوهش نرم‌افزار",
            node_id=NodeIdentifier("N-200"),
            document_type="pdf",
            confidentiality="restricted",
            initial_version_tag=v1,
            active_version_tag=v1,
        )
        chk = KnowledgeChunk(
            chunk_id="RESTR-1:v1:chk-0000",
            source_item_id="RESTR-1",
            version_tag=v1,
            sequence_index=0,
            text="گزارش محرمانه محدود برای تست سقف محرمانگی گره",
            inherited_metadata=meta_restricted,
            source_reference=SourceReference("RESTR-1", "v1", DocumentFormat.PDF),
        )
        item = KnowledgeItem(
            item_id="RESTR-1",
            title="سند محدود",
            scope=KnowledgeScope(
                owner_node_id=NodeIdentifier("N-200"),
                confidentiality="restricted",
            ),
            metadata=meta_restricted,
            initial_content_hash="h-restr-1",
            initial_chunks=(chk,),
        )
        with uow:
            uow.knowledge.save(item)
            uow.vector_index.index_chunk(chk, emb.embed_text(chk.text))
            uow.commit()

        llm = DeterministicMockLLMAdapter(canned_response='{"answer":"ok"}')
        rag_svc = RAGApplicationService(
            uow=uow, vector_index=uow.vector_index, embedding_port=emb, llm_port=llm
        )
        # N-200 itself has confidentiality='internal'; querying with 'confidential' must clamp to 'internal'
        q = RetrievalQuery(
            raw_text="گزارش محرمانه محدود چیست؟",
            requesting_node_id=NodeIdentifier("N-200"),
            top_k=3,
            max_confidentiality="confidential",
            min_similarity=SimilarityScore(0.0),
        )
        resp = rag_svc.answer_query(q)
        assert resp.uncertainty_declared is True
        assert resp.source_references == ()
        assert len(llm.call_history) == 0
    finally:
        uow.close()


def test_lexical_search_handles_persian_punctuation_in_query(tmp_path: Path) -> None:
    from offline_rag.domain.knowledge import (
        DocumentFormat,
        KnowledgeChunk,
        KnowledgeItem,
        SourceReference,
    )
    from offline_rag.domain.shared.value_objects import KnowledgeScope

    db_path = tmp_path / "lex_punct.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    emb = DeterministicMockEmbeddingAdapter(dimension=64)
    try:
        v1 = VersionTag.initial()
        meta = MetadataRecord(
            domain="پژوهش نرم‌افزار",
            node_id=NodeIdentifier("N-200"),
            document_type="pdf",
            confidentiality="internal",
            initial_version_tag=v1,
            active_version_tag=v1,
        )
        chk = KnowledgeChunk(
            chunk_id="LEX-1:v1:chk-0000",
            source_item_id="LEX-1",
            version_tag=v1,
            sequence_index=0,
            text="سیاست نسخه‌بندی چیست و چگونه اجرا می‌شود",
            inherited_metadata=meta,
            source_reference=SourceReference("LEX-1", "v1", DocumentFormat.PDF),
        )
        item = KnowledgeItem(
            item_id="LEX-1",
            title="تست نگارش فارسی",
            scope=KnowledgeScope(owner_node_id=NodeIdentifier("N-200"), confidentiality="internal"),
            metadata=meta,
            initial_content_hash="h-lex-1",
            initial_chunks=(chk,),
        )
        with uow:
            uow.knowledge.save(item)
            uow.vector_index.index_chunk(chk, emb.embed_text(chk.text))
            uow.commit()

        q_plain = RetrievalQuery(
            raw_text="سیاست نسخه‌بندی چیست",
            requesting_node_id=NodeIdentifier("N-200"),
        )
        q_punct = RetrievalQuery(
            raw_text="سیاست، نسخه‌بندی چیست؟",
            requesting_node_id=NodeIdentifier("N-200"),
        )
        hits_plain = uow.vector_index.lexical_search(q_plain)
        hits_punct = uow.vector_index.lexical_search(q_punct)
        assert len(hits_plain) == 1 and len(hits_punct) == 1
        assert hits_punct[0].similarity.value == hits_plain[0].similarity.value
    finally:
        uow.close()


def test_rag_records_model_and_prompt_version_and_handles_non_json_and_ungrounded_promotion(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "audit_fallback.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    emb = DeterministicMockEmbeddingAdapter(dimension=64)
    try:
        v1 = VersionTag.initial()
        ing = DocumentIngestionService(
            uow=uow, vector_index=uow.vector_index, embedding_port=emb
        )
        ing.ingest_file(
            file_path=SAMPLES_DIR / "pdf" / "versioning-and-confidentiality-policy.pdf",
            owner_node_id=NodeIdentifier("N-400"),
            metadata=MetadataRecord(
                domain="مخزن دانش",
                node_id=NodeIdentifier("N-400"),
                document_type="pdf",
                confidentiality="internal",
                initial_version_tag=v1,
                active_version_tag=v1,
            ),
            document_id="AUD-400",
        )

        llm_bad = DeterministicMockLLMAdapter(canned_response="این یک پاسخ متنی بدون JSON است.")
        rag_svc = RAGApplicationService(
            uow=uow, vector_index=uow.vector_index, embedding_port=emb, llm_port=llm_bad
        )
        q = RetrievalQuery(
            raw_text="سیاست نسخه‌بندی دانش چیست؟",
            requesting_node_id=NodeIdentifier("N-200"),
            top_k=3,
            max_confidentiality="internal",
        )
        resp = rag_svc.answer_query(q)
        assert resp.uncertainty_declared is True
        assert resp.source_references == ()

        row = uow.connection.execute(
            "SELECT model_id, prompt_id, prompt_version FROM rag_runs LIMIT 1"
        ).fetchone()
        assert row is not None
        assert row["model_id"] == "diba-base"
        assert row["prompt_id"] == "PRM-QA"
        assert row["prompt_version"] == "1.0.0"

        with pytest.raises(InvariantViolationError):
            rag_svc.promote_response_to_knowledge(
                item_id="BAD-PROMOTE",
                title="نباید ثبت شود",
                response=resp,
                domain="مخزن دانش",
            )
    finally:
        uow.close()


def test_localhost_adapters_generate_embed_and_block_302_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeResponse:
        def __init__(self, status_code: int, payload: dict[str, object]) -> None:
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict[str, object]:
            return self._payload

    llm = LocalhostOpenAICompatLLMAdapter(
        endpoint_url="http://127.0.0.1:1235/v1", model_id="diba-base"
    )
    emb = LocalhostOpenAICompatEmbeddingAdapter(
        endpoint_url="http://localhost:1235/v1", model_id="bge-m3"
    )

    monkeypatch.setattr(
        llm._session,
        "post",
        lambda *a, **kw: _FakeResponse(
            200, {"choices": [{"message": {"content": '{"answer": "ok"}'}}]}
        ),
    )
    assert llm.generate("sys", "usr") == '{"answer": "ok"}'

    monkeypatch.setattr(
        emb._session,
        "post",
        lambda *a, **kw: _FakeResponse(
            200,
            {
                "data": [
                    {"index": 1, "embedding": [0.3, 0.4]},
                    {"index": 0, "embedding": [0.1, 0.2]},
                ]
            },
        ),
    )
    assert emb.embed_batch(["a", "b"]) == ((0.1, 0.2), (0.3, 0.4))

    monkeypatch.setattr(llm._session, "post", lambda *a, **kw: _FakeResponse(302, {}))
    with pytest.raises(DomainValidationError, match="redirect"):
        llm.generate("sys", "usr")

    monkeypatch.setattr(emb._session, "post", lambda *a, **kw: _FakeResponse(302, {}))
    with pytest.raises(DomainValidationError, match="redirect"):
        emb.embed_batch(["a"])
