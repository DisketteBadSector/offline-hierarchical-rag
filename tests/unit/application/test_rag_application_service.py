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
from offline_rag.domain.shared.errors import DomainValidationError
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
