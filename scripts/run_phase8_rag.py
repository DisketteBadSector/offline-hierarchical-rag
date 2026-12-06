from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from offline_rag.application.services import (  # noqa: E402
    DocumentIngestionService,
    RAGApplicationService,
    TransferApplicationService,
)
from offline_rag.domain.knowledge import MetadataRecord  # noqa: E402
from offline_rag.domain.model_prompt import ModelRole  # noqa: E402
from offline_rag.domain.rag import RetrievalQuery  # noqa: E402
from offline_rag.domain.shared.value_objects import (  # noqa: E402
    LayerIndex,
    NodeIdentifier,
    SimilarityScore,
    VersionTag,
)
from offline_rag.infrastructure import (  # noqa: E402
    DeterministicMockEmbeddingAdapter,
    DeterministicMockLLMAdapter,
    FixtureConfigLoader,
    InMemoryDocumentStorage,
    InMemoryModelRuntime,
    InMemoryVectorIndex,
    LocalFilesystemDocumentStorage,
    LocalModelRuntimeAdapter,
    LocalhostOpenAICompatEmbeddingAdapter,
    LocalhostOpenAICompatLLMAdapter,
)

DEFAULT_FIXTURES = REPO_ROOT / "data" / "fixtures"
DEFAULT_SAMPLES = REPO_ROOT / "data" / "sample-documents"
DEFAULT_OUT = REPO_ROOT / "temp" / "phase8-report"


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

    parser = argparse.ArgumentParser(description="Phase 8 Offline Hybrid RAG & QA runner.")
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--reset-db", action="store_true")
    parser.add_argument("--in-memory", action="store_true")
    parser.add_argument(
        "--live-local",
        action="store_true",
        help="Use LocalhostOpenAICompatEmbeddingAdapter and LocalhostOpenAICompatLLMAdapter from models.yaml.",
    )
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    db_path = args.db or (args.out / "offline_rag.db")

    if args.in_memory:
        uow: Any = FixtureConfigLoader.bootstrap_in_memory_uow(args.fixtures)
        vec_index: Any = InMemoryVectorIndex()
        storage: Any = InMemoryDocumentStorage()
    else:
        uow = FixtureConfigLoader.bootstrap_sqlite_uow(
            db_path, args.fixtures, reset=args.reset_db or (args.db is None)
        )
        vec_index = uow.vector_index
        storage = LocalFilesystemDocumentStorage(args.out / "vault")

    try:
        if args.live_local:
            emb_spec = uow.models.get_by_role(ModelRole.EMBEDDING)
            llm_spec = uow.models.get_by_role(ModelRole.LLM)
            emb: Any = LocalhostOpenAICompatEmbeddingAdapter(
                endpoint_url=emb_spec.provider_endpoint if emb_spec else "http://localhost:1235/v1",
                model_id=emb_spec.model_id if emb_spec else "bge-m3",
            )
            llm_live: Any = LocalhostOpenAICompatLLMAdapter(
                endpoint_url=llm_spec.provider_endpoint if llm_spec else "http://localhost:1235/v1",
                model_id=llm_spec.model_id if llm_spec else "diba-base",
            )
            runtime: Any = LocalModelRuntimeAdapter(allow_cpu_embedding_coexistence=False)
        else:
            emb = DeterministicMockEmbeddingAdapter(dimension=64)
            llm_live = None
            runtime = InMemoryModelRuntime(max_concurrent_models=1)
        ingestion = DocumentIngestionService(
            uow=uow,
            document_storage=storage,
            vector_index=vec_index,
            embedding_port=emb,
        )

        v1 = VersionTag.initial()
        ing_400 = ingestion.ingest_file(
            file_path=args.samples / "pdf" / "versioning-and-confidentiality-policy.pdf",
            owner_node_id=NodeIdentifier("N-400"),
            metadata=MetadataRecord(
                domain="مخزن دانش",
                node_id=NodeIdentifier("N-400"),
                document_type="pdf",
                confidentiality="internal",
                initial_version_tag=v1,
                active_version_tag=v1,
            ),
            document_id="P8-POL-400",
        )
        ref_400 = ing_400.chunks[0].citation_reference

        llm_grounded: Any = llm_live or DeterministicMockLLMAdapter(
            canned_response=json.dumps(
                {
                    "answer": "بر اساس سیاست آرشیو لایه چهار، نسخه‌های قبلی دانش هرگز حذف نمی‌شوند.",
                    "source_references": [ref_400, "HALLUCINATED-ID@v1:c9"],
                    "uncertainty_declared": False,
                    "uncertainty_reason": "",
                },
                ensure_ascii=False,
            )
        )
        rag_svc = RAGApplicationService(
            uow=uow,
            vector_index=vec_index,
            embedding_port=emb,
            llm_port=llm_grounded,
            model_runtime=runtime,
        )

        q1 = RetrievalQuery(
            raw_text="سیاست نسخه‌بندی و نگهداری نسخه‌های قبلی دانش در N-400 چیست؟",
            requesting_node_id=NodeIdentifier("N-200"),
            top_k=4,
            max_confidentiality="internal",
            domain_filter="مخزن دانش",
        )
        r1 = rag_svc.answer_query(q1)
        promoted = rag_svc.promote_response_to_knowledge(
            item_id="P8-DERIVED-ANS-200",
            title="پاسخ تاییدشده سیاست نسخه‌بندی",
            response=r1,
            domain="پژوهش نرم‌افزار",
        )

        q2 = RetrievalQuery(
            raw_text="سیاست نسخه‌بندی در آرشیو N-400 چیست؟",
            requesting_node_id=NodeIdentifier("N-301"),
            top_k=4,
            max_confidentiality="restricted",
            min_similarity=SimilarityScore(0.05),
        )
        r2 = rag_svc.answer_query(q2)

        transfer_svc = TransferApplicationService(
            uow=uow, vector_index=vec_index, embedding_port=emb
        )
        rule_1 = uow.layers.get_transfer_rule(LayerIndex(1))
        assert rule_1 is not None
        payload = {f: f"گزارش تاییدشده {f} از مرکز پژوهشی ب" for f in rule_1.required_fields}
        transfer_svc.prepare_and_judge_package(
            package_id="P8-PKG-200",
            source_node_id=NodeIdentifier("N-200"),
            reporting_phase="phase-8",
            payload_sections=payload,
            source_references=(ref_400,),
            criterion_scores={
                "source_faithfulness": 5.0,
                "completeness": 4.0,
                "detail_level_fit": 3.0,
                "uncertainty_handling": 3.0,
                "clarity_and_structure": 2.0,
                "source_citability": 2.0,
                "no_unsupported_claims": 1.0,
            },
            judge_explanation="امتیاز کامل داوری",
        )
        derived_parent_item = uow.knowledge.get_by_id("TRK-P8-PKG-200")
        assert derived_parent_item is not None
        parent_ref = derived_parent_item.active_chunks[0].citation_reference
        llm_parent: Any = llm_live or DeterministicMockLLMAdapter(
            canned_response=json.dumps(
                {
                    "answer": "طبق بسته انتقال تاییدشده مرکز پژوهشی ب، وضعیت مطلوب است.",
                    "source_references": [parent_ref],
                    "uncertainty_declared": False,
                    "uncertainty_reason": "",
                },
                ensure_ascii=False,
            )
        )
        rag_parent = RAGApplicationService(
            uow=uow,
            vector_index=vec_index,
            embedding_port=emb,
            llm_port=llm_parent,
            model_runtime=runtime if args.live_local else None,
        )
        q3 = RetrievalQuery(
            raw_text="گزارش تاییدشده مرکز پژوهشی ب چیست؟",
            requesting_node_id=NodeIdentifier("N-100"),
            top_k=3,
            max_confidentiality="internal",
        )
        r3 = rag_parent.answer_query(q3)

        qa_rows = [
            {
                "scenario": "layer2_reads_layer4_knowledge_source_with_firewall",
                "node_id": str(q1.requesting_node_id),
                "uncertainty_declared": r1.uncertainty_declared,
                "citations": list(r1.source_references),
                "answer": r1.answer_text,
            },
            {
                "scenario": "cross_branch_abstention_circuit_breaker",
                "node_id": str(q2.requesting_node_id),
                "uncertainty_declared": r2.uncertainty_declared,
                "citations": list(r2.source_references),
                "answer": r2.answer_text,
            },
            {
                "scenario": "parent_layer1_qa_over_accepted_transfer_package",
                "node_id": str(q3.requesting_node_id),
                "uncertainty_declared": r3.uncertainty_declared,
                "citations": list(r3.source_references),
                "answer": r3.answer_text,
            },
        ]

        json_path = args.out / "phase8-report.json"
        csv_path = args.out / "phase8-qa-ledger.csv"
        summary = {
            "started_at": started_at,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "persistence_mode": "in_memory" if args.in_memory else "sqlite",
            "model_mode": "live_local" if args.live_local else "mock",
            "promoted_knowledge_item_id": promoted.item_id,
            "runtime_operations": list(runtime.operations_log),
            "qa_runs": qa_rows,
        }
        json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(("scenario", "node_id", "uncertainty_declared", "citations"))
            for row in qa_rows:
                writer.writerow(
                    [
                        row["scenario"],
                        row["node_id"],
                        row["uncertainty_declared"],
                        ";".join(row["citations"]),
                    ]
                )

        print("=" * 78)
        print(f"[PHASE 8] QA scenarios={len(qa_rows)} | promoted={promoted.item_id}")
        print(f"  JSON summary : {json_path}")
        print(f"  QA ledger    : {csv_path}")
        if not args.in_memory:
            print(f"  SQLite DB    : {db_path}")
        print("=" * 78)
        return 0
    finally:
        if hasattr(uow, "close"):
            uow.close()


if __name__ == "__main__":
    sys.exit(main())
