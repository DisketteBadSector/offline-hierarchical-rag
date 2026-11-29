from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from offline_rag.application.services import (
    DocumentIngestionService,
    HierarchyApplicationService,
    KnowledgeApplicationService,
)
from offline_rag.domain.evaluation import JudgeRubric, JudgeScore, JudgeThreshold
from offline_rag.domain.executor import Executor
from offline_rag.domain.ike_model import IKERelationship, IKERelationshipType
from offline_rag.domain.issue import Issue, IssueStatus, SubIssue
from offline_rag.domain.knowledge import (
    DocumentFormat,
    KnowledgeChunk,
    KnowledgeItem,
    MetadataRecord,
    SourceReference,
)
from offline_rag.domain.model_prompt import PromptTaskCategory
from offline_rag.domain.rag import RetrievalQuery
from offline_rag.domain.rfp import FeedbackReport, Proposal, ProposalRecommendation, RFP
from offline_rag.domain.shared.errors import DomainValidationError, EntityNotFoundError
from offline_rag.domain.shared.value_objects import (
    KnowledgeScope,
    LayerIndex,
    NodeIdentifier,
    ProgressPercentage,
    SimilarityScore,
    TransferDetailLevel,
    VersionTag,
)
from offline_rag.domain.transfer import TransferPackage
from offline_rag.infrastructure import (
    DeterministicMockEmbeddingAdapter,
    FixtureConfigLoader,
    LocalFilesystemDocumentStorage,
    SqliteUnitOfWork,
    SqliteVectorIndex,
)

FIXTURES_DIR = Path(__file__).resolve().parents[3] / "data" / "fixtures"
SAMPLES_DIR = Path(__file__).resolve().parents[3] / "data" / "sample-documents"

EXPECTED_TABLES = {
    "schema_migrations",
    "domain_events_outbox",
    "file_artifacts",
    "layers",
    "layer_transfer_rules",
    "nodes",
    "knowledge_items",
    "knowledge_versions",
    "knowledge_chunks",
    "knowledge_chunks_fts",
    "chunk_vectors",
    "duplicate_detections",
    "rag_runs",
    "issues",
    "sub_issues",
    "research_gaps",
    "executors",
    "ike_relationships",
    "projects",
    "cyclic_processing_runs",
    "transfer_packages",
    "transfer_delivery_logs",
    "judge_rubrics",
    "judge_scores",
    "evaluation_benchmarks",
    "rfps",
    "proposals",
    "feedback_reports",
    "offline_models",
    "prompt_templates",
}


def test_sqlite_migrations_idempotency_pragmas_and_16_phase_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "engine.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    try:
        conn = uow.connection
        assert uow.vector_index.connection is conn
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        assert conn.execute("PRAGMA user_version").fetchone()[0] >= 1

        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'virtual table')"
            ).fetchall()
        }
        missing = EXPECTED_TABLES - tables
        assert not missing, f"Missing 16-phase tables: {sorted(missing)}"

        mig_count_before = conn.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0]
        assert mig_count_before >= 1
    finally:
        uow.close()

    uow2 = SqliteUnitOfWork(db_path)
    try:
        mig_count_after = uow2.connection.execute(
            "SELECT COUNT(*) FROM schema_migrations"
        ).fetchone()[0]
        assert mig_count_after == mig_count_before
        assert len(uow2.layers.list_layers()) == 5
        assert uow2.prompts.get_active_by_id("PRM-QA") is not None
        assert uow2.prompts.get_by_id_and_version("PRM-QA", "0.9.0") is not None
        qa_versions = [t.version.tag for t in uow2.prompts.list_by_task(PromptTaskCategory.QA)]
        assert "0.9.0" in qa_versions and "1.0.0" in qa_versions
    finally:
        uow2.close()


def test_sqlite_db_level_partial_unique_indexes_and_fk_constraints(tmp_path: Path) -> None:
    db_path = tmp_path / "constraints.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    try:
        v1 = VersionTag.initial()
        meta = MetadataRecord(
            domain="دانش",
            node_id=NodeIdentifier("N-200"),
            document_type="doc",
            initial_version_tag=v1,
            active_version_tag=v1,
        )
        item = KnowledgeItem(
            item_id="K-UNIQ",
            title="تست یکتایی",
            scope=KnowledgeScope(owner_node_id=NodeIdentifier("N-200")),
            metadata=meta,
            initial_content_hash="h1",
        )
        with uow:
            uow.knowledge.save(item)
            uow.commit()

        with pytest.raises(sqlite3.IntegrityError):
            uow.connection.execute(
                """
                INSERT INTO knowledge_versions (
                    version_id, item_id, sequence_number, version_tag, content_hash,
                    change_reason, metadata_json, previous_version_tag, is_active,
                    diff_summary, created_at
                ) VALUES ('K-UNIQ:v99', 'K-UNIQ', 99, 'v99', 'h99', 'dup active', '{}', NULL, 1, NULL, '2026-11-29T00:00:00')
                """
            )

        with pytest.raises(sqlite3.IntegrityError):
            uow.connection.execute(
                """
                INSERT INTO prompt_templates (
                    prompt_id, version_tag, version_seq, task_type, is_active,
                    last_updated, target_model_id, system_template, user_template,
                    required_variables_json, expected_output_format_json,
                    citation_policy, judge_rubric_id, history_json
                ) VALUES ('PRM-QA', '9.9.9', 90909, 'qa', 1, '2026-11-29', 'diba-base', 's', 'u', '[]', '{"format":"json","required_keys":[]}', 'none', 'R', '[]')
                """
            )

        with pytest.raises(sqlite3.IntegrityError):
            uow.connection.execute(
                """
                INSERT INTO nodes (
                    node_id, name, layer_index, parent_node_id, activity_domain,
                    boundary_type, confidentiality, transfer_json, attributes_json
                ) VALUES ('N-999', 'نامعتبر', 2, 'N-MISSING', 'دامنه', 'LEAF', 'internal', NULL, '{}')
                """
            )
    finally:
        uow.close()


def test_sqlite_shared_connection_atomic_rollback_and_outbox(tmp_path: Path) -> None:
    db_path = tmp_path / "tx_outbox.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    emb = DeterministicMockEmbeddingAdapter(dimension=64)
    try:
        outbox_initial = uow.connection.execute(
            "SELECT COUNT(*) FROM domain_events_outbox"
        ).fetchone()[0]
        assert outbox_initial >= 6

        v1 = VersionTag.initial()
        meta = MetadataRecord(
            domain="تست",
            node_id=NodeIdentifier("N-200"),
            document_type="doc",
            initial_version_tag=v1,
            active_version_tag=v1,
        )
        chk = KnowledgeChunk(
            chunk_id="K-RB:v1:chk-0000",
            source_item_id="K-RB",
            version_tag=v1,
            sequence_index=0,
            text="متن آزمایشی تراکنش اتمیک",
            inherited_metadata=meta,
            source_reference=SourceReference("K-RB", "v1", DocumentFormat.DOCX),
        )
        item = KnowledgeItem(
            item_id="K-RB",
            title="برگشت تراکنش",
            scope=KnowledgeScope(owner_node_id=NodeIdentifier("N-200")),
            metadata=meta,
            initial_content_hash="h-rb",
            initial_chunks=[chk],
        )

        with pytest.raises(RuntimeError, match="abort_tx"):
            with uow:
                uow.knowledge.save(item)
                uow.vector_index.index_chunk(chk, emb.embed_text(chk.text))
                raise RuntimeError("abort_tx")

        assert uow.knowledge.get_by_id("K-RB") is None
        assert uow.vector_index.get_item_vectors("K-RB") == {}
        outbox_after_rb = uow.connection.execute(
            "SELECT COUNT(*) FROM domain_events_outbox"
        ).fetchone()[0]
        assert outbox_after_rb == outbox_initial
    finally:
        uow.close()


def test_sqlite_persists_all_10_repos_and_operational_tables_plus_backup(tmp_path: Path) -> None:
    db_path = tmp_path / "full_roundtrip.db"
    uow_init = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    uow_init.close()

    v1 = VersionTag.initial()
    node_id = NodeIdentifier("N-200")
    meta = MetadataRecord(
        domain="پژوهش",
        node_id=node_id,
        document_type="issue_doc",
        confidentiality="internal",
        initial_version_tag=v1,
        active_version_tag=v1,
    )

    uow = SqliteUnitOfWork(db_path)
    try:
        with uow:
            issue = Issue(
                issue_id="ISS-1",
                node_id=node_id,
                title="بهینه‌سازی بازیابی",
                description="نیاز به ادغام جست‌وجوی برداری و کلیدواژه",
                metadata=meta,
                status=IssueStatus.ANALYZING,
                priority="high",
                sub_issues=[
                    SubIssue(
                        sub_issue_id="SUB-1",
                        parent_issue_id="ISS-1",
                        title="نمایه‌سازی FTS5",
                        description="ایجاد جدول FTS5",
                        relative_order=1,
                        progress=ProgressPercentage(50.0),
                    )
                ],
            )
            uow.issues.save(issue)

            ex = Executor(
                executor_id="EX-1",
                name="تیم بازیابی",
                node_id=node_id,
                organizational_role="مهندس نرم‌افزار",
                expertise_domains=["بازیابی اطلاعات", "SQLite"],
            )
            uow.executors.save(ex)

            ike = IKERelationship(
                relationship_id="IKE-1",
                node_id=node_id,
                relationship_type=IKERelationshipType.EXECUTOR_CAN_PURSUE_ISSUE,
                source_entity_id="EX-1",
                target_entity_id="ISS-1",
                confidence=SimilarityScore(0.91),
                created_in_version=v1,
                evidence_reference="DOC-1@v1:c0",
            )
            uow.ike.save(ike)

            pkg = TransferPackage(
                package_id="PKG-1",
                source_node_id=node_id,
                target_parent_node_id=NodeIdentifier("N-100"),
                target_layer_index=LayerIndex(1),
                detail_level=TransferDetailLevel("managerial"),
                version_tag=v1,
                reporting_phase="phase6",
                payload_sections={
                    "project_status": "ok",
                    "issue_status": "analyzing",
                    "research_gaps": "none",
                    "decisions_needed": "none",
                    "resource_needs": "none",
                    "rfp_status": "none",
                },
                source_references=("DOC-1@v1:c0",),
                required_fields=("project_status", "issue_status"),
            )
            pkg.apply_judge_score(
                JudgeScore(
                    score_id="J-1",
                    target_artifact_id="PKG-1",
                    criterion_scores={
                        "source_faithfulness": 5.0,
                        "completeness": 4.0,
                        "detail_level_fit": 3.0,
                        "uncertainty_handling": 3.0,
                        "clarity_and_structure": 2.0,
                        "source_citability": 2.0,
                        "no_unsupported_claims": 1.0,
                    },
                    explanation="کامل و دقیق",
                    rubric=JudgeRubric(),
                    threshold=JudgeThreshold(18.0, 20.0),
                )
            )
            uow.transfers.save(pkg)

            rfp = RFP(
                rfp_id="RFP-1",
                node_id=node_id,
                origin_issue_id="ISS-1",
                title="اعلام نیاز بازیابی",
                problem_statement="بازیابی هیبرید",
                scope="گره N-200",
                technical_requirements=("FTS5",),
                expected_deliverables=("ماژول",),
                evaluation_criteria=("دقت",),
                constraints=("آفلاین",),
                required_expertise=("پایتون",),
            )
            uow.rfps.save_rfp(rfp)
            prop = Proposal(
                proposal_id="PROP-1",
                rfp_id="RFP-1",
                proposer_name="شرکت الف",
                proposed_methodology="BM25+Vector",
                technical_summary="خلاصه فنی",
            )
            uow.rfps.save_proposal(prop)
            fb = FeedbackReport(
                feedback_id="FB-1",
                proposal_id="PROP-1",
                rfp_id="RFP-1",
                strengths=("آفلاین",),
                weaknesses=(),
                missing_requirements=(),
                technical_risks=(),
                suggested_score=92.0,
                recommendation=ProposalRecommendation.SELECT,
                criterion_references=("دقت",),
            )
            uow.rfps.save_feedback_report(fb)

            uow.record_operational_row(
                "projects",
                {
                    "project_id": "PRJ-1",
                    "owner_node_id": "N-200",
                    "name": "هسته RAG",
                    "domain": "هوش مصنوعی",
                    "status": "completed",
                    "payload_json": '{"achievements":["FTS5"]}',
                    "created_at": "2026-11-29T10:00:00Z",
                },
            )
            uow.record_operational_row(
                "research_gaps",
                {
                    "gap_id": "GAP-1",
                    "node_id": "N-200",
                    "related_issue_id": "ISS-1",
                    "title": "شکاف ارزیابی فارسی",
                    "severity": "high",
                    "reason": "low_judge_score",
                    "created_at": "2026-11-29T10:00:00Z",
                },
            )
            uow.record_operational_row(
                "cyclic_processing_runs",
                {
                    "run_id": "CYC-1",
                    "node_id": "N-200",
                    "trigger_type": "phase_completion",
                    "status": "completed",
                    "produced_package_id": "PKG-1",
                    "started_at": "2026-11-29T10:00:00Z",
                    "finished_at": "2026-11-29T10:01:00Z",
                },
            )
            uow.record_operational_row(
                "transfer_delivery_logs",
                {
                    "delivery_id": "DEL-1",
                    "requesting_parent_node_id": "N-100",
                    "child_node_id": "N-200",
                    "delivered_package_id": "PKG-1",
                    "used_fallback": 0,
                    "warning_message": None,
                    "delivered_at": "2026-11-29T10:02:00Z",
                },
            )
            uow.record_operational_row(
                "rag_runs",
                {
                    "run_id": "RAG-1",
                    "requesting_node_id": "N-200",
                    "query_text": "تست",
                    "allowed_nodes_json": '["N-200","N-400"]',
                    "retrieved_citations_json": '["DOC-1@v1:c0"]',
                    "answer_text": "پاسخ مستند",
                    "uncertainty_declared": 0,
                    "created_at": "2026-11-29T10:03:00Z",
                },
            )
            uow.record_operational_row(
                "duplicate_detections",
                {
                    "detection_id": "DUP-1",
                    "node_id": "N-200",
                    "query_content_hash": "hash-1",
                    "is_exact_duplicate": 0,
                    "matches_json": "[]",
                    "created_at": "2026-11-29T10:04:00Z",
                },
            )
            uow.record_operational_row(
                "evaluation_benchmarks",
                {
                    "benchmark_id": "BMK-1",
                    "task_category": "qa",
                    "model_id": "diba-base",
                    "prompt_id": "PRM-QA",
                    "prompt_version": "1.0.0",
                    "metrics_json": '{"faithfulness":0.95}',
                    "created_at": "2026-11-29T10:05:00Z",
                },
            )
            uow.commit()

        assert uow.verify_integrity() is True
        backup_path = tmp_path / "backup.db"
        uow.hot_backup(backup_path)
    finally:
        uow.close()

    uow_bkp = SqliteUnitOfWork(backup_path)
    try:
        assert uow_bkp.verify_integrity() is True
        loaded_issue = uow_bkp.issues.get_by_id("ISS-1")
        assert loaded_issue is not None
        assert len(loaded_issue.sub_issues) == 1
        assert loaded_issue.sub_issues[0].progress.value == 50.0
        assert len(uow_bkp.executors.find_by_expertise("SQLite", node_id)) == 1
        assert len(uow_bkp.ike.list_by_source("EX-1")) == 1
        loaded_pkg = uow_bkp.transfers.get_latest_accepted_by_node(node_id)
        assert loaded_pkg is not None and loaded_pkg.judge_score is not None
        assert loaded_pkg.judge_score.total_score == 20.0
        assert uow_bkp.rfps.get_rfp_by_id("RFP-1") is not None
        assert len(uow_bkp.rfps.list_proposals_by_rfp("RFP-1")) == 1
        assert uow_bkp.rfps.get_feedback_by_proposal("PROP-1") is not None
        for tbl in (
            "projects",
            "research_gaps",
            "cyclic_processing_runs",
            "transfer_delivery_logs",
            "rag_runs",
            "duplicate_detections",
            "evaluation_benchmarks",
        ):
            cnt = uow_bkp.connection.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            assert cnt == 1, f"Expected 1 row in {tbl}, got {cnt}"
    finally:
        uow_bkp.close()


def test_sqlite_vector_dimension_guard_and_fts5_arabic_hyphen_queries(tmp_path: Path) -> None:
    db_path = tmp_path / "vec_fts.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    embedding_64 = DeterministicMockEmbeddingAdapter(dimension=64)
    embedding_1024 = DeterministicMockEmbeddingAdapter(dimension=1024)
    storage = LocalFilesystemDocumentStorage(tmp_path / "docs")
    try:
        ingestion = DocumentIngestionService(
            uow=uow,
            document_storage=storage,
            vector_index=uow.vector_index,
            embedding_port=embedding_64,
        )
        sample_pdf = SAMPLES_DIR / "pdf" / "versioning-and-confidentiality-policy.pdf"
        v1 = VersionTag.initial()
        meta = MetadataRecord(
            domain="حکمرانی دانش",
            node_id=NodeIdentifier("N-400"),
            document_type="pdf",
            confidentiality="internal",
            initial_version_tag=v1,
            active_version_tag=v1,
        )
        res = ingestion.ingest_file(
            file_path=sample_pdf,
            owner_node_id=NodeIdentifier("N-400"),
            metadata=meta,
            document_id="DOC-01",
        )
        k_svc = KnowledgeApplicationService(
            uow=uow, vector_index=uow.vector_index, embedding_port=embedding_64
        )
        v2 = res.knowledge_item.active_version_tag.next_version()
        v2_chunks = [
            chk.with_version(
                v2,
                text=f"{chk.text}\nسیستم سلسله‌مراتبی برای گره N-300 و سند DOC-01.",
            )
            for chk in res.knowledge_item.active_chunks
        ]
        k_svc.update_knowledge_item(
            item_id="DOC-01",
            content_hash="hash-v2-doc01",
            change_reason="نسخه دوم",
            chunks=v2_chunks,
        )

        hierarchy = HierarchyApplicationService(uow)
        readable_n200 = hierarchy.resolve_readable_knowledge_node_ids(NodeIdentifier("N-200"))

        query = RetrievalQuery(
            raw_text='سيستم سلسلهمراتبي "N-300" DOC-01',
            requesting_node_id=NodeIdentifier("N-200"),
            top_k=3,
            max_confidentiality="internal",
        )
        with pytest.raises(DomainValidationError):
            uow.vector_index.search(
                query,
                embedding_1024.embed_text(query.normalized_text),
                allowed_node_ids=readable_n200,
            )

        vec_hits = uow.vector_index.search(
            query,
            embedding_64.embed_text(query.normalized_text),
            allowed_node_ids=readable_n200,
        )
        assert len(vec_hits) >= 1
        assert all(h.chunk.version_tag.tag == "v2" for h in vec_hits)

        lex_hits = uow.vector_index.lexical_search(query, allowed_node_ids=readable_n200)
        assert len(lex_hits) >= 1
        assert all(h.chunk.version_tag.tag == "v2" for h in lex_hits)
    finally:
        uow.close()


def test_local_filesystem_document_storage_atomic_write_traversal_and_sha256(tmp_path: Path) -> None:
    storage = LocalFilesystemDocumentStorage(tmp_path / "vault")
    uri = storage.save_document("N-200/doc1@v1.pdf", b"%PDF-1.4 sample")
    saved_path = Path(uri)
    assert saved_path.exists()
    assert storage.load_document("N-200/doc1@v1.pdf") == b"%PDF-1.4 sample"

    with pytest.raises(DomainValidationError):
        storage.save_document("../outside.txt", b"bad")
    with pytest.raises(EntityNotFoundError):
        storage.load_document("N-200/missing.pdf")

    saved_path.write_bytes(b"corrupted-bytes")
    with pytest.raises(DomainValidationError, match="SHA-256"):
        storage.load_document("N-200/doc1@v1.pdf")
