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


def test_sqlite_migration_checksum_tamper_extensibility_and_failed_open_closes_handle(
    tmp_path: Path,
) -> None:
    from offline_rag.infrastructure.persistence.sqlite.migrations import (
        MIGRATIONS,
        MigrationSpec,
        apply_migrations,
    )

    db_path = tmp_path / "mig_guard.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    try:
        next_ver = max(m.version for m in MIGRATIONS) + 1
        ext_mig = MigrationSpec(
            version=next_ver,
            name="003_phase16_extensibility_probe",
            statements=(
                "CREATE TABLE IF NOT EXISTS phase16_audit_notes (note_id TEXT PRIMARY KEY, body TEXT NOT NULL)",
            ),
        )
        apply_migrations(uow.connection, migrations=(*MIGRATIONS, ext_mig))
        assert uow.connection.execute("PRAGMA user_version").fetchone()[0] == next_ver
        uow.connection.execute(
            "UPDATE schema_migrations SET checksum = 'tampered_checksum' WHERE version = 1"
        )
    finally:
        uow.close()

    with pytest.raises(DomainValidationError, match="checksum"):
        SqliteUnitOfWork(db_path)

    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            p.unlink()


def test_sqlite_uow_uncommitted_exit_rollback_and_nested_savepoints(tmp_path: Path) -> None:
    db_path = tmp_path / "uow_savepoint.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    try:
        v1 = VersionTag.initial()
        meta = MetadataRecord(
            domain="پژوهش",
            node_id=NodeIdentifier("N-200"),
            document_type="issue",
            initial_version_tag=v1,
            active_version_tag=v1,
        )
        with uow:
            uow.issues.save(
                Issue(
                    issue_id="ISS-UNCOMMITTED",
                    node_id=NodeIdentifier("N-200"),
                    title="بدون کامیت",
                    description="خروج عادی بدون فراخوانی commit",
                    metadata=meta,
                )
            )
        assert not uow.connection.in_transaction
        assert uow.issues.get_by_id("ISS-UNCOMMITTED") is None

        with uow:
            uow.issues.save(
                Issue(
                    issue_id="ISS-OUTER",
                    node_id=NodeIdentifier("N-200"),
                    title="تراکنش بیرونی",
                    description="باید بماند",
                    metadata=meta,
                )
            )
            with pytest.raises(RuntimeError, match="inner_fail"):
                with uow:
                    uow.issues.save(
                        Issue(
                            issue_id="ISS-INNER-ABORT",
                            node_id=NodeIdentifier("N-200"),
                            title="تراکنش درونی ناموفق",
                            description="باید به سیوپوینت برگردد",
                            metadata=meta,
                        )
                    )
                    raise RuntimeError("inner_fail")
            uow.commit()

        assert uow.issues.get_by_id("ISS-OUTER") is not None
        assert uow.issues.get_by_id("ISS-INNER-ABORT") is None

        with pytest.raises(RuntimeError, match="outer_fail"):
            with uow:
                with uow:
                    uow.issues.save(
                        Issue(
                            issue_id="ISS-INNER-COMMITTED",
                            node_id=NodeIdentifier("N-200"),
                            title="کامیت درونی",
                            description="در صورت شکست بیرونی باید برگردد",
                            metadata=meta,
                        )
                    )
                    uow.commit()
                raise RuntimeError("outer_fail")

        assert uow.issues.get_by_id("ISS-INNER-COMMITTED") is None
    finally:
        uow.close()


def test_sqlite_vector_and_fts_auto_purge_on_supersede_and_cascade_delete(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "sync_vec.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    emb = DeterministicMockEmbeddingAdapter(dimension=32)
    try:
        cols = {
            r["name"]
            for r in uow.connection.execute("PRAGMA table_info(chunk_vectors)").fetchall()
        }
        assert "chunk_json" not in cols

        v1 = VersionTag.initial()
        meta = MetadataRecord(
            domain="دانش",
            node_id=NodeIdentifier("N-200"),
            document_type="docx",
            initial_version_tag=v1,
            active_version_tag=v1,
        )
        c1 = KnowledgeChunk(
            chunk_id="K-SYNC:v1:chk-0000",
            source_item_id="K-SYNC",
            version_tag=v1,
            sequence_index=0,
            text="محتوای قدیمی نسخه اول کلیدواژه یکتا",
            inherited_metadata=meta,
            source_reference=SourceReference("K-SYNC", "v1", DocumentFormat.DOCX),
        )
        item = KnowledgeItem(
            item_id="K-SYNC",
            title="همگام‌سازی بردار",
            scope=KnowledgeScope(owner_node_id=NodeIdentifier("N-200")),
            metadata=meta,
            initial_content_hash="h-v1",
            initial_chunks=(c1,),
        )
        with uow:
            uow.knowledge.save(item)
            uow.vector_index.index_chunk(c1, emb.embed_text(c1.text))
            uow.commit()

        v2 = v1.next_version()
        c2 = c1.with_version(v2, text="محتوای کاملا جدید نسخه دوم")
        item.add_version(content_hash="h-v2", change_reason="ارتقا", chunks=(c2,))
        with uow:
            uow.knowledge.save(item)
            uow.commit()

        q_old = RetrievalQuery(
            raw_text="محتوای قدیمی نسخه اول کلیدواژه یکتا",
            requesting_node_id=NodeIdentifier("N-200"),
            min_similarity=SimilarityScore(0.0),
        )
        assert uow.vector_index.search(q_old, emb.embed_text(q_old.normalized_text)) == ()
        assert uow.vector_index.lexical_search(q_old) == ()

        with uow:
            uow.vector_index.index_chunk(c2, emb.embed_text(c2.text))
            uow.commit()

        with uow:
            uow.connection.execute("DELETE FROM knowledge_items WHERE item_id = 'K-SYNC'")
            uow.commit()

        vec_cnt = uow.connection.execute(
            "SELECT COUNT(*) FROM chunk_vectors WHERE item_id = 'K-SYNC'"
        ).fetchone()[0]
        fts_cnt = uow.connection.execute(
            "SELECT COUNT(*) FROM knowledge_chunks_fts WHERE item_id = 'K-SYNC'"
        ).fetchone()[0]
        assert vec_cnt == 0
        assert fts_cnt == 0
    finally:
        uow.close()


def test_sqlite_lexical_search_filters_confidentiality_and_domain_in_sql_before_limit(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "fts_prefilter.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    emb = DeterministicMockEmbeddingAdapter(dimension=32)
    try:
        v1 = VersionTag.initial()
        with uow:
            for idx in range(10):
                meta_r = MetadataRecord(
                    domain="امنیت",
                    node_id=NodeIdentifier("N-200"),
                    document_type="pdf",
                    confidentiality="restricted",
                    initial_version_tag=v1,
                    active_version_tag=v1,
                )
                cid = f"K-REST-{idx}:v1:chk-0000"
                chk = KnowledgeChunk(
                    chunk_id=cid,
                    source_item_id=f"K-REST-{idx}",
                    version_tag=v1,
                    sequence_index=0,
                    text="الگوریتم بازیابی هیبرید الگوریتم بازیابی هیبرید الگوریتم بازیابی",
                    inherited_metadata=meta_r,
                    source_reference=SourceReference(f"K-REST-{idx}", "v1", DocumentFormat.PDF),
                )
                uow.knowledge.save(
                    KnowledgeItem(
                        item_id=f"K-REST-{idx}",
                        title=f"محدود {idx}",
                        scope=KnowledgeScope(
                            owner_node_id=NodeIdentifier("N-200"), confidentiality="restricted"
                        ),
                        metadata=meta_r,
                        initial_content_hash=f"hr-{idx}",
                        initial_chunks=(chk,),
                    )
                )
                uow.vector_index.index_chunk(chk, emb.embed_text(chk.text))

            meta_pub = MetadataRecord(
                domain="عمومی",
                node_id=NodeIdentifier("N-200"),
                document_type="pdf",
                confidentiality="public",
                initial_version_tag=v1,
                active_version_tag=v1,
            )
            chk_pub = KnowledgeChunk(
                chunk_id="K-PUB:v1:chk-0000",
                source_item_id="K-PUB",
                version_tag=v1,
                sequence_index=0,
                text="الگوریتم بازیابی در مستندات عمومی سازمان",
                inherited_metadata=meta_pub,
                source_reference=SourceReference("K-PUB", "v1", DocumentFormat.PDF),
            )
            uow.knowledge.save(
                KnowledgeItem(
                    item_id="K-PUB",
                    title="عمومی",
                    scope=KnowledgeScope(
                        owner_node_id=NodeIdentifier("N-200"), confidentiality="public"
                    ),
                    metadata=meta_pub,
                    initial_content_hash="hp-1",
                    initial_chunks=(chk_pub,),
                )
            )
            uow.vector_index.index_chunk(chk_pub, emb.embed_text(chk_pub.text))
            uow.commit()

        q = RetrievalQuery(
            raw_text="الگوریتم بازیابی",
            requesting_node_id=NodeIdentifier("N-200"),
            top_k=2,
            max_confidentiality="public",
            domain_filter="عمومی",
            min_similarity=SimilarityScore(0.05),
        )
        hits = uow.vector_index.lexical_search(q)
        assert [h.chunk.source_item_id for h in hits] == ["K-PUB"]
    finally:
        uow.close()


def test_reingestion_preserves_history_logs_audit_tables_and_cleans_orphan_vault_file(
    tmp_path: Path,
) -> None:
    from offline_rag.application.services import (
        KnowledgeDeduplicationService,
        TransferApplicationService,
    )

    db_path = tmp_path / "ingest_audit.db"
    vault_dir = tmp_path / "vault"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    emb = DeterministicMockEmbeddingAdapter(dimension=32)
    storage = LocalFilesystemDocumentStorage(vault_dir)
    dedup = KnowledgeDeduplicationService(uow, emb, vector_index=uow.vector_index)
    ingestion = DocumentIngestionService(
        uow=uow,
        document_storage=storage,
        vector_index=uow.vector_index,
        embedding_port=emb,
        deduplication_service=dedup,
    )
    sample_pdf = SAMPLES_DIR / "pdf" / "versioning-and-confidentiality-policy.pdf"
    sample_docx = SAMPLES_DIR / "docx" / "strategic-quarterly-report.docx"
    try:
        v1 = VersionTag.initial()
        meta = MetadataRecord(
            domain="حکمرانی دانش",
            node_id=NodeIdentifier("N-200"),
            document_type="pdf",
            confidentiality="internal",
            initial_version_tag=v1,
            active_version_tag=v1,
        )
        ingestion.ingest_file(
            file_path=sample_pdf,
            owner_node_id=NodeIdentifier("N-200"),
            metadata=meta,
            document_id="DOC-HIST",
            deduplication_policy="warn",
        )
        ingestion.ingest_file(
            file_path=sample_docx,
            owner_node_id=NodeIdentifier("N-200"),
            metadata=meta,
            document_id="DOC-HIST",
            deduplication_policy="warn",
        )
        loaded = uow.knowledge.get_by_id("DOC-HIST")
        assert loaded is not None
        assert len(loaded.versions) == 2
        assert loaded.get_version("v1") is not None
        assert loaded.active_version.version_tag.tag == "v2"

        art_cnt = uow.connection.execute("SELECT COUNT(*) FROM file_artifacts").fetchone()[0]
        dup_cnt = uow.connection.execute("SELECT COUNT(*) FROM duplicate_detections").fetchone()[0]
        assert art_cnt == 2
        assert dup_cnt == 2

        bad_ingest = DocumentIngestionService(
            uow=uow,
            document_storage=storage,
            vector_index=uow.vector_index,
            embedding_port=emb,
        )
        orig_save = uow.knowledge.save
        uow.knowledge.save = lambda _it: (_ for _ in ()).throw(RuntimeError("db_save_failed"))  # type: ignore[method-assign]
        try:
            with pytest.raises(RuntimeError, match="db_save_failed"):
                bad_ingest.ingest_file(
                    file_path=sample_pdf,
                    owner_node_id=NodeIdentifier("N-200"),
                    metadata=meta,
                    document_id="DOC-ORPHAN",
                )
        finally:
            uow.knowledge.save = orig_save  # type: ignore[method-assign]

        assert not storage.exists("N-200/DOC-ORPHAN@v1.pdf")

        rule_1 = uow.layers.get_transfer_rule(LayerIndex(1))
        assert rule_1 is not None
        tsvc = TransferApplicationService(uow=uow)
        tsvc.prepare_and_judge_package(
            package_id="PKG-LOG-1",
            source_node_id=NodeIdentifier("N-200"),
            reporting_phase="p8",
            payload_sections={f: "ok" for f in rule_1.required_fields},
            source_references=("DOC-HIST@v2#p1:c0",),
            criterion_scores={
                "source_faithfulness": 5.0,
                "completeness": 4.0,
                "detail_level_fit": 3.0,
                "uncertainty_handling": 3.0,
                "clarity_and_structure": 2.0,
                "source_citability": 2.0,
                "no_unsupported_claims": 1.0,
            },
            judge_explanation="ok",
        )
        tsvc.request_latest_deliverable_package(NodeIdentifier("N-200"))
        del_cnt = uow.connection.execute(
            "SELECT COUNT(*) FROM transfer_delivery_logs WHERE delivered_package_id = 'PKG-LOG-1'"
        ).fetchone()[0]
        assert del_cnt == 1
    finally:
        uow.close()


def test_sqlite_sql_injection_guard_fk_completeness_upsert_fidelity_and_vector_codec(
    tmp_path: Path,
) -> None:
    from offline_rag.infrastructure.models import LocalhostOpenAICompatLLMAdapter
    from offline_rag.infrastructure.persistence.sqlite.codecs import pack_vector, unpack_vector

    blob, _ = pack_vector([0.12345679, -0.87654321])
    unpacked = unpack_vector(blob, 2)
    assert abs(unpacked[0] - 0.12345679) < 1e-7
    with pytest.raises(DomainValidationError):
        unpack_vector(b"\x00\x01", 2)

    llm_adapter = LocalhostOpenAICompatLLMAdapter("http://127.0.0.1:1235/v1")
    assert getattr(llm_adapter, "_session").trust_env is False

    db_path = tmp_path / "fidelity.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    try:
        with pytest.raises(DomainValidationError):
            uow.record_operational_row(
                "projects",
                {"project_id": "P1", "name) VALUES ('x'); DROP TABLE nodes--": "bad"},
            )

        with pytest.raises(sqlite3.IntegrityError):
            with uow:
                uow.rfps.save_rfp(
                    RFP(
                        rfp_id="RFP-BAD-FK",
                        node_id=NodeIdentifier("N-200"),
                        origin_issue_id="ISS-DOES-NOT-EXIST",
                        title="اعلام نیاز",
                        problem_statement="شرح",
                        scope="دامنه",
                        technical_requirements=("نیاز",),
                        expected_deliverables=("خروجی",),
                        evaluation_criteria=("معیار",),
                        constraints=("آفلاین",),
                        required_expertise=("پایتون",),
                    )
                )
                uow.commit()

        v_custom = VersionTag(sequence_number=4, tag="rel-alpha")
        meta = MetadataRecord(
            domain="پژوهش",
            node_id=NodeIdentifier("N-200"),
            document_type="issue",
            initial_version_tag=VersionTag.initial(),
            active_version_tag=VersionTag.initial(),
        )
        with uow:
            uow.issues.save(
                Issue(
                    issue_id="ISS-FK-OK",
                    node_id=NodeIdentifier("N-200"),
                    title="مسئله معتبر",
                    description="شرح",
                    metadata=meta,
                )
            )
            uow.ike.save(
                IKERelationship(
                    relationship_id="IKE-SEQ4",
                    node_id=NodeIdentifier("N-200"),
                    relationship_type=IKERelationshipType.ISSUE_LACKS_KNOWLEDGE,
                    source_entity_id="ISS-FK-OK",
                    target_entity_id="GAP-X",
                    confidence=SimilarityScore(0.8),
                    created_in_version=v_custom,
                    evidence_reference="DOC@v1:c0",
                )
            )
            uow.rfps.save_rfp(
                RFP(
                    rfp_id="RFP-OK",
                    node_id=NodeIdentifier("N-200"),
                    origin_issue_id="ISS-FK-OK",
                    title="اعلام نیاز",
                    problem_statement="شرح",
                    scope="دامنه",
                    technical_requirements=("نیاز",),
                    expected_deliverables=("خروجی",),
                    evaluation_criteria=("معیار",),
                    constraints=("آفلاین",),
                    required_expertise=("پایتون",),
                )
            )
            uow.rfps.save_proposal(
                Proposal(
                    proposal_id="PROP-UPD",
                    rfp_id="RFP-OK",
                    proposer_name="تیم اول",
                    proposed_methodology="روش قدیم",
                    technical_summary="خلاصه قدیم",
                    meets_mandatory_requirements=True,
                )
            )
            uow.rfps.save_proposal(
                Proposal(
                    proposal_id="PROP-UPD",
                    rfp_id="RFP-OK",
                    proposer_name="تیم اصلاح‌شده",
                    proposed_methodology="روش جدید",
                    technical_summary="خلاصه جدید",
                    meets_mandatory_requirements=False,
                    evaluation_score=77.5,
                    status="evaluated",
                )
            )
            uow.rfps.save_feedback_report(
                FeedbackReport(
                    feedback_id="FB-OLD",
                    proposal_id="PROP-UPD",
                    rfp_id="RFP-OK",
                    strengths=("الف",),
                    weaknesses=(),
                    missing_requirements=(),
                    technical_risks=(),
                    suggested_score=70.0,
                    recommendation=ProposalRecommendation.REVISE,
                    criterion_references=("معیار",),
                )
            )
            uow.rfps.save_feedback_report(
                FeedbackReport(
                    feedback_id="FB-NEW",
                    proposal_id="PROP-UPD",
                    rfp_id="RFP-OK",
                    strengths=("ب",),
                    weaknesses=(),
                    missing_requirements=(),
                    technical_risks=(),
                    suggested_score=85.0,
                    recommendation=ProposalRecommendation.SELECT,
                    criterion_references=("معیار",),
                )
            )
            uow.commit()

        loaded_ike = uow.ike.get_by_id("IKE-SEQ4")
        assert loaded_ike is not None
        assert loaded_ike.created_in_version.sequence_number == 4
        assert loaded_ike.created_in_version.tag == "rel-alpha"

        loaded_prop = uow.rfps.get_proposal_by_id("PROP-UPD")
        assert loaded_prop is not None
        assert loaded_prop.proposer_name == "تیم اصلاح‌شده"
        assert loaded_prop.proposed_methodology == "روش جدید"
        assert loaded_prop.meets_mandatory_requirements is False

        loaded_fb = uow.rfps.get_feedback_by_proposal("PROP-UPD")
        assert loaded_fb is not None
        assert loaded_fb.feedback_id == "FB-NEW"
    finally:
        uow.close()


def test_sqlite_phase9_to_16_columns_subissue_upsert_and_knowledge_scope_enforcement(
    tmp_path: Path,
) -> None:
    from offline_rag.domain.model_prompt import HardwareConstraints, ModelRole, OfflineModelSpec

    db_path = tmp_path / "phase16_full.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    emb = DeterministicMockEmbeddingAdapter(dimension=32)
    try:
        uow.connection.execute(
            """
            CREATE TABLE sub_issue_links_probe (
                sub_issue_id TEXT PRIMARY KEY REFERENCES sub_issues(sub_issue_id) ON DELETE CASCADE
            )
            """
        )
        v1 = VersionTag.initial()
        meta200 = MetadataRecord(
            domain="پژوهش",
            node_id=NodeIdentifier("N-200"),
            document_type="doc",
            initial_version_tag=v1,
            active_version_tag=v1,
        )
        iss = Issue(
            issue_id="ISS-UPSERT",
            node_id=NodeIdentifier("N-200"),
            title="حفظ کلید زیرمسئله",
            description="بدون حذف آبشاری",
            metadata=meta200,
            sub_issues=(
                SubIssue(
                    sub_issue_id="SUB-KEEP-1",
                    parent_issue_id="ISS-UPSERT",
                    title="گام ۱",
                    description="شرح ۱",
                    relative_order=1,
                ),
            ),
        )
        with uow:
            uow.issues.save(iss)
            uow.connection.execute(
                "INSERT INTO sub_issue_links_probe (sub_issue_id) VALUES ('SUB-KEEP-1')"
            )
            uow.commit()

        iss.sub_issues[0].update_status_and_progress(ProgressPercentage(50.0), status="in_progress")
        with uow:
            uow.issues.save(iss)
            uow.commit()

        probe_cnt = uow.connection.execute(
            "SELECT COUNT(*) FROM sub_issue_links_probe WHERE sub_issue_id = 'SUB-KEEP-1'"
        ).fetchone()[0]
        assert probe_cnt == 1

        chk_k = KnowledgeChunk(
            chunk_id="K-RFP:v1:chk-0000",
            source_item_id="K-RFP",
            version_tag=v1,
            sequence_index=0,
            text="سند پیوست اعلام نیاز",
            inherited_metadata=meta200,
            source_reference=SourceReference("K-RFP", "v1", DocumentFormat.DOCX),
        )
        k_rfp = KnowledgeItem(
            item_id="K-RFP",
            title="دانش اعلام نیاز",
            scope=KnowledgeScope(owner_node_id=NodeIdentifier("N-200")),
            metadata=meta200,
            initial_content_hash="h-rfp",
            initial_chunks=(chk_k,),
        )
        ex = Executor(
            executor_id="EX-META",
            name="مجری ارشد",
            node_id=NodeIdentifier("N-200"),
            organizational_role="معمار داده",
            expertise_domains=("SQLite",),
            metadata={"clearance": "internal", "shift": "day"},
        )
        pkg = TransferPackage(
            package_id="PKG-AI-SUG",
            source_node_id=NodeIdentifier("N-200"),
            target_parent_node_id=NodeIdentifier("N-100"),
            target_layer_index=LayerIndex(1),
            detail_level=TransferDetailLevel("managerial"),
            version_tag=v1,
            reporting_phase="phase11",
            payload_sections={"project_status": "ok"},
            source_references=("K-RFP@v1:c0",),
            ai_improvement_suggestions=("افزودن خلاصه ریسک", "کاهش جزئیات کد"),
        )
        rfp = RFP(
            rfp_id="RFP-EXT",
            node_id=NodeIdentifier("N-200"),
            origin_issue_id="ISS-UPSERT",
            knowledge_item_id="K-RFP",
            title="اعلام نیاز فاز ۱۳",
            problem_statement="مسئله",
            scope="دامنه",
            technical_requirements=("نیاز ۱",),
            expected_deliverables=("خروجی ۱",),
            evaluation_criteria=("معیار ۱",),
            constraints=("آفلاین",),
            required_expertise=("پایتون",),
            expected_documents=("معماری تفصیلی", "جدول زمان‌بندی"),
        )
        prop = Proposal(
            proposal_id="PROP-EXT",
            rfp_id="RFP-EXT",
            proposer_name="پیشنهاددهنده",
            proposed_methodology="روش",
            technical_summary="خلاصه",
        )
        fb = FeedbackReport(
            feedback_id="FB-EXT",
            proposal_id="PROP-EXT",
            rfp_id="RFP-EXT",
            strengths=("دقت",),
            weaknesses=("هزینه",),
            missing_requirements=(),
            technical_risks=(),
            ambiguous_assumptions=("فرض سخت‌افزار نامشخص",),
            clarifications_needed=("تعیین دقیق حافظه گرافیکی",),
            suggested_score=84.0,
            recommendation=ProposalRecommendation.REVISE,
            criterion_references=("معیار ۱",),
        )
        mspec = OfflineModelSpec(
            model_id="custom-eval-llm",
            role=ModelRole.LLM,
            provider_endpoint="http://127.0.0.1:1235/v1",
            context_window=4096,
            max_output_tokens=512,
            temperature_default=0.1,
            supported_tasks=("qa",),
            hardware_constraints=HardwareConstraints(min_vram_gb=4.0, min_ram_gb=8.0),
            evaluation_notes="میانگین وفاداری ۱۸.۷ از ۲۰ در فاز ۱۴",
        )
        with uow:
            uow.knowledge.save(k_rfp)
            uow.executors.save(ex)
            uow.transfers.save(pkg)
            uow.rfps.save_rfp(rfp)
            uow.rfps.save_proposal(prop)
            uow.rfps.save_feedback_report(fb)
            uow.models.save(mspec)
            uow.commit()

        assert uow.executors.get_by_id("EX-META").metadata["clearance"] == "internal"  # type: ignore[union-attr]
        assert uow.transfers.get_by_id("PKG-AI-SUG").ai_improvement_suggestions == (  # type: ignore[union-attr]
            "افزودن خلاصه ریسک",
            "کاهش جزئیات کد",
        )
        loaded_rfp = uow.rfps.get_rfp_by_id("RFP-EXT")
        assert loaded_rfp is not None
        assert loaded_rfp.knowledge_item_id == "K-RFP"
        assert loaded_rfp.expected_documents == ("معماری تفصیلی", "جدول زمان‌بندی")
        loaded_fb = uow.rfps.get_feedback_by_proposal("PROP-EXT")
        assert loaded_fb is not None
        assert loaded_fb.ambiguous_assumptions == ("فرض سخت‌افزار نامشخص",)
        assert loaded_fb.clarifications_needed == ("تعیین دقیق حافظه گرافیکی",)
        loaded_model = uow.models.get_by_id("custom-eval-llm")
        assert loaded_model is not None
        assert "۱۸.۷" in loaded_model.evaluation_notes

        meta400 = MetadataRecord(
            domain="آرشیو",
            node_id=NodeIdentifier("N-400"),
            document_type="pdf",
            confidentiality="internal",
            initial_version_tag=v1,
            active_version_tag=v1,
        )
        chk_blocked = KnowledgeChunk(
            chunk_id="K-NOUP:v1:chk-0000",
            source_item_id="K-NOUP",
            version_tag=v1,
            sequence_index=0,
            text="سند محلی لایه چهارم بدون اجازه انتقال به لایه بالاتر",
            inherited_metadata=meta400,
            source_reference=SourceReference("K-NOUP", "v1", DocumentFormat.PDF),
        )
        item_blocked = KnowledgeItem(
            item_id="K-NOUP",
            title="محدود به لایه ۴",
            scope=KnowledgeScope(
                owner_node_id=NodeIdentifier("N-400"),
                confidentiality="internal",
                allow_upward_transfer=False,
                allowed_layer_indices=(LayerIndex(4),),
            ),
            metadata=meta400,
            initial_content_hash="h-noup",
            initial_chunks=(chk_blocked,),
        )
        with uow:
            uow.knowledge.save(item_blocked)
            uow.vector_index.index_chunk(chk_blocked, emb.embed_text(chk_blocked.text))
            uow.commit()

        q_layer2 = RetrievalQuery(
            raw_text="سند محلی لایه چهارم بدون اجازه انتقال",
            requesting_node_id=NodeIdentifier("N-200"),
            min_similarity=SimilarityScore(0.0),
        )
        allowed_nodes = (NodeIdentifier("N-200"), NodeIdentifier("N-400"))
        assert uow.vector_index.search(
            q_layer2, emb.embed_text(q_layer2.normalized_text), allowed_node_ids=allowed_nodes
        ) == ()
        assert uow.vector_index.lexical_search(q_layer2, allowed_node_ids=allowed_nodes) == ()
    finally:
        uow.close()


def test_migration_002_upgrades_v1_db_and_enforces_fts_delete_and_ike_uniqueness(
    tmp_path: Path,
) -> None:
    from offline_rag.infrastructure.persistence.sqlite.migrations import (
        MIGRATIONS,
        apply_migrations,
    )

    db_path = tmp_path / "upgrade_v1_to_v2.db"
    conn = sqlite3.connect(str(db_path), isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        apply_migrations(conn, migrations=(MIGRATIONS[0],))
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    finally:
        conn.close()

    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    try:
        assert uow.connection.execute("PRAGMA user_version").fetchone()[0] == 2
        for table_name, expected_cols in (
            ("executors", {"executor_type", "technical_tags_json", "past_issue_ids_json"}),
            ("rag_runs", {"model_id", "prompt_id", "prompt_version"}),
            ("ike_relationships", {"source_entity_type", "target_entity_type"}),
            ("proposals", {"metadata_json", "criterion_scores_json", "created_at"}),
        ):
            cols = {
                str(r["name"])
                for r in uow.connection.execute(f"PRAGMA table_info({table_name})").fetchall()
            }
            assert expected_cols.issubset(cols), f"{table_name} missing {expected_cols - cols}"

        v1 = VersionTag.initial()
        meta = MetadataRecord(
            domain="آرشیو",
            node_id=NodeIdentifier("N-200"),
            document_type="pdf",
            confidentiality="internal",
            initial_version_tag=v1,
            active_version_tag=v1,
        )
        chk = KnowledgeChunk(
            chunk_id="M2-K:v1:chk-0000",
            source_item_id="M2-K",
            version_tag=v1,
            sequence_index=0,
            text="محتوای آزمایشی برای تست تریگر حذف FTS5",
            inherited_metadata=meta,
            source_reference=SourceReference("M2-K", "v1", DocumentFormat.PDF),
        )
        item = KnowledgeItem(
            item_id="M2-K",
            title="تست حذف FTS5",
            scope=KnowledgeScope(owner_node_id=NodeIdentifier("N-200"), confidentiality="internal"),
            metadata=meta,
            initial_content_hash="h-m2k",
            initial_chunks=(chk,),
        )
        emb = DeterministicMockEmbeddingAdapter(dimension=64)
        with uow:
            uow.knowledge.save(item)
            uow.vector_index.index_chunk(chk, emb.embed_text(chk.text))
            uow.commit()

        assert (
            uow.connection.execute(
                "SELECT COUNT(*) FROM knowledge_chunks_fts WHERE chunk_id = ?",
                ("M2-K:v1:chk-0000",),
            ).fetchone()[0]
            == 1
        )
        with uow:
            uow.connection.execute(
                "DELETE FROM knowledge_chunks WHERE chunk_id = ?", ("M2-K:v1:chk-0000",)
            )
            uow.commit()
        assert (
            uow.connection.execute(
                "SELECT COUNT(*) FROM knowledge_chunks_fts WHERE chunk_id = ?",
                ("M2-K:v1:chk-0000",),
            ).fetchone()[0]
            == 0
        )

        with uow:
            uow.ike.save(
                IKERelationship(
                    relationship_id="IKE-DUP-1",
                    node_id=NodeIdentifier("N-200"),
                    relationship_type=IKERelationshipType.ISSUE_RELATED_TO_KNOWLEDGE,
                    source_entity_id="ISS-X",
                    target_entity_id="M2-K",
                    confidence=SimilarityScore(0.75),
                    created_in_version=v1,
                    evidence_reference="M2-K@v1:c0",
                )
            )
            uow.ike.save(
                IKERelationship(
                    relationship_id="IKE-DUP-2",
                    node_id=NodeIdentifier("N-200"),
                    relationship_type=IKERelationshipType.ISSUE_RELATED_TO_KNOWLEDGE,
                    source_entity_id="ISS-X",
                    target_entity_id="M2-K",
                    confidence=SimilarityScore(0.92),
                    created_in_version=v1,
                    evidence_reference="M2-K@v1:c0",
                )
            )
            uow.commit()

        edges = uow.ike.list_by_node(NodeIdentifier("N-200"))
        assert len(edges) == 1
        assert edges[0].confidence.value == 0.92
    finally:
        uow.close()


def test_sqlite_vector_index_filters_by_model_id_across_dimensions(tmp_path: Path) -> None:
    db_path = tmp_path / "multi_emb.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    try:
        v1 = VersionTag.initial()
        meta = MetadataRecord(
            domain="فنی",
            node_id=NodeIdentifier("N-200"),
            document_type="pdf",
            confidentiality="internal",
            initial_version_tag=v1,
            active_version_tag=v1,
        )
        c_bge = KnowledgeChunk(
            chunk_id="EMB-1:v1:chk-0000",
            source_item_id="EMB-1",
            version_tag=v1,
            sequence_index=0,
            text="سند اول با مدل bge-m3",
            inherited_metadata=meta,
            source_reference=SourceReference("EMB-1", "v1", DocumentFormat.PDF),
        )
        c_alt = KnowledgeChunk(
            chunk_id="EMB-2:v1:chk-0000",
            source_item_id="EMB-2",
            version_tag=v1,
            sequence_index=0,
            text="سند دوم با مدل جایگزین",
            inherited_metadata=meta,
            source_reference=SourceReference("EMB-2", "v1", DocumentFormat.PDF),
        )
        item1 = KnowledgeItem(
            item_id="EMB-1",
            title="سند اول",
            scope=KnowledgeScope(owner_node_id=NodeIdentifier("N-200"), confidentiality="internal"),
            metadata=meta,
            initial_content_hash="h-e1",
            initial_chunks=(c_bge,),
        )
        item2 = KnowledgeItem(
            item_id="EMB-2",
            title="سند دوم",
            scope=KnowledgeScope(owner_node_id=NodeIdentifier("N-200"), confidentiality="internal"),
            metadata=meta,
            initial_content_hash="h-e2",
            initial_chunks=(c_alt,),
        )
        emb_64 = DeterministicMockEmbeddingAdapter(dimension=64)
        emb_32 = DeterministicMockEmbeddingAdapter(dimension=32)
        with uow:
            uow.knowledge.save(item1)
            uow.knowledge.save(item2)
            uow.vector_index.index_chunk(c_bge, emb_64.embed_text(c_bge.text), model_id="bge-m3")
            uow.vector_index.index_chunk(c_alt, emb_32.embed_text(c_alt.text), model_id="alt-emb")
            uow.commit()

        q = RetrievalQuery(
            raw_text="سند اول با مدل",
            requesting_node_id=NodeIdentifier("N-200"),
            min_similarity=SimilarityScore(0.0),
        )
        hits = uow.vector_index.search(q, emb_64.embed_text(q.normalized_text), model_id="bge-m3")
        assert [h.chunk.source_item_id for h in hits] == ["EMB-1"]
    finally:
        uow.close()
