from __future__ import annotations

import json
from pathlib import Path

from offline_rag.application.services import IssueApplicationService
from offline_rag.domain.issue import IssueStatus
from offline_rag.domain.shared.value_objects import (
    MetadataRecord,
    NodeIdentifier,
    ProgressPercentage,
    VersionTag,
)
from offline_rag.infrastructure import (
    DeterministicMockEmbeddingAdapter,
    DeterministicMockLLMAdapter,
    FixtureConfigLoader,
    InMemoryModelRuntime,
    SqliteUnitOfWork,
)

FIXTURES_DIR = Path(__file__).resolve().parents[3] / "data" / "fixtures"


def _meta(node_str: str = "N-300") -> MetadataRecord:
    v1 = VersionTag.initial()
    return MetadataRecord(
        domain="پیاده‌سازی RAG",
        node_id=NodeIdentifier(node_str),
        document_type="issue",
        confidentiality="restricted",
        initial_version_tag=v1,
        active_version_tag=v1,
    )


def test_issue_application_service_decomposition_fenced_json_and_sqlite_roundtrip(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "phase7.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    try:
        active_dec = uow.prompts.get_active_by_id("PRM-ISSUE-DEC")
        assert active_dec is not None
        assert active_dec.version.tag == "1.1.0"
        assert uow.prompts.get_by_id_and_version("PRM-ISSUE-DEC", "1.0.0") is not None
        assert uow.prompts.get_by_id_and_version("PRM-ISSUE-DEC", "0.9.0") is not None

        fenced_payload = (
            "```json\n"
            + json.dumps(
                {
                    "parent_issue_summary": "خلاصه تجزیه مسئله بازیابی",
                    "sub_issues": [
                        {
                            "title": "طراحی ایندکس ترکیبی",
                            "description": "ترکیب FTS5 و بردار",
                            "relative_order": 1,
                            "dependencies": [],
                        },
                        {
                            "title": "پیاده‌سازی فایروال استناد",
                            "description": "حذف ارجاعات جعلی مدل",
                            "relative_order": 2,
                            "dependencies": [1],
                        },
                    ],
                    "relative_order_rationale": "ابتدا بازیابی سپس اعتبارسنجی خروجی",
                },
                ensure_ascii=False,
            )
            + "\n```"
        )
        llm = DeterministicMockLLMAdapter(canned_response=fenced_payload)
        emb = DeterministicMockEmbeddingAdapter(dimension=64)
        runtime = InMemoryModelRuntime(max_concurrent_models=1)

        svc = IssueApplicationService(
            uow=uow,
            llm_port=llm,
            embedding_port=emb,
            model_runtime=runtime,
        )
        created = svc.create_issue_with_analysis(
            issue_id="ISS-300-1",
            node_id=NodeIdentifier("N-300"),
            title="بهبود کیفیت بازیابی و جلوگیری از توهم استناد",
            description="سامانه باید قطعات مرتبط را بیابد و استنادهای ساختگی را مسدود کند.",
            metadata=_meta("N-300"),
        )
        assert created.issue.issue_id == "ISS-300-1"
        assert created.similar_matches == ()

        dup_analysis = svc.create_issue_with_analysis(
            issue_id="ISS-300-2",
            node_id=NodeIdentifier("N-300"),
            title="بهبود كيفيت بازيابي و جلوگيري از توهم استناد",
            description="سامانه باید قطعات مرتبط را بیابد و استنادهای ساختگی را مسدود کند.",
            metadata=_meta("N-300"),
            persist_if_exact_duplicate=False,
        )
        assert not dup_analysis.persisted
        assert len(dup_analysis.similar_matches) == 1

        decomposed = svc.decompose_issue_with_llm("ISS-300-1")
        assert len(decomposed.sub_issues) == 2
        assert decomposed.sub_issues[1].dependency_sub_issue_ids == (
            decomposed.sub_issues[0].sub_issue_id,
        )
        assert ("load", "diba-base") in runtime.operations_log
        assert ("unload", "diba-base") in runtime.operations_log

        updated = svc.update_sub_issue_progress(
            issue_id="ISS-300-1",
            sub_issue_id=decomposed.sub_issues[0].sub_issue_id,
            progress=ProgressPercentage(100.0),
            status=IssueStatus.RESOLVED,
        )
        assert updated.progress.value > 15.0
    finally:
        uow.close()

    uow_reopen = SqliteUnitOfWork(db_path)
    try:
        reloaded = uow_reopen.issues.get_by_id("ISS-300-1")
        assert reloaded is not None
        assert len(reloaded.sub_issues) == 2
        assert reloaded.sub_issues[0].status == IssueStatus.RESOLVED
    finally:
        uow_reopen.close()


def test_issue_application_service_handles_plain_string_sub_issues_and_unparseable_fallback() -> None:
    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    plain_list_json = json.dumps(
        {
            "parent_issue_summary": "خلاصه",
            "sub_issues": ["تحلیل نیازمندی‌های لایه", "پیاده‌سازی آزمون واحد"],
            "relative_order_rationale": "ترتیب منطقی",
        },
        ensure_ascii=False,
    )
    svc_plain = IssueApplicationService(
        uow=uow,
        llm_port=DeterministicMockLLMAdapter(canned_response=plain_list_json),
    )
    svc_plain.create_issue_with_analysis(
        issue_id="ISS-STR",
        node_id=NodeIdentifier("N-300"),
        title="مسئله با خروجی رشته‌ای",
        description="شرح اول. شرح دوم.",
        metadata=_meta("N-300"),
    )
    dec_plain = svc_plain.decompose_issue_with_llm("ISS-STR")
    assert len(dec_plain.sub_issues) == 2

    svc_broken = IssueApplicationService(
        uow=uow,
        llm_port=DeterministicMockLLMAdapter(canned_response="NOT VALID JSON AT ALL {{{{"),
    )
    svc_broken.create_issue_with_analysis(
        issue_id="ISS-FALLBACK",
        node_id=NodeIdentifier("N-300"),
        title="مسئله با خروجی خراب مدل",
        description="بررسی دقیق اسناد ورودی؛ استخراج شاخص‌های کلیدی؛ تدوین گزارش نهایی.",
        metadata=_meta("N-300"),
    )
    dec_fb = svc_broken.decompose_issue_with_llm("ISS-FALLBACK")
    assert len(dec_fb.sub_issues) >= 2


def test_create_issue_with_analysis_embeds_existing_issues_only_once() -> None:
    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    base_emb = DeterministicMockEmbeddingAdapter(dimension=32)
    batch_calls = 0

    class _CountingEmb(DeterministicMockEmbeddingAdapter):
        def embed_batch(self, texts):  # type: ignore[no-untyped-def]
            nonlocal batch_calls
            batch_calls += 1
            return base_emb.embed_batch(texts)

    svc = IssueApplicationService(uow=uow, embedding_port=_CountingEmb(dimension=32))
    svc.create_issue_with_analysis(
        issue_id="ISS-CNT-1",
        node_id=NodeIdentifier("N-300"),
        title="مسئله اول برای شمارش",
        description="شرح اول",
        metadata=_meta("N-300"),
    )
    batch_calls = 0
    svc.create_issue_with_analysis(
        issue_id="ISS-CNT-2",
        node_id=NodeIdentifier("N-300"),
        title="مسئله دوم متفاوت برای شمارش",
        description="شرح دوم",
        metadata=_meta("N-300"),
    )
    assert batch_calls == 1


def test_decompose_issue_with_llm_breaks_cyclic_llm_dependencies_cleanly() -> None:
    uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    cyclic_json = json.dumps(
        {
            "parent_issue_summary": "چرخه وابستگی مدل کوچک",
            "sub_issues": [
                {
                    "title": "گام اول",
                    "description": "وابسته اشتباه به گام دوم",
                    "relative_order": 1,
                    "dependencies": [2],
                },
                {
                    "title": "گام دوم",
                    "description": "وابسته به گام اول",
                    "relative_order": 2,
                    "dependencies": [1],
                },
            ],
        },
        ensure_ascii=False,
    )
    svc = IssueApplicationService(
        uow=uow,
        llm_port=DeterministicMockLLMAdapter(canned_response=cyclic_json),
    )
    svc.create_issue_with_analysis(
        issue_id="ISS-CYC-LLM",
        node_id=NodeIdentifier("N-300"),
        title="مسئله با خروجی چرخه‌ای مدل",
        description="شرح اول؛ شرح دوم.",
        metadata=_meta("N-300"),
    )
    decomposed = svc.decompose_issue_with_llm("ISS-CYC-LLM")
    assert len(decomposed.sub_issues) == 2
    assert decomposed.validate_sub_issue_dag()
