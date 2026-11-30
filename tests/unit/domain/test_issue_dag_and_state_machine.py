from __future__ import annotations

import pytest

from offline_rag.domain.issue import (
    ALLOWED_ISSUE_TRANSITIONS,
    Issue,
    IssueMatchKind,
    IssueSimilarityMatcher,
    IssueStatus,
    SubIssue,
)
from offline_rag.domain.shared.errors import InvariantViolationError
from offline_rag.domain.shared.value_objects import (
    MetadataRecord,
    NodeIdentifier,
    ProgressPercentage,
    VersionTag,
)
from offline_rag.infrastructure import DeterministicMockEmbeddingAdapter


def _meta(node_str: str = "N-300") -> MetadataRecord:
    v1 = VersionTag.initial()
    return MetadataRecord(
        domain="پژوهش نرم‌افزار",
        node_id=NodeIdentifier(node_str),
        document_type="issue",
        initial_version_tag=v1,
        active_version_tag=v1,
    )


def test_sub_issue_dag_rejects_cycles_and_dangling_dependencies_and_computes_waves() -> None:
    issue = Issue(
        issue_id="ISS-DAG",
        node_id=NodeIdentifier("N-300"),
        title="بهبود خط لوله بازیابی",
        description="تجزیه گام‌های پیاده‌سازی",
        metadata=_meta(),
        sub_issues=[
            SubIssue(
                sub_issue_id="S-1",
                parent_issue_id="ISS-DAG",
                title="نرمال‌سازی متن",
                description="یکسان‌سازی نویسه‌های فارسی",
                relative_order=1,
            ),
            SubIssue(
                sub_issue_id="S-2",
                parent_issue_id="ISS-DAG",
                title="شاخص برداری",
                description="ذخیره‌سازی بردار",
                relative_order=2,
                dependency_sub_issue_ids=("S-1",),
            ),
            SubIssue(
                sub_issue_id="S-3",
                parent_issue_id="ISS-DAG",
                title="ادغام RRF",
                description="ترکیب رتبه‌ها",
                relative_order=3,
                dependency_sub_issue_ids=("S-1", "S-2"),
                metadata=_meta(),
                linked_knowledge_ids=("DOC-1",),
                candidate_executor_ids=("EX-1",),
                proposed_solution="فرمول 1/(60+rank)",
            ),
        ],
    )
    waves = issue.execution_waves()
    assert [[s.sub_issue_id for s in w] for w in waves] == [["S-1"], ["S-2"], ["S-3"]]
    assert issue.sub_issues[2].linked_knowledge_ids == ("DOC-1",)
    assert issue.sub_issues[2].candidate_executor_ids == ("EX-1",)
    assert issue.sub_issues[2].proposed_solution == "فرمول 1/(60+rank)"

    with pytest.raises(InvariantViolationError, match="dangling|Unknown|missing"):
        issue.add_sub_issue(
            SubIssue(
                sub_issue_id="S-4",
                parent_issue_id="ISS-DAG",
                title="وابستگی نامعتبر",
                description="اشاره به زیرمسئله ناموجود",
                relative_order=4,
                dependency_sub_issue_ids=("S-999",),
            )
        )

    with pytest.raises(InvariantViolationError, match="[Cc]ycle"):
        Issue(
            issue_id="ISS-CYCLE",
            node_id=NodeIdentifier("N-300"),
            title="حلقه وابستگی",
            description="تست چرخه",
            metadata=_meta(),
            sub_issues=[
                SubIssue(
                    sub_issue_id="S-1",
                    parent_issue_id="ISS-CYCLE",
                    title="اول",
                    description="وابسته به دوم",
                    relative_order=1,
                    dependency_sub_issue_ids=("S-2",),
                ),
                SubIssue(
                    sub_issue_id="S-2",
                    parent_issue_id="ISS-CYCLE",
                    title="دوم",
                    description="وابسته به اول",
                    relative_order=2,
                    dependency_sub_issue_ids=("S-1",),
                ),
            ],
        )


def test_guarded_issue_state_machine_and_archived_reopen() -> None:
    assert IssueStatus.SOLUTION_PROPOSED in ALLOWED_ISSUE_TRANSITIONS[IssueStatus.NEW]

    issue = Issue(
        issue_id="ISS-SM",
        node_id=NodeIdentifier("N-300"),
        title="مدیریت وضعیت",
        description="تست ماشین وضعیت",
        metadata=_meta(),
        sub_issues=[
            SubIssue(
                sub_issue_id="S-1",
                parent_issue_id="ISS-SM",
                title="گام اول",
                description="هنوز باز است",
                relative_order=1,
            )
        ],
    )
    issue.propose_solution("راه‌حل اولیه")
    assert issue.status == IssueStatus.SOLUTION_PROPOSED

    issue.transition_to(IssueStatus.IN_PROGRESS)
    assert issue.status == IssueStatus.IN_PROGRESS

    with pytest.raises(InvariantViolationError):
        issue.transition_to(IssueStatus.RESOLVED)

    issue.sub_issues[0].update_status_and_progress(
        ProgressPercentage(100.0), status=IssueStatus.RESOLVED
    )
    issue.transition_to(IssueStatus.RESOLVED)
    assert issue.status == IssueStatus.RESOLVED
    assert issue.progress.value == 100.0

    issue.transition_to(IssueStatus.ARCHIVED)
    with pytest.raises(InvariantViolationError):
        issue.transition_to(IssueStatus.IN_PROGRESS)

    issue.reopen()
    assert issue.status == IssueStatus.ANALYZING

    sub = issue.sub_issues[0]
    sub.update_status_and_progress(ProgressPercentage(60.0), status="in_progress")  # type: ignore[arg-type]
    assert sub.status == IssueStatus.IN_PROGRESS
    with pytest.raises(Exception):
        sub.update_status_and_progress(ProgressPercentage(60.0), status="not_a_status")  # type: ignore[arg-type]
    sub.update_status_and_progress(ProgressPercentage(100.0), status=IssueStatus.ARCHIVED)
    with pytest.raises(InvariantViolationError):
        sub.update_status_and_progress(ProgressPercentage(50.0), status=IssueStatus.IN_PROGRESS)


def test_hybrid_issue_similarity_matcher_classifies_duplicates_and_suggests_priority() -> None:
    emb = DeterministicMockEmbeddingAdapter(dimension=64)
    matcher = IssueSimilarityMatcher(embedding_port=emb)
    existing = [
        Issue(
            issue_id="ISS-EX-1",
            node_id=NodeIdentifier("N-300"),
            title="کندی نمایه‌سازی برداری اسناد فارسی",
            description="محاسبه دوباره امبدینگ برای همه قطعات گره باعث تاخیر زیاد می‌شود",
            metadata=_meta(),
            priority="high",
        )
    ]

    exact = matcher.match_candidate(
        title="كندي نمايه سازي برداري اسناد فارسي",
        description="محاسبه دوباره امبدینگ برای همه قطعات گره باعث تاخیر زیاد می شود",
        existing_issues=existing,
    )
    assert len(exact) == 1
    assert exact[0].kind == IssueMatchKind.EXACT_DUPLICATE

    overlapping = matcher.match_candidate(
        title="کندی نمایه‌سازی برداری در خط لوله ورود سند",
        description="محاسبه امبدینگ قطعات گره نیازمند بهینه‌سازی و کش برداری است",
        existing_issues=existing,
    )
    assert len(overlapping) == 1
    assert overlapping[0].kind in (IssueMatchKind.OVERLAPPING, IssueMatchKind.EXACT_DUPLICATE)

    suggested_prio, suggested_domain = matcher.suggest_classification(
        title="خطای بحرانی مسدودکننده در هسته امنیتی آفلاین",
        description="توقف کامل پردازش چرخه‌ای",
        existing_issues=existing,
        default_domain="فناوری اطلاعات",
    )
    assert suggested_prio == "critical"
    assert suggested_domain
