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
)

DEFAULT_FIXTURES = REPO_ROOT / "data" / "fixtures"
DEFAULT_OUT = REPO_ROOT / "temp" / "phase7-report"


def _unlink_sqlite_files(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists():
            candidate.unlink()


def _meta(node_id: NodeIdentifier, domain: str) -> MetadataRecord:
    v1 = VersionTag.initial()
    return MetadataRecord(
        domain=domain,
        node_id=node_id,
        document_type="issue",
        confidentiality="internal",
        initial_version_tag=v1,
        active_version_tag=v1,
        author_or_owner="phase7-runner",
    )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]

    parser = argparse.ArgumentParser(description="Phase 7 issue modeling and DAG runner.")
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--in-memory", action="store_true")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    db_path = args.db or (args.out / "offline_rag.db")

    if args.in_memory:
        uow: Any = FixtureConfigLoader.bootstrap_in_memory_uow(args.fixtures)
    else:
        _unlink_sqlite_files(db_path)
        uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, args.fixtures)

    try:
        canned = json.dumps(
            {
                "parent_issue_summary": "تجزیه مسئله بهینه‌سازی بازیابی و استناد آفلاین",
                "sub_issues": [
                    {
                        "title": "نمایه‌سازی FTS5 و برداری",
                        "description": "همگام‌سازی قطعات فعال با SQLite FTS5 و بردار float32",
                        "relative_order": 1,
                        "dependencies": [],
                    },
                    {
                        "title": "ادغام رتبه‌های بازیابی با RRF",
                        "description": "ترکیب بازیابی برداری و کلیدواژه‌ای بدون وابستگی خارجی",
                        "relative_order": 2,
                        "dependencies": [1],
                    },
                    {
                        "title": "اعتبارسنجی استناد خروجی",
                        "description": "حذف ارجاعات ساختگی و اعمال عدم قطعیت",
                        "relative_order": 3,
                        "dependencies": [2],
                    },
                ],
                "relative_order_rationale": "ابتدا لایه نمایه، سپس ادغام رتبه و در نهایت کنترل خروجی",
            },
            ensure_ascii=False,
        )
        llm = DeterministicMockLLMAdapter(canned_response=f"```json\n{canned}\n```")
        emb = DeterministicMockEmbeddingAdapter(dimension=64)
        runtime = InMemoryModelRuntime(max_concurrent_models=1)
        svc = IssueApplicationService(
            uow=uow, llm_port=llm, embedding_port=emb, model_runtime=runtime
        )

        node_id = NodeIdentifier("N-300")
        created = svc.create_issue_with_analysis(
            issue_id="ISS-P7-001",
            node_id=node_id,
            title="بهینه‌سازی بازیابی ترکیبی و جلوگیری از توهم استناد",
            description="نیاز به پیاده‌سازی جست‌وجوی ترکیبی فارسی و دیوار آتش استناد روی سخت‌افزار محدود.",
            metadata=_meta(node_id, "پیاده‌سازی RAG"),
        )
        dup_check = svc.create_issue_with_analysis(
            issue_id="ISS-P7-002",
            node_id=node_id,
            title="بهينه سازي بازيابي تركيبي و جلوگيري از توهم استناد",
            description="نیاز به پیاده‌سازی جست‌وجوی ترکیبی فارسی و دیوار آتش استناد روی سخت‌افزار محدود.",
            metadata=_meta(node_id, "پیاده‌سازی RAG"),
            persist_if_exact_duplicate=False,
        )
        decomposed = svc.decompose_issue_with_llm(created.issue.issue_id)
        progressed = svc.update_sub_issue_progress(
            issue_id=decomposed.issue_id,
            sub_issue_id=decomposed.sub_issues[0].sub_issue_id,
            progress=ProgressPercentage(100.0),
            status=IssueStatus.RESOLVED,
        )
        waves = [[s.sub_issue_id for s in w] for w in progressed.execution_waves()]

        summary = {
            "started_at": started_at,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "issue_id": progressed.issue_id,
            "status": progressed.status.value,
            "priority": progressed.priority,
            "progress": progressed.progress.value,
            "sub_issues_count": len(progressed.sub_issues),
            "execution_waves": waves,
            "duplicate_blocked": not dup_check.persisted,
            "runtime_log": runtime.operations_log,
            "sqlite_db": None if args.in_memory else str(db_path),
        }

        json_path = args.out / "phase7-report.json"
        csv_path = args.out / "phase7-subissues-ledger.csv"
        json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(
                ("issue_id", "sub_issue_id", "relative_order", "status", "progress", "dependencies")
            )
            for sub in progressed.sub_issues:
                writer.writerow(
                    [
                        progressed.issue_id,
                        sub.sub_issue_id,
                        sub.relative_order,
                        sub.status.value,
                        sub.progress.value,
                        ";".join(sub.dependency_sub_issue_ids),
                    ]
                )

        print(f"Phase 7 completed: issue={progressed.issue_id} sub_issues={len(progressed.sub_issues)} waves={waves}")
        print(f"  JSON report : {json_path}")
        print(f"  CSV ledger  : {csv_path}")
        if not args.in_memory:
            print(f"  SQLite DB   : {db_path}")
        return 0
    finally:
        if hasattr(uow, "close"):
            uow.close()


if __name__ == "__main__":
    sys.exit(main())
