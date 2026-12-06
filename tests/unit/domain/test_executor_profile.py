from __future__ import annotations

from pathlib import Path

import pytest

from offline_rag.domain.executor import (
    Executor,
    ExecutorAvailability,
    ExecutorProfileUpdatedEvent,
    ExecutorType,
)
from offline_rag.domain.shared.errors import DomainValidationError
from offline_rag.domain.shared.value_objects import NodeIdentifier
from offline_rag.infrastructure import FixtureConfigLoader

FIXTURES_DIR = Path(__file__).resolve().parents[3] / "data" / "fixtures"


def test_executor_type_availability_validation_and_tag_matching() -> None:
    ex = Executor(
        executor_id="EX-PROF-1",
        name="تیم مهندسی بازیابی",
        node_id=NodeIdentifier("N-300"),
        organizational_role="تیم پیاده‌سازی",
        executor_type=ExecutorType.TEAM,
        expertise_domains=("بازیابی اطلاعات", "مدل های زبانی", "مدل‌های زبانی"),
        technical_tags=("هسته RAG", "پایتون", "هسته RAG"),
        past_project_ids=("PRJ-1", "PRJ-1"),
        authored_knowledge_ids=("K-1", "K-1"),
        past_issue_ids=("ISS-1", "ISS-1"),
        availability_status=ExecutorAvailability.PARTIALLY_AVAILABLE,
    )
    assert ex.executor_type == ExecutorType.TEAM
    assert ex.availability_status == ExecutorAvailability.PARTIALLY_AVAILABLE
    assert ex.availability_status == "partially_available"
    assert ex.expertise_domains == ("بازیابی اطلاعات", "مدل های زبانی")
    assert ex.technical_tags == ("هسته RAG", "پایتون")
    assert ex.past_project_ids == ("PRJ-1",)
    assert ex.authored_knowledge_ids == ("K-1",)
    assert ex.past_issue_ids == ("ISS-1",)
    assert ex.matches_expertise("هسته RAG") is True

    with pytest.raises(DomainValidationError):
        Executor(
            executor_id="EX-BAD-TYPE",
            name="نامعتبر",
            node_id=NodeIdentifier("N-300"),
            organizational_role="نقش",
            executor_type="contractor",
            expertise_domains=("فنی",),
        )

    with pytest.raises(DomainValidationError):
        Executor(
            executor_id="EX-BAD-AVAIL",
            name="نامعتبر",
            node_id=NodeIdentifier("N-300"),
            organizational_role="نقش",
            expertise_domains=("فنی",),
            availability_status="on_vacation",
        )


def test_executor_mutations_emit_domain_events_and_sqlite_roundtrip(tmp_path: Path) -> None:
    ex = Executor(
        executor_id="EX-MUT-1",
        name="دکتر رضایی",
        node_id=NodeIdentifier("N-200"),
        organizational_role="پژوهشگر",
        expertise_domains=("پردازش زبان طبیعی",),
    )
    ex.update_profile(
        name="دکتر رضایی (اصلاح‌شده)",
        executor_type=ExecutorType.INDIVIDUAL,
        availability_status=ExecutorAvailability.BUSY,
        metadata={"unit": "nlp"},
    )
    ex.add_technical_tag("ارزیابی داور")
    ex.link_past_project("PRJ-NLP-02")
    ex.link_authored_knowledge("DOC-NLP-05")
    ex.link_past_issue("ISS-NLP-09")

    events = ex.pull_domain_events()
    assert len(events) >= 5
    assert all(isinstance(ev, ExecutorProfileUpdatedEvent) for ev in events)
    assert ex.availability_status == ExecutorAvailability.BUSY
    assert ex.technical_tags == ("ارزیابی داور",)
    assert ex.past_project_ids == ("PRJ-NLP-02",)
    assert ex.authored_knowledge_ids == ("DOC-NLP-05",)
    assert ex.past_issue_ids == ("ISS-NLP-09",)

    db_path = tmp_path / "exec_profile.db"
    uow = FixtureConfigLoader.bootstrap_sqlite_uow(db_path, FIXTURES_DIR)
    try:
        with uow:
            uow.executors.save(ex)
            uow.commit()

        loaded = uow.executors.get_by_id("EX-MUT-1")
        assert loaded is not None
        assert loaded.name == "دکتر رضایی (اصلاح‌شده)"
        assert loaded.executor_type == ExecutorType.INDIVIDUAL
        assert loaded.availability_status == ExecutorAvailability.BUSY
        assert loaded.technical_tags == ("ارزیابی داور",)
        assert loaded.past_project_ids == ("PRJ-NLP-02",)
        assert loaded.authored_knowledge_ids == ("DOC-NLP-05",)
        assert loaded.past_issue_ids == ("ISS-NLP-09",)
        assert loaded.metadata["unit"] == "nlp"
    finally:
        uow.close()
