from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from offline_rag.application.services import ExecutorApplicationService
from offline_rag.domain.executor import Executor, ExecutorAvailability, ExecutorType
from offline_rag.domain.shared.errors import EntityNotFoundError
from offline_rag.domain.shared.value_objects import NodeIdentifier
from offline_rag.infrastructure import FixtureConfigLoader, InMemoryUnitOfWork

FIXTURES_DIR = Path(__file__).resolve().parents[3] / "data" / "fixtures"


@pytest.mark.parametrize("use_sqlite", [False, True])
def test_executor_application_service_register_update_get_and_list(
    tmp_path: Path, use_sqlite: bool
) -> None:
    if use_sqlite:
        uow = FixtureConfigLoader.bootstrap_sqlite_uow(tmp_path / "exec_app.db", FIXTURES_DIR)
    else:
        uow = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)

    try:
        svc = ExecutorApplicationService(uow)
        ex = Executor(
            executor_id="EX-APP-100",
            name="تیم تحلیل دانش",
            node_id=NodeIdentifier("N-300"),
            organizational_role="تیم مهندسی دانش",
            executor_type=ExecutorType.TEAM,
            expertise_domains=("مدیریت دانش",),
            technical_tags=("خردسازی",),
        )
        svc.register_executor(ex)

        loaded = svc.get_executor("EX-APP-100")
        assert loaded.name == "تیم تحلیل دانش"
        assert any(e.executor_id == "EX-APP-100" for e in svc.list_node_executors(NodeIdentifier("N-300")))

        updated = svc.update_executor_profile(
            "EX-APP-100",
            availability_status=ExecutorAvailability.PARTIALLY_AVAILABLE,
            add_expertise=("بازیابی برداری",),
            add_technical_tags=("تشخیص تکرار",),
            link_project_ids=("PRJ-10",),
            link_knowledge_ids=("K-10",),
            link_issue_ids=("ISS-10",),
            metadata={"lead": "مهندس احمدی"},
        )
        assert updated.availability_status == ExecutorAvailability.PARTIALLY_AVAILABLE
        assert "بازیابی برداری" in updated.expertise_domains
        assert "تشخیص تکرار" in updated.technical_tags
        assert "PRJ-10" in updated.past_project_ids
        assert "K-10" in updated.authored_knowledge_ids
        assert "ISS-10" in updated.past_issue_ids
        assert updated.metadata["lead"] == "مهندس احمدی"

        with pytest.raises(EntityNotFoundError):
            svc.register_executor(
                Executor(
                    executor_id="EX-NO-NODE",
                    name="بدون گره",
                    node_id=NodeIdentifier("N-999"),
                    organizational_role="نقش",
                    expertise_domains=("فنی",),
                )
            )

        with pytest.raises(EntityNotFoundError):
            svc.get_executor("EX-DOES-NOT-EXIST")

        with pytest.raises(EntityNotFoundError):
            svc.list_node_executors(NodeIdentifier("N-999"))

        with pytest.raises(EntityNotFoundError):
            svc.update_executor_profile("EX-DOES-NOT-EXIST", name="نام جدید")
    finally:
        if hasattr(uow, "close"):
            uow.close()


def test_fixture_loader_seeds_executors_yaml_and_skips_when_absent(tmp_path: Path) -> None:
    uow_mem = FixtureConfigLoader.bootstrap_in_memory_uow(FIXTURES_DIR)
    assert len(uow_mem.executors.list_by_node(NodeIdentifier("N-200"))) >= 1
    assert len(uow_mem.executors.list_by_node(NodeIdentifier("N-300"))) >= 1
    assert len(uow_mem.executors.list_by_node(NodeIdentifier("N-301"))) >= 1

    uow_sql = FixtureConfigLoader.bootstrap_sqlite_uow(tmp_path / "seeded.db", FIXTURES_DIR)
    try:
        assert len(uow_sql.executors.list_by_node(NodeIdentifier("N-200"))) >= 1
        assert len(uow_sql.executors.list_by_node(NodeIdentifier("N-300"))) >= 1
        assert len(uow_sql.executors.list_by_node(NodeIdentifier("N-301"))) >= 1
    finally:
        uow_sql.close()

    minimal_dir = tmp_path / "minimal_fixtures"
    minimal_dir.mkdir()
    for fname in ("layers.yaml", "nodes.yaml", "models.yaml"):
        shutil.copy2(FIXTURES_DIR / fname, minimal_dir / fname)

    uow_min = FixtureConfigLoader.bootstrap_in_memory_uow(minimal_dir)
    assert isinstance(uow_min, InMemoryUnitOfWork)
    assert uow_min.executors.list_by_node(NodeIdentifier("N-200")) == ()
