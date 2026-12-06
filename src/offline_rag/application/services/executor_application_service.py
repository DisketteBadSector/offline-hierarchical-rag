from __future__ import annotations

from typing import Iterable, Mapping

from offline_rag.application.ports import UnitOfWork
from offline_rag.domain.executor import Executor, ExecutorAvailability, ExecutorType
from offline_rag.domain.shared.errors import EntityNotFoundError
from offline_rag.domain.shared.value_objects import NodeIdentifier


class ExecutorApplicationService:
    """Application service for registering, updating, and querying Executor profiles (Phase 9)."""

    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    def register_executor(self, executor: Executor) -> Executor:
        if self._uow.nodes.get_by_id(executor.node_id) is None:
            raise EntityNotFoundError(f"Node '{executor.node_id}' not found.")
        with self._uow:
            self._uow.executors.save(executor)
            self._uow.commit()
        return executor

    def get_executor(self, executor_id: str) -> Executor:
        executor = self._uow.executors.get_by_id(executor_id)
        if executor is None:
            raise EntityNotFoundError(f"Executor '{executor_id}' not found.")
        return executor

    def list_node_executors(self, node_id: NodeIdentifier) -> tuple[Executor, ...]:
        if self._uow.nodes.get_by_id(node_id) is None:
            raise EntityNotFoundError(f"Node '{node_id}' not found.")
        return tuple(self._uow.executors.list_by_node(node_id))

    def update_executor_profile(
        self,
        executor_id: str,
        *,
        name: str | None = None,
        organizational_role: str | None = None,
        executor_type: ExecutorType | str | None = None,
        availability_status: ExecutorAvailability | str | None = None,
        add_expertise: Iterable[str] = (),
        add_technical_tags: Iterable[str] = (),
        link_project_ids: Iterable[str] = (),
        link_knowledge_ids: Iterable[str] = (),
        link_issue_ids: Iterable[str] = (),
        metadata: Mapping[str, str] | None = None,
    ) -> Executor:
        executor = self.get_executor(executor_id)
        executor.update_profile(
            name=name,
            organizational_role=organizational_role,
            executor_type=executor_type,
            availability_status=availability_status,
            metadata=metadata,
        )
        for dom in add_expertise:
            executor.add_expertise(dom)
        for tag in add_technical_tags:
            executor.add_technical_tag(tag)
        for pid in link_project_ids:
            executor.link_past_project(pid)
        for kid in link_knowledge_ids:
            executor.link_authored_knowledge(kid)
        for iid in link_issue_ids:
            executor.link_past_issue(iid)

        with self._uow:
            self._uow.executors.save(executor)
            self._uow.commit()
        return executor


__all__ = ["ExecutorApplicationService"]
