from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

from offline_rag.domain.shared.base import AggregateRoot, DomainEvent, Entity
from offline_rag.domain.shared.errors import DomainValidationError, InvariantViolationError
from offline_rag.domain.shared.value_objects import (
    VALID_PRIORITIES,
    MetadataRecord,
    NodeIdentifier,
    ProgressPercentage,
)


class IssueStatus(str, Enum):
    NEW = "new"
    ANALYZING = "analyzing"
    KNOWLEDGE_IDENTIFIED = "knowledge_identified"
    EXECUTOR_IDENTIFIED = "executor_identified"
    SOLUTION_PROPOSED = "solution_proposed"
    IN_PROGRESS = "in_progress"
    AWAITING_DECISION = "awaiting_decision"
    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"
    ARCHIVED = "archived"


ALLOWED_ISSUE_TRANSITIONS: Mapping[IssueStatus, frozenset[IssueStatus]] = MappingProxyType(
    {
        IssueStatus.NEW: frozenset(
            {
                IssueStatus.ANALYZING,
                IssueStatus.KNOWLEDGE_IDENTIFIED,
                IssueStatus.EXECUTOR_IDENTIFIED,
                IssueStatus.SOLUTION_PROPOSED,
                IssueStatus.IN_PROGRESS,
                IssueStatus.AWAITING_DECISION,
                IssueStatus.RESOLVED,
                IssueStatus.UNRESOLVED,
                IssueStatus.ARCHIVED,
            }
        ),
        IssueStatus.ANALYZING: frozenset(
            {
                IssueStatus.KNOWLEDGE_IDENTIFIED,
                IssueStatus.EXECUTOR_IDENTIFIED,
                IssueStatus.SOLUTION_PROPOSED,
                IssueStatus.IN_PROGRESS,
                IssueStatus.AWAITING_DECISION,
                IssueStatus.RESOLVED,
                IssueStatus.UNRESOLVED,
                IssueStatus.ARCHIVED,
            }
        ),
        IssueStatus.KNOWLEDGE_IDENTIFIED: frozenset(
            {
                IssueStatus.ANALYZING,
                IssueStatus.EXECUTOR_IDENTIFIED,
                IssueStatus.SOLUTION_PROPOSED,
                IssueStatus.IN_PROGRESS,
                IssueStatus.AWAITING_DECISION,
                IssueStatus.RESOLVED,
                IssueStatus.UNRESOLVED,
                IssueStatus.ARCHIVED,
            }
        ),
        IssueStatus.EXECUTOR_IDENTIFIED: frozenset(
            {
                IssueStatus.ANALYZING,
                IssueStatus.KNOWLEDGE_IDENTIFIED,
                IssueStatus.SOLUTION_PROPOSED,
                IssueStatus.IN_PROGRESS,
                IssueStatus.AWAITING_DECISION,
                IssueStatus.RESOLVED,
                IssueStatus.UNRESOLVED,
                IssueStatus.ARCHIVED,
            }
        ),
        IssueStatus.SOLUTION_PROPOSED: frozenset(
            {
                IssueStatus.IN_PROGRESS,
                IssueStatus.AWAITING_DECISION,
                IssueStatus.RESOLVED,
                IssueStatus.UNRESOLVED,
                IssueStatus.ARCHIVED,
            }
        ),
        IssueStatus.IN_PROGRESS: frozenset(
            {
                IssueStatus.SOLUTION_PROPOSED,
                IssueStatus.AWAITING_DECISION,
                IssueStatus.RESOLVED,
                IssueStatus.UNRESOLVED,
                IssueStatus.ARCHIVED,
            }
        ),
        IssueStatus.AWAITING_DECISION: frozenset(
            {
                IssueStatus.IN_PROGRESS,
                IssueStatus.SOLUTION_PROPOSED,
                IssueStatus.RESOLVED,
                IssueStatus.UNRESOLVED,
                IssueStatus.ARCHIVED,
            }
        ),
        IssueStatus.RESOLVED: frozenset(
            {
                IssueStatus.IN_PROGRESS,
                IssueStatus.ARCHIVED,
            }
        ),
        IssueStatus.UNRESOLVED: frozenset(
            {
                IssueStatus.ANALYZING,
                IssueStatus.KNOWLEDGE_IDENTIFIED,
                IssueStatus.EXECUTOR_IDENTIFIED,
                IssueStatus.SOLUTION_PROPOSED,
                IssueStatus.IN_PROGRESS,
                IssueStatus.ARCHIVED,
            }
        ),
        IssueStatus.ARCHIVED: frozenset(),
    }
)


@dataclass(frozen=True)
class IssueDecomposedEvent(DomainEvent):
    issue_id: str
    sub_issue_id: str
    relative_order: int


@dataclass(frozen=True)
class IssueStatusTransitionedEvent(DomainEvent):
    issue_id: str
    previous_status: IssueStatus
    new_status: IssueStatus


class SubIssue(Entity):
    def __init__(
        self,
        sub_issue_id: str,
        parent_issue_id: str,
        title: str,
        description: str,
        relative_order: int,
        status: IssueStatus | str = IssueStatus.NEW,
        progress: ProgressPercentage | None = None,
        dependency_sub_issue_ids: Iterable[str] = (),
        metadata: MetadataRecord | None = None,
        linked_knowledge_ids: Iterable[str] = (),
        candidate_executor_ids: Iterable[str] = (),
        proposed_solution: str | None = None,
    ) -> None:
        if not isinstance(sub_issue_id, str) or not sub_issue_id.strip():
            raise DomainValidationError("SubIssue.sub_issue_id cannot be empty.")
        if not isinstance(parent_issue_id, str) or not parent_issue_id.strip():
            raise DomainValidationError("SubIssue.parent_issue_id cannot be empty.")
        if sub_issue_id.strip() == parent_issue_id.strip():
            raise InvariantViolationError("SubIssue cannot be its own parent Issue.")
        if not isinstance(title, str) or not title.strip():
            raise DomainValidationError("SubIssue.title cannot be empty.")
        if not isinstance(description, str) or not description.strip():
            raise DomainValidationError("SubIssue.description cannot be empty.")
        if isinstance(relative_order, bool) or not isinstance(relative_order, int) or relative_order < 1:
            raise DomainValidationError("SubIssue.relative_order must be an integer >= 1.")
        if metadata is not None and not isinstance(metadata, MetadataRecord):
            raise DomainValidationError("SubIssue.metadata must be a MetadataRecord or None.")

        try:
            st = status if isinstance(status, IssueStatus) else IssueStatus(str(status))
        except ValueError as exc:
            raise DomainValidationError(f"Invalid IssueStatus: {status}") from exc

        prog = (
            progress
            if progress is not None
            else (
                ProgressPercentage(100.0)
                if st == IssueStatus.RESOLVED
                else ProgressPercentage(0.0)
            )
        )
        if not isinstance(prog, ProgressPercentage):
            raise DomainValidationError("SubIssue.progress must be a ProgressPercentage.")

        deps = tuple(
            dict.fromkeys(
                d.strip() for d in dependency_sub_issue_ids if isinstance(d, str) and d.strip()
            )
        )
        if sub_issue_id.strip() in deps:
            raise InvariantViolationError(
                f"Cycle detected: SubIssue '{sub_issue_id.strip()}' cannot depend on itself."
            )

        super().__init__(sub_issue_id.strip())
        self._sub_issue_id = sub_issue_id.strip()
        self._parent_issue_id = parent_issue_id.strip()
        self._title = title.strip()
        self._description = description.strip()
        self._relative_order = relative_order
        self._status = st
        self._progress = prog
        self._dependency_sub_issue_ids = deps
        self._metadata = metadata
        self._linked_knowledge_ids = tuple(
            dict.fromkeys(
                k.strip() for k in linked_knowledge_ids if isinstance(k, str) and k.strip()
            )
        )
        self._candidate_executor_ids = tuple(
            dict.fromkeys(
                e.strip() for e in candidate_executor_ids if isinstance(e, str) and e.strip()
            )
        )
        self._proposed_solution = (
            proposed_solution.strip()
            if isinstance(proposed_solution, str) and proposed_solution.strip()
            else None
        )

    @property
    def sub_issue_id(self) -> str:
        return self._sub_issue_id

    @property
    def parent_issue_id(self) -> str:
        return self._parent_issue_id

    @property
    def title(self) -> str:
        return self._title

    @property
    def description(self) -> str:
        return self._description

    @property
    def relative_order(self) -> int:
        return self._relative_order

    @property
    def status(self) -> IssueStatus:
        return self._status

    @property
    def progress(self) -> ProgressPercentage:
        return self._progress

    @property
    def dependency_sub_issue_ids(self) -> tuple[str, ...]:
        return self._dependency_sub_issue_ids

    @property
    def metadata(self) -> MetadataRecord | None:
        return self._metadata

    @property
    def linked_knowledge_ids(self) -> tuple[str, ...]:
        return self._linked_knowledge_ids

    @property
    def candidate_executor_ids(self) -> tuple[str, ...]:
        return self._candidate_executor_ids

    @property
    def proposed_solution(self) -> str | None:
        return self._proposed_solution

    def update_status_and_progress(
        self,
        progress: ProgressPercentage,
        status: IssueStatus | str | None = None,
    ) -> None:
        if not isinstance(progress, ProgressPercentage):
            raise DomainValidationError("progress must be a ProgressPercentage.")
        target: IssueStatus | None = None
        if status is not None:
            try:
                target = status if isinstance(status, IssueStatus) else IssueStatus(str(status))
            except ValueError as exc:
                raise DomainValidationError(f"Invalid IssueStatus: {status}") from exc
        elif progress.is_completed and self._status != IssueStatus.ARCHIVED:
            target = IssueStatus.RESOLVED

        if target is not None and target != self._status:
            if target not in ALLOWED_ISSUE_TRANSITIONS[self._status]:
                raise InvariantViolationError(
                    f"Illegal SubIssue status transition from '{self._status.value}' to '{target.value}'."
                )
            self._status = target
        self._progress = progress


class Issue(AggregateRoot):
    def __init__(
        self,
        issue_id: str,
        node_id: NodeIdentifier,
        title: str,
        description: str,
        metadata: MetadataRecord,
        status: IssueStatus | str = IssueStatus.NEW,
        priority: str = "medium",
        progress: ProgressPercentage | None = None,
        sub_issues: Sequence[SubIssue] = (),
        proposed_solution: str | None = None,
    ) -> None:
        if not isinstance(issue_id, str) or not issue_id.strip():
            raise DomainValidationError("Issue.issue_id cannot be empty.")
        if not isinstance(node_id, NodeIdentifier):
            raise DomainValidationError("Issue.node_id must be a NodeIdentifier.")
        if not isinstance(title, str) or not title.strip():
            raise DomainValidationError("Issue.title cannot be empty.")
        if not isinstance(description, str) or not description.strip():
            raise DomainValidationError("Issue.description cannot be empty.")
        if not isinstance(metadata, MetadataRecord):
            raise DomainValidationError("Issue.metadata must be a MetadataRecord.")
        if metadata.node_id != node_id:
            raise InvariantViolationError(
                f"Issue node_id ({node_id}) must match metadata.node_id ({metadata.node_id})."
            )
        if priority not in VALID_PRIORITIES:
            raise DomainValidationError(f"Invalid Issue priority '{priority}'.")

        try:
            st = status if isinstance(status, IssueStatus) else IssueStatus(str(status))
        except ValueError as exc:
            raise DomainValidationError(f"Invalid IssueStatus: {status}") from exc

        super().__init__(issue_id.strip())
        self._issue_id = issue_id.strip()
        self._node_id = node_id
        self._title = title.strip()
        self._description = description.strip()
        self._metadata = metadata
        self._status = st
        self._priority = priority
        self._progress = progress if progress is not None else ProgressPercentage(0.0)
        self._sub_issues: list[SubIssue] = []
        self._proposed_solution: str | None = (
            proposed_solution.strip()
            if isinstance(proposed_solution, str) and proposed_solution.strip()
            else None
        )

        for sub in sub_issues:
            self._append_sub_issue_unchecked(sub)
        if self._sub_issues:
            self.validate_sub_issue_dag()

    @property
    def issue_id(self) -> str:
        return self._issue_id

    @property
    def node_id(self) -> NodeIdentifier:
        return self._node_id

    @property
    def title(self) -> str:
        return self._title

    @property
    def description(self) -> str:
        return self._description

    @property
    def metadata(self) -> MetadataRecord:
        return self._metadata

    @property
    def status(self) -> IssueStatus:
        return self._status

    @property
    def priority(self) -> str:
        return self._priority

    @property
    def progress(self) -> ProgressPercentage:
        return self._progress

    @property
    def sub_issues(self) -> tuple[SubIssue, ...]:
        return tuple(sorted(self._sub_issues, key=lambda s: s.relative_order))

    @property
    def proposed_solution(self) -> str | None:
        return self._proposed_solution

    def _append_sub_issue_unchecked(self, sub_issue: SubIssue) -> None:
        if not isinstance(sub_issue, SubIssue):
            raise DomainValidationError("sub_issue must be a SubIssue instance.")
        if sub_issue.parent_issue_id != self._issue_id:
            raise InvariantViolationError(
                f"SubIssue '{sub_issue.sub_issue_id}' parent_issue_id "
                f"('{sub_issue.parent_issue_id}') does not match Issue '{self._issue_id}'."
            )
        if any(s.sub_issue_id == sub_issue.sub_issue_id for s in self._sub_issues):
            raise InvariantViolationError(
                f"Duplicate SubIssue ID '{sub_issue.sub_issue_id}' in Issue '{self._issue_id}'."
            )
        if any(s.relative_order == sub_issue.relative_order for s in self._sub_issues):
            raise InvariantViolationError(
                f"Duplicate relative_order {sub_issue.relative_order} in Issue '{self._issue_id}'."
            )
        self._sub_issues.append(sub_issue)
        self.record_event(
            IssueDecomposedEvent(
                issue_id=self._issue_id,
                sub_issue_id=sub_issue.sub_issue_id,
                relative_order=sub_issue.relative_order,
            )
        )

    def add_sub_issue(self, sub_issue: SubIssue) -> None:
        self._append_sub_issue_unchecked(sub_issue)
        try:
            self.validate_sub_issue_dag()
        except BaseException:
            self._sub_issues.pop()
            if self._domain_events:
                self._domain_events.pop()
            raise

    def validate_sub_issue_dag(self) -> tuple[SubIssue, ...]:
        by_id = {s.sub_issue_id: s for s in self._sub_issues}
        in_degree: dict[str, int] = {sid: 0 for sid in by_id}
        dependents: dict[str, list[str]] = {sid: [] for sid in by_id}

        for s in self._sub_issues:
            for dep_id in s.dependency_sub_issue_ids:
                if dep_id not in by_id:
                    raise InvariantViolationError(
                        f"Unknown dangling dependency '{dep_id}' referenced by SubIssue '{s.sub_issue_id}'."
                    )
                in_degree[s.sub_issue_id] += 1
                dependents[dep_id].append(s.sub_issue_id)

        ready = deque(
            sorted(
                (sid for sid, deg in in_degree.items() if deg == 0),
                key=lambda sid: by_id[sid].relative_order,
            )
        )
        ordered: list[SubIssue] = []
        while ready:
            curr_id = ready.popleft()
            ordered.append(by_id[curr_id])
            newly_ready: list[str] = []
            for nxt_id in dependents[curr_id]:
                in_degree[nxt_id] -= 1
                if in_degree[nxt_id] == 0:
                    newly_ready.append(nxt_id)
            for nxt_id in sorted(newly_ready, key=lambda sid: by_id[sid].relative_order):
                ready.append(nxt_id)

        if len(ordered) != len(self._sub_issues):
            raise InvariantViolationError(
                f"Cycle detected in SubIssue dependency graph of Issue '{self._issue_id}'."
            )
        return tuple(ordered)

    def execution_waves(self) -> tuple[tuple[SubIssue, ...], ...]:
        self.validate_sub_issue_dag()
        if not self._sub_issues:
            return ()
        by_id = {s.sub_issue_id: s for s in self._sub_issues}
        in_degree: dict[str, int] = {
            s.sub_issue_id: len(s.dependency_sub_issue_ids) for s in self._sub_issues
        }
        dependents: dict[str, list[str]] = {sid: [] for sid in by_id}
        for s in self._sub_issues:
            for dep_id in s.dependency_sub_issue_ids:
                dependents[dep_id].append(s.sub_issue_id)

        current_layer = sorted(
            (sid for sid, deg in in_degree.items() if deg == 0),
            key=lambda sid: by_id[sid].relative_order,
        )
        waves: list[tuple[SubIssue, ...]] = []
        while current_layer:
            waves.append(tuple(by_id[sid] for sid in current_layer))
            next_layer: list[str] = []
            for sid in current_layer:
                for dep_target in dependents[sid]:
                    in_degree[dep_target] -= 1
                    if in_degree[dep_target] == 0:
                        next_layer.append(dep_target)
            current_layer = sorted(next_layer, key=lambda sid: by_id[sid].relative_order)
        return tuple(waves)

    def transition_to(self, new_status: IssueStatus | str) -> None:
        try:
            target = (
                new_status if isinstance(new_status, IssueStatus) else IssueStatus(str(new_status))
            )
        except ValueError as exc:
            raise DomainValidationError(f"Invalid IssueStatus: {new_status}") from exc

        if target == self._status:
            return
        allowed = ALLOWED_ISSUE_TRANSITIONS[self._status]
        if target not in allowed:
            raise InvariantViolationError(
                f"Illegal IssueStatus transition from '{self._status.value}' to '{target.value}'."
            )
        if target == IssueStatus.RESOLVED:
            incomplete = [
                s.sub_issue_id
                for s in self._sub_issues
                if s.status not in (IssueStatus.RESOLVED, IssueStatus.ARCHIVED)
            ]
            if incomplete:
                raise InvariantViolationError(
                    f"Cannot resolve Issue '{self._issue_id}' while SubIssues remain open: {incomplete}"
                )
            self._progress = ProgressPercentage(100.0)

        prev = self._status
        self._status = target
        self.record_event(
            IssueStatusTransitionedEvent(
                issue_id=self._issue_id,
                previous_status=prev,
                new_status=target,
            )
        )

    def reopen(self, target_status: IssueStatus = IssueStatus.ANALYZING) -> None:
        if self._status != IssueStatus.ARCHIVED:
            raise InvariantViolationError(
                f"Only ARCHIVED issues can be reopened; current status is '{self._status.value}'."
            )
        if target_status == IssueStatus.ARCHIVED:
            raise DomainValidationError("reopen target_status cannot be ARCHIVED.")
        prev = self._status
        self._status = target_status
        self.record_event(
            IssueStatusTransitionedEvent(
                issue_id=self._issue_id,
                previous_status=prev,
                new_status=target_status,
            )
        )

    def propose_solution(self, solution_text: str) -> None:
        if not isinstance(solution_text, str) or not solution_text.strip():
            raise DomainValidationError("solution_text cannot be empty.")
        self._proposed_solution = solution_text.strip()
        if self._status in (
            IssueStatus.NEW,
            IssueStatus.ANALYZING,
            IssueStatus.KNOWLEDGE_IDENTIFIED,
            IssueStatus.EXECUTOR_IDENTIFIED,
        ):
            self.transition_to(IssueStatus.SOLUTION_PROPOSED)

    def recalculate_progress(
        self,
        has_supporting_knowledge: bool = False,
        has_executor_mapping: bool = False,
    ) -> ProgressPercentage:
        if self._status == IssueStatus.RESOLVED:
            self._progress = ProgressPercentage(100.0)
            return self._progress

        score = 0.0
        if self._sub_issues:
            score += 15.0
            avg_sub = sum(s.progress.value for s in self._sub_issues) / len(self._sub_issues)
            score += 0.35 * avg_sub
        if has_supporting_knowledge or self._status == IssueStatus.KNOWLEDGE_IDENTIFIED:
            score += 20.0
        if has_executor_mapping or self._status == IssueStatus.EXECUTOR_IDENTIFIED:
            score += 15.0
        if self._proposed_solution is not None or self._status == IssueStatus.SOLUTION_PROPOSED:
            score += 15.0

        self._progress = ProgressPercentage(min(score, 100.0))
        return self._progress
