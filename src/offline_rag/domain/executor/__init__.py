"""Executor Management Bounded Context: Executor Profile, Expertise, and Repository."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

from offline_rag.domain.shared.base import AggregateRoot, DomainEvent
from offline_rag.domain.shared.errors import DomainValidationError
from offline_rag.domain.shared.value_objects import NodeIdentifier, normalize_persian_text


class ExecutorType(str, Enum):
    """Organizational granularity of an Executor (Section 5.2)."""

    INDIVIDUAL = "individual"
    TEAM = "team"
    UNIT = "unit"
    ORGANIZATIONAL_CAPABILITY = "organizational_capability"


class ExecutorAvailability(str, Enum):
    """Availability status of an Executor (Section 13.2)."""

    AVAILABLE = "available"
    PARTIALLY_AVAILABLE = "partially_available"
    BUSY = "busy"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class ExecutorProfileUpdatedEvent(DomainEvent):
    """Emitted when an Executor profile, tags, or links are updated."""

    executor_id: str
    node_id: NodeIdentifier
    change_summary: str


def _parse_enum(value: AnyEnum | str, enum_cls: type[AnyEnum], field_name: str):  # type: ignore[valid-type]
    if isinstance(value, enum_cls):
        return value
    if not isinstance(value, str) or not value.strip():
        raise DomainValidationError(f"{field_name} cannot be empty.")
    try:
        return enum_cls(value.strip().lower())
    except ValueError as exc:
        allowed = [e.value for e in enum_cls]
        raise DomainValidationError(
            f"Invalid {field_name} '{value}'. Allowed: {allowed}"
        ) from exc


def _dedup_persian_terms(items: Iterable[str]) -> list[str]:
    return list(
        dict.fromkeys(
            norm
            for raw in items
            if isinstance(raw, str) and (norm := normalize_persian_text(raw))
        )
    )


def _dedup_ids(items: Iterable[str]) -> list[str]:
    return list(
        dict.fromkeys(raw.strip() for raw in items if isinstance(raw, str) and raw.strip())
    )


class Executor(AggregateRoot):
    """Aggregate Root representing an individual, team, or unit capable of addressing Issues (Section 13.2)."""

    def __init__(
        self,
        executor_id: str,
        name: str,
        node_id: NodeIdentifier,
        organizational_role: str,
        expertise_domains: Iterable[str],
        past_project_ids: Iterable[str] = (),
        authored_knowledge_ids: Iterable[str] = (),
        availability_status: ExecutorAvailability | str = ExecutorAvailability.AVAILABLE,
        metadata: Mapping[str, str] | None = None,
        executor_type: ExecutorType | str = ExecutorType.INDIVIDUAL,
        technical_tags: Iterable[str] = (),
        past_issue_ids: Iterable[str] = (),
    ) -> None:
        if not isinstance(executor_id, str) or not executor_id.strip():
            raise DomainValidationError("Executor.executor_id cannot be empty.")
        if not isinstance(name, str) or not name.strip():
            raise DomainValidationError("Executor.name cannot be empty.")
        if not isinstance(node_id, NodeIdentifier):
            raise DomainValidationError("Executor.node_id must be a NodeIdentifier.")
        if not isinstance(organizational_role, str) or not organizational_role.strip():
            raise DomainValidationError("Executor.organizational_role cannot be empty.")

        cleaned_domains = _dedup_persian_terms(expertise_domains)
        if not cleaned_domains:
            raise DomainValidationError(
                f"Executor '{executor_id}' must have at least one expertise domain."
            )

        parsed_type = _parse_enum(executor_type, ExecutorType, "Executor.executor_type")
        parsed_avail = _parse_enum(
            availability_status, ExecutorAvailability, "Executor.availability_status"
        )

        super().__init__(executor_id.strip())
        self._executor_id = executor_id.strip()
        self._name = name.strip()
        self._node_id = node_id
        self._organizational_role = organizational_role.strip()
        self._executor_type: ExecutorType = parsed_type
        self._expertise_domains: list[str] = cleaned_domains
        self._technical_tags: list[str] = _dedup_persian_terms(technical_tags)
        self._past_project_ids: list[str] = _dedup_ids(past_project_ids)
        self._authored_knowledge_ids: list[str] = _dedup_ids(authored_knowledge_ids)
        self._past_issue_ids: list[str] = _dedup_ids(past_issue_ids)
        self._availability_status: ExecutorAvailability = parsed_avail
        self._metadata: Mapping[str, str] = MappingProxyType(
            {str(k): str(v) for k, v in metadata.items()} if metadata else {}
        )

    @property
    def executor_id(self) -> str:
        return self._executor_id

    @property
    def name(self) -> str:
        return self._name

    @property
    def node_id(self) -> NodeIdentifier:
        return self._node_id

    @property
    def organizational_role(self) -> str:
        return self._organizational_role

    @property
    def executor_type(self) -> ExecutorType:
        return self._executor_type

    @property
    def expertise_domains(self) -> tuple[str, ...]:
        return tuple(self._expertise_domains)

    @property
    def technical_tags(self) -> tuple[str, ...]:
        return tuple(self._technical_tags)

    @property
    def past_project_ids(self) -> tuple[str, ...]:
        return tuple(self._past_project_ids)

    @property
    def authored_knowledge_ids(self) -> tuple[str, ...]:
        return tuple(self._authored_knowledge_ids)

    @property
    def past_issue_ids(self) -> tuple[str, ...]:
        return tuple(self._past_issue_ids)

    @property
    def availability_status(self) -> ExecutorAvailability:
        return self._availability_status

    @property
    def metadata(self) -> Mapping[str, str]:
        return self._metadata

    def _record_profile_update(self, summary: str) -> None:
        self.record_event(
            ExecutorProfileUpdatedEvent(
                executor_id=self._executor_id,
                node_id=self._node_id,
                change_summary=summary,
            )
        )

    def matches_expertise(self, query_domain: str) -> bool:
        target = normalize_persian_text(query_domain).lower()
        if not target:
            return False
        pool = (*self._expertise_domains, *self._technical_tags)
        return any(target in term.lower() or term.lower() in target for term in pool)

    def add_expertise(self, domain: str) -> None:
        cleaned = normalize_persian_text(domain)
        if not cleaned:
            raise DomainValidationError("Expertise domain cannot be empty.")
        if cleaned not in self._expertise_domains:
            self._expertise_domains.append(cleaned)
            self._record_profile_update(f"added expertise '{cleaned}'")

    def add_technical_tag(self, tag: str) -> None:
        cleaned = normalize_persian_text(tag)
        if not cleaned:
            raise DomainValidationError("Technical tag cannot be empty.")
        if cleaned not in self._technical_tags:
            self._technical_tags.append(cleaned)
            self._record_profile_update(f"added technical tag '{cleaned}'")

    def _link_id(self, target_list: list[str], entity_id: str, label: str) -> None:
        if not isinstance(entity_id, str) or not entity_id.strip():
            raise DomainValidationError(f"{label} cannot be empty.")
        cleaned = entity_id.strip()
        if cleaned not in target_list:
            target_list.append(cleaned)
            self._record_profile_update(f"linked {label} '{cleaned}'")

    def link_past_project(self, project_id: str) -> None:
        self._link_id(self._past_project_ids, project_id, "project_id")

    def link_authored_knowledge(self, knowledge_item_id: str) -> None:
        self._link_id(self._authored_knowledge_ids, knowledge_item_id, "knowledge_item_id")

    def link_past_issue(self, issue_id: str) -> None:
        self._link_id(self._past_issue_ids, issue_id, "issue_id")

    def update_profile(
        self,
        *,
        name: str | None = None,
        organizational_role: str | None = None,
        executor_type: ExecutorType | str | None = None,
        availability_status: ExecutorAvailability | str | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        changed: list[str] = []
        if name is not None:
            if not isinstance(name, str) or not name.strip():
                raise DomainValidationError("Executor.name cannot be empty.")
            self._name = name.strip()
            changed.append("name")
        if organizational_role is not None:
            if not isinstance(organizational_role, str) or not organizational_role.strip():
                raise DomainValidationError("Executor.organizational_role cannot be empty.")
            self._organizational_role = organizational_role.strip()
            changed.append("organizational_role")
        if executor_type is not None:
            self._executor_type = _parse_enum(
                executor_type, ExecutorType, "Executor.executor_type"
            )
            changed.append("executor_type")
        if availability_status is not None:
            self._availability_status = _parse_enum(
                availability_status, ExecutorAvailability, "Executor.availability_status"
            )
            changed.append("availability_status")
        if metadata is not None:
            merged = dict(self._metadata)
            merged.update({str(k): str(v) for k, v in metadata.items()})
            self._metadata = MappingProxyType(merged)
            changed.append("metadata")
        if changed:
            self._record_profile_update(f"updated {', '.join(changed)}")


class ExecutorRepository(ABC):
    """Abstract repository for Executor aggregates."""

    @abstractmethod
    def save(self, executor: Executor) -> None:
        """Persist or update an Executor."""

    @abstractmethod
    def get_by_id(self, executor_id: str) -> Executor | None:
        """Retrieve an Executor by identifier."""

    @abstractmethod
    def list_by_node(self, node_id: NodeIdentifier) -> Sequence[Executor]:
        """List all Executors belonging to an organizational Node."""

    @abstractmethod
    def find_by_expertise(
        self, domain_keyword: str, node_id: NodeIdentifier | None = None
    ) -> Sequence[Executor]:
        """Find Executors matching an expertise keyword (optionally scoped to a Node)."""


__all__ = [
    "Executor",
    "ExecutorAvailability",
    "ExecutorProfileUpdatedEvent",
    "ExecutorRepository",
    "ExecutorType",
]
