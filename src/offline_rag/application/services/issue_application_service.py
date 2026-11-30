from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from offline_rag.application.ports import (
    EmbeddingModelPort,
    LLMModelPort,
    ModelRuntimePort,
    UnitOfWork,
)
from offline_rag.domain.issue import (
    Issue,
    IssueMatchKind,
    IssueSimilarityMatch,
    IssueSimilarityMatcher,
    IssueStatus,
    SubIssue,
)
from offline_rag.domain.model_prompt import ModelRole, PromptAssembler, PromptTaskCategory
from offline_rag.domain.shared.errors import EntityNotFoundError
from offline_rag.domain.shared.value_objects import (
    MetadataRecord,
    NodeIdentifier,
    ProgressPercentage,
)

FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
TRAILING_COMMA_PATTERN = re.compile(r",\s*([}\]])")
FALLBACK_SPLIT_PATTERN = re.compile(r"[؛;\n.!؟?]+")


def parse_llm_json_object(raw_text: str) -> dict[str, Any] | None:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    cleaned = raw_text.strip()
    fence_match = FENCE_PATTERN.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    for candidate in (cleaned, TRAILING_COMMA_PATTERN.sub(r"\1", cleaned)):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


@dataclass(frozen=True)
class IssueCreationResult:
    issue: Issue
    persisted: bool
    similar_matches: tuple[IssueSimilarityMatch, ...]
    suggested_priority: str
    suggested_domain: str


class IssueApplicationService:
    def __init__(
        self,
        uow: UnitOfWork,
        llm_port: LLMModelPort | None = None,
        embedding_port: EmbeddingModelPort | None = None,
        model_runtime: ModelRuntimePort | None = None,
        matcher: IssueSimilarityMatcher | None = None,
    ) -> None:
        self._uow = uow
        self._llm = llm_port
        self._embedding = embedding_port
        self._runtime = model_runtime
        self._matcher = matcher or IssueSimilarityMatcher(embedding_port=embedding_port)

    def _resolve_model_id(self, role: ModelRole, fallback: str) -> str:
        spec = self._uow.models.get_by_role(role)
        return spec.model_id if spec is not None else fallback

    def create_issue_with_analysis(
        self,
        issue_id: str,
        node_id: NodeIdentifier,
        title: str,
        description: str,
        metadata: MetadataRecord,
        priority: str | None = None,
        persist_if_exact_duplicate: bool = True,
    ) -> IssueCreationResult:
        if self._uow.nodes.get_by_id(node_id) is None:
            raise EntityNotFoundError(f"Node '{node_id}' not found.")
        existing_issues = self._uow.issues.list_by_node(node_id)

        emb_model_id = self._resolve_model_id(ModelRole.EMBEDDING, "bge-m3")
        if self._runtime is not None and self._embedding is not None and existing_issues:
            self._runtime.load_model(emb_model_id)
        try:
            matches = self._matcher.match_candidate(
                title=title,
                description=description,
                existing_issues=existing_issues,
                exclude_issue_id=issue_id,
            )
            suggested_prio, suggested_domain = self._matcher.suggest_classification(
                title=title,
                description=description,
                existing_issues=existing_issues,
                default_domain=metadata.domain,
                precomputed_matches=matches,
            )
        finally:
            if self._runtime is not None and self._embedding is not None and existing_issues:
                self._runtime.unload_model(emb_model_id)

        effective_priority = priority or suggested_prio
        issue = Issue(
            issue_id=issue_id,
            node_id=node_id,
            title=title,
            description=description,
            metadata=metadata,
            status=IssueStatus.NEW,
            priority=effective_priority,
        )
        is_exact = any(m.kind == IssueMatchKind.EXACT_DUPLICATE for m in matches)
        if is_exact and not persist_if_exact_duplicate:
            return IssueCreationResult(
                issue=issue,
                persisted=False,
                similar_matches=matches,
                suggested_priority=suggested_prio,
                suggested_domain=suggested_domain,
            )

        with self._uow:
            self._uow.issues.save(issue)
            self._uow.commit()
        return IssueCreationResult(
            issue=issue,
            persisted=True,
            similar_matches=matches,
            suggested_priority=suggested_prio,
            suggested_domain=suggested_domain,
        )

    @staticmethod
    def _deterministic_fallback_sub_issues(issue: Issue) -> list[SubIssue]:
        clauses = [
            c.strip() for c in FALLBACK_SPLIT_PATTERN.split(issue.description) if c.strip()
        ]
        if len(clauses) < 2:
            clauses = [
                f"تحلیل نیازمندی و شواهد: {issue.title}",
                f"طراحی و اعتبارسنجی راه‌حل: {issue.title}",
            ]
        built: list[SubIssue] = []
        for idx, clause in enumerate(clauses[:5], start=1):
            sub_id = f"{issue.issue_id}-SUB-{idx:02d}"
            deps = (f"{issue.issue_id}-SUB-{idx - 1:02d}",) if idx > 1 else ()
            built.append(
                SubIssue(
                    sub_issue_id=sub_id,
                    parent_issue_id=issue.issue_id,
                    title=clause[:80],
                    description=clause,
                    relative_order=idx,
                    dependency_sub_issue_ids=deps,
                    metadata=issue.metadata,
                )
            )
        return built

    @classmethod
    def _normalize_sub_issues(cls, issue: Issue, raw_items: Any) -> list[SubIssue]:
        if not isinstance(raw_items, list) or not raw_items:
            return cls._deterministic_fallback_sub_issues(issue)

        staged: list[tuple[int, str, str, list[Any]]] = []
        used_orders: set[int] = set()
        next_order = 1

        for raw in raw_items:
            while next_order in used_orders:
                next_order += 1
            if isinstance(raw, str) and raw.strip():
                text = raw.strip()
                staged.append((next_order, text[:80], text, []))
                used_orders.add(next_order)
            elif isinstance(raw, Mapping):
                title = str(raw.get("title") or raw.get("name") or "").strip()
                desc = str(raw.get("description") or title).strip()
                if not title:
                    title = desc[:80]
                if not title:
                    continue
                raw_ord = raw.get("relative_order")
                order = (
                    int(raw_ord)
                    if isinstance(raw_ord, int)
                    and not isinstance(raw_ord, bool)
                    and raw_ord >= 1
                    and raw_ord not in used_orders
                    else next_order
                )
                used_orders.add(order)
                raw_deps = raw.get("dependencies") or raw.get("dependency_sub_issue_ids") or []
                deps_list = list(raw_deps) if isinstance(raw_deps, (list, tuple)) else []
                staged.append((order, title, desc, deps_list))

        if not staged:
            return cls._deterministic_fallback_sub_issues(issue)

        staged.sort(key=lambda item: item[0])
        order_to_id = {
            order: f"{issue.issue_id}-SUB-{order:02d}" for order, _, _, _ in staged
        }
        valid_ids = set(order_to_id.values())

        id_to_order = {v: k for k, v in order_to_id.items()}
        raw_graph: list[tuple[int, str, str, list[str]]] = []
        for order, title, desc, raw_deps in staged:
            sub_id = order_to_id[order]
            resolved_deps: list[str] = []
            for d in raw_deps:
                if isinstance(d, int) and not isinstance(d, bool) and d in order_to_id:
                    cand_dep = order_to_id[d]
                else:
                    s_dep = str(d).strip()
                    if s_dep.isdigit() and int(s_dep) in order_to_id:
                        cand_dep = order_to_id[int(s_dep)]
                    else:
                        cand_dep = s_dep
                if cand_dep in valid_ids and cand_dep != sub_id and cand_dep not in resolved_deps:
                    resolved_deps.append(cand_dep)
            raw_graph.append((order, title, desc, resolved_deps))

        def _build_list(use_forward_only: bool) -> list[SubIssue]:
            return [
                SubIssue(
                    sub_issue_id=order_to_id[ord_val],
                    parent_issue_id=issue.issue_id,
                    title=ttl,
                    description=dsc,
                    relative_order=ord_val,
                    dependency_sub_issue_ids=tuple(
                        dep for dep in deps if (not use_forward_only or id_to_order[dep] < ord_val)
                    ),
                    metadata=issue.metadata,
                )
                for ord_val, ttl, dsc, deps in raw_graph
            ]

        candidates = _build_list(use_forward_only=False)
        try:
            probe = Issue(
                issue_id=issue.issue_id,
                node_id=issue.node_id,
                title=issue.title,
                description=issue.description,
                metadata=issue.metadata,
                sub_issues=candidates,
            )
            return list(probe.validate_sub_issue_dag())
        except Exception:
            safe = _build_list(use_forward_only=True)
            probe_safe = Issue(
                issue_id=issue.issue_id,
                node_id=issue.node_id,
                title=issue.title,
                description=issue.description,
                metadata=issue.metadata,
                sub_issues=safe,
            )
            return list(probe_safe.validate_sub_issue_dag())

    def decompose_issue_with_llm(self, issue_id: str) -> Issue:
        issue = self._uow.issues.get_by_id(issue_id)
        if issue is None:
            raise EntityNotFoundError(f"Issue '{issue_id}' not found.")

        chunks = self._uow.knowledge.list_active_chunks_by_node(issue.node_id)[:5]
        related_knowledge = (
            "\n".join(f"[{c.citation_reference}] {c.text[:240]}" for c in chunks)
            if chunks
            else "دانش ثبت‌شده مرتبطی در گره یافت نشد."
        )

        parsed_obj: dict[str, Any] | None = None
        if self._llm is not None:
            assembler = PromptAssembler(self._uow.prompts)
            assembled = assembler.assemble(
                task_type=PromptTaskCategory.ISSUE_DECOMPOSITION,
                variables={
                    "node_id": str(issue.node_id),
                    "issue_description": f"{issue.title}\n{issue.description}",
                    "related_knowledge": related_knowledge,
                },
            )
            llm_model_id = self._resolve_model_id(ModelRole.LLM, "diba-base")
            if self._runtime is not None:
                self._runtime.load_model(llm_model_id)
            try:
                raw_resp = self._llm.generate(
                    system_prompt=assembled.system_message,
                    user_prompt=assembled.user_message,
                    temperature=0.0,
                    max_tokens=768,
                )
            finally:
                if self._runtime is not None:
                    self._runtime.unload_model(llm_model_id)
            parsed_obj = parse_llm_json_object(raw_resp)

        raw_subs = parsed_obj.get("sub_issues") if parsed_obj is not None else None
        candidates = self._normalize_sub_issues(issue, raw_subs)

        existing_orders = {s.relative_order for s in issue.sub_issues}
        existing_ids = {s.sub_issue_id for s in issue.sub_issues}
        for sub in candidates:
            if sub.sub_issue_id in existing_ids or sub.relative_order in existing_orders:
                continue
            issue.add_sub_issue(sub)

        if issue.status == IssueStatus.NEW:
            issue.transition_to(IssueStatus.ANALYZING)
        issue.recalculate_progress(has_supporting_knowledge=bool(chunks))

        with self._uow:
            self._uow.issues.save(issue)
            self._uow.commit()
        return issue

    def compare_sub_issues(
        self, node_id: NodeIdentifier, title: str, description: str
    ) -> tuple[IssueSimilarityMatch, ...]:
        existing = self._uow.issues.list_by_node(node_id)
        return self._matcher.match_candidate(title, description, existing)

    def update_sub_issue_progress(
        self,
        issue_id: str,
        sub_issue_id: str,
        progress: ProgressPercentage,
        status: IssueStatus | None = None,
    ) -> Issue:
        issue = self._uow.issues.get_by_id(issue_id)
        if issue is None:
            raise EntityNotFoundError(f"Issue '{issue_id}' not found.")
        target_sub = next(
            (s for s in issue.sub_issues if s.sub_issue_id == sub_issue_id), None
        )
        if target_sub is None:
            raise EntityNotFoundError(
                f"SubIssue '{sub_issue_id}' not found under Issue '{issue_id}'."
            )
        target_sub.update_status_and_progress(progress=progress, status=status)
        has_knw = bool(self._uow.knowledge.list_active_chunks_by_node(issue.node_id))
        issue.recalculate_progress(has_supporting_knowledge=has_knw)

        with self._uow:
            self._uow.issues.save(issue)
            self._uow.commit()
        return issue

    def recalculate_issue_progress(
        self,
        issue_id: str,
        has_supporting_knowledge: bool | None = None,
        has_executor_mapping: bool = False,
    ) -> Issue:
        issue = self._uow.issues.get_by_id(issue_id)
        if issue is None:
            raise EntityNotFoundError(f"Issue '{issue_id}' not found.")
        knw_flag = (
            has_supporting_knowledge
            if has_supporting_knowledge is not None
            else bool(self._uow.knowledge.list_active_chunks_by_node(issue.node_id))
        )
        issue.recalculate_progress(
            has_supporting_knowledge=knw_flag,
            has_executor_mapping=has_executor_mapping,
        )
        with self._uow:
            self._uow.issues.save(issue)
            self._uow.commit()
        return issue


__all__ = [
    "IssueApplicationService",
    "IssueCreationResult",
    "parse_llm_json_object",
]
