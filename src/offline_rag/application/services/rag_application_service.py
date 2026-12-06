from __future__ import annotations

import json
from uuid import uuid4

from offline_rag.application.ports import (
    EmbeddingModelPort,
    LLMModelPort,
    ModelRuntimePort,
    UnitOfWork,
    VectorIndexPort,
)
from offline_rag.application.services import (
    HierarchyApplicationService,
    KnowledgeApplicationService,
)
from offline_rag.application.services.issue_application_service import parse_llm_json_object
from offline_rag.domain.issue import IssueSimilarityMatcher
from offline_rag.domain.knowledge import KnowledgeItem
from offline_rag.domain.model_prompt import ModelRole, PromptAssembler, PromptTaskCategory
from offline_rag.domain.rag import (
    CitationFirewall,
    HybridRanker,
    RAGResponse,
    RetrievalQuery,
    StructureAwareContextPacker,
)
from offline_rag.domain.shared.base import utc_now
from offline_rag.domain.shared.errors import InvariantViolationError
from offline_rag.domain.shared.value_objects import CONFIDENTIALITY_RANK, NodeIdentifier


class RAGApplicationService:
    def __init__(
        self,
        uow: UnitOfWork,
        vector_index: VectorIndexPort,
        embedding_port: EmbeddingModelPort,
        llm_port: LLMModelPort,
        model_runtime: ModelRuntimePort | None = None,
        max_context_chars: int = 4800,
    ) -> None:
        self._uow = uow
        self._vector_index = vector_index
        self._embedding = embedding_port
        self._llm = llm_port
        self._runtime = model_runtime
        self._packer = StructureAwareContextPacker(max_context_chars=max_context_chars)
        self._issue_matcher = IssueSimilarityMatcher(embedding_port=None)

    def _resolve_model_id(self, role: ModelRole, fallback: str) -> str:
        spec = self._uow.models.get_by_role(role)
        return spec.model_id if spec is not None else fallback

    def _find_suggested_issues(self, node_id: NodeIdentifier, query_text: str) -> tuple[str, ...]:
        issues = self._uow.issues.list_by_node(node_id)
        if not issues:
            return ()
        matches = self._issue_matcher.match_candidate(
            title=query_text,
            description="",
            existing_issues=issues,
        )
        return tuple(m.existing_issue_id for m in matches[:3])

    def _record_audit_run(
        self,
        query: RetrievalQuery,
        allowed_nodes: tuple[NodeIdentifier, ...],
        retrieved_refs: tuple[str, ...],
        response: RAGResponse,
        *,
        model_id: str | None = None,
        prompt_id: str | None = None,
        prompt_version: str | None = None,
    ) -> None:
        recorder = getattr(self._uow, "record_operational_row", None)
        if recorder is None:
            return
        with self._uow:
            recorder(
                "rag_runs",
                {
                    "run_id": f"RAG-{uuid4().hex[:12]}",
                    "requesting_node_id": str(query.requesting_node_id),
                    "query_text": query.raw_text,
                    "allowed_nodes_json": json.dumps([str(n) for n in allowed_nodes]),
                    "retrieved_citations_json": json.dumps(list(retrieved_refs), ensure_ascii=False),
                    "answer_text": response.answer_text,
                    "uncertainty_declared": int(response.uncertainty_declared),
                    "uncertainty_reason": response.uncertainty_reason,
                    "suggested_issue_ids_json": json.dumps(
                        list(response.suggested_issue_ids), ensure_ascii=False
                    ),
                    "suggested_executor_ids_json": json.dumps(
                        list(response.suggested_executor_ids), ensure_ascii=False
                    ),
                    "model_id": model_id,
                    "prompt_id": prompt_id,
                    "prompt_version": prompt_version,
                    "created_at": utc_now().isoformat(),
                },
            )
            self._uow.commit()

    def answer_query(self, query: RetrievalQuery) -> RAGResponse:
        hierarchy = HierarchyApplicationService(self._uow)
        allowed_nodes = hierarchy.resolve_readable_knowledge_node_ids(query.requesting_node_id)
        req_node = self._uow.nodes.get_by_id(query.requesting_node_id)
        eff_query = query
        if (
            req_node is not None
            and CONFIDENTIALITY_RANK[query.max_confidentiality]
            > CONFIDENTIALITY_RANK[req_node.confidentiality]
        ):
            eff_query = RetrievalQuery(
                raw_text=query.raw_text,
                requesting_node_id=query.requesting_node_id,
                top_k=query.top_k,
                domain_filter=query.domain_filter,
                max_confidentiality=req_node.confidentiality,
                metadata_filters=query.metadata_filters,
                min_similarity=query.min_similarity,
            )

        emb_model_id = self._resolve_model_id(ModelRole.EMBEDDING, "bge-m3")
        if self._runtime is not None:
            self._runtime.load_model(emb_model_id)
        try:
            q_vec = self._embedding.embed_text(eff_query.normalized_text)
            vec_hits = self._vector_index.search(
                eff_query, q_vec, allowed_node_ids=allowed_nodes
            )
            lex_hits = self._vector_index.lexical_search(
                eff_query, allowed_node_ids=allowed_nodes
            )
            fused = HybridRanker.fuse(vec_hits, lex_hits, top_k=eff_query.top_k)
        finally:
            if self._runtime is not None:
                self._runtime.unload_model(emb_model_id)

        suggested_issues = self._find_suggested_issues(
            eff_query.requesting_node_id, eff_query.raw_text
        )

        context_pkg, context_text = self._packer.pack(
            query=eff_query,
            candidates=fused,
            allowed_node_ids=allowed_nodes,
        )
        if context_pkg.is_empty or not context_text.strip():
            abstain = RAGResponse(
                query=eff_query,
                answer_text="دانش مجاز و کافی در محدوده این گره برای پاسخ به پرسش یافت نشد.",
                source_references=(),
                uncertainty_declared=True,
                uncertainty_reason="هیچ قطعه دانش مرتبطی در محدوده دسترسی گره یافت نشد.",
                suggested_issue_ids=suggested_issues,
            )
            self._record_audit_run(eff_query, allowed_nodes, (), abstain)
            return abstain

        assembler = PromptAssembler(self._uow.prompts)
        assembled = assembler.assemble(
            task_type=PromptTaskCategory.QA,
            variables={
                "node_scope": ",".join(str(n) for n in allowed_nodes),
                "context": context_text,
                "query": eff_query.raw_text,
            },
        )

        llm_model_id = self._resolve_model_id(ModelRole.LLM, "diba-base")
        if self._runtime is not None:
            self._runtime.load_model(llm_model_id)
        try:
            raw_llm = self._llm.generate(
                system_prompt=assembled.system_message,
                user_prompt=assembled.user_message,
                temperature=0.0,
                max_tokens=512,
            )
        finally:
            if self._runtime is not None:
                self._runtime.unload_model(llm_model_id)

        parsed = parse_llm_json_object(raw_llm)
        if parsed is not None:
            ans_text = str(parsed.get("answer") or "").strip() or raw_llm.strip()
            raw_refs = parsed.get("source_references")
            citations = list(raw_refs) if isinstance(raw_refs, (list, tuple)) else []
            unc_flag = bool(parsed.get("uncertainty_declared", False))
            unc_reason_raw = parsed.get("uncertainty_reason")
            unc_reason = str(unc_reason_raw).strip() if unc_reason_raw else None
        else:
            ans_text = raw_llm.strip() or "پاسخ معتبری از مدل دریافت نشد."
            citations = []
            unc_flag = True
            unc_reason = "خروجی مدل در قالب JSON مورد انتظار نبود."

        validated = CitationFirewall.enforce(
            context_package=context_pkg,
            answer_text=ans_text,
            raw_citations=citations,
            uncertainty_declared=unc_flag,
            uncertainty_reason=unc_reason,
            suggested_issue_ids=suggested_issues,
        )
        self._record_audit_run(
            eff_query,
            allowed_nodes,
            context_pkg.source_references,
            validated,
            model_id=llm_model_id,
            prompt_id=assembled.prompt_id,
            prompt_version=assembled.version.tag,
        )
        return validated

    def promote_response_to_knowledge(
        self,
        item_id: str,
        title: str,
        response: RAGResponse,
        domain: str,
        confidentiality: str | None = None,
        related_issue_id: str | None = None,
    ) -> KnowledgeItem:
        if response.uncertainty_declared and not response.source_references:
            raise InvariantViolationError(
                "Cannot promote an ungrounded abstention RAGResponse to KnowledgeItem."
            )
        owner_node_id = response.query.requesting_node_id
        owner_node = self._uow.nodes.get_by_id(owner_node_id)
        eff_conf = confidentiality or (
            owner_node.confidentiality if owner_node is not None else response.query.max_confidentiality
        )
        item = KnowledgeItem.from_generated_answer(
            item_id=item_id,
            title=title,
            answer_text=response.answer_text,
            owner_node_id=owner_node_id,
            domain=domain,
            source_citations=response.source_references,
            confidentiality=eff_conf,
            related_issue_id=related_issue_id,
        )
        k_svc = KnowledgeApplicationService(
            uow=self._uow,
            vector_index=self._vector_index,
            embedding_port=self._embedding,
        )
        return k_svc.register_knowledge_item(item)


__all__ = ["RAGApplicationService"]
