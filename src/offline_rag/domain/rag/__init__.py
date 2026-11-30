from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from offline_rag.domain.knowledge.entities import KnowledgeChunk
from offline_rag.domain.shared.errors import DomainValidationError, InvariantViolationError
from offline_rag.domain.shared.value_objects import (
    NodeIdentifier,
    RetrievalQuery,
    SimilarityScore,
    compute_persian_token_similarity,
)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: KnowledgeChunk
    similarity: SimilarityScore

    def __post_init__(self) -> None:
        if not isinstance(self.chunk, KnowledgeChunk):
            raise DomainValidationError("RetrievedChunk.chunk must be a KnowledgeChunk.")
        if not isinstance(self.similarity, SimilarityScore):
            raise DomainValidationError("RetrievedChunk.similarity must be a SimilarityScore.")


@dataclass(frozen=True)
class RAGContextPackage:
    query: RetrievalQuery
    retrieved_chunks: tuple[RetrievedChunk, ...]
    max_context_chars: int = 4800
    allowed_node_ids: tuple[NodeIdentifier, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.query, RetrievalQuery):
            raise DomainValidationError("RAGContextPackage.query must be a RetrievalQuery.")
        if self.max_context_chars <= 0:
            raise DomainValidationError("RAGContextPackage.max_context_chars must be > 0.")

        allowed = (
            tuple(self.allowed_node_ids)
            if self.allowed_node_ids
            else (self.query.requesting_node_id,)
        )
        chunks = tuple(self.retrieved_chunks)
        for rc in chunks:
            chunk_node = rc.chunk.inherited_metadata.node_id
            if chunk_node not in allowed:
                raise InvariantViolationError(
                    f"Node boundary violation: chunk '{rc.chunk.chunk_id}' belongs to node "
                    f"'{chunk_node}', but query is scoped to '{allowed}'."
                )
        object.__setattr__(self, "allowed_node_ids", allowed)
        object.__setattr__(self, "retrieved_chunks", chunks)

    @property
    def is_empty(self) -> bool:
        return len(self.retrieved_chunks) == 0

    @property
    def source_references(self) -> tuple[str, ...]:
        refs: list[str] = []
        for rc in self.retrieved_chunks:
            ref = rc.chunk.citation_reference
            if ref not in refs:
                refs.append(ref)
        return tuple(refs)

    def format_context_text(self) -> str:
        blocks: list[str] = []
        current_len = 0
        for rc in self.retrieved_chunks:
            block = StructureAwareContextPacker.format_chunk_block(rc.chunk)
            sep = 1 if blocks else 0
            if current_len + sep + len(block) > self.max_context_chars:
                break
            blocks.append(block)
            current_len += sep + len(block)
        return "\n".join(blocks)


@dataclass(frozen=True)
class RAGResponse:
    query: RetrievalQuery
    answer_text: str
    source_references: tuple[str, ...] = ()
    uncertainty_declared: bool = False
    uncertainty_reason: str | None = None
    suggested_issue_ids: tuple[str, ...] = field(default_factory=tuple)
    suggested_executor_ids: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.query, RetrievalQuery):
            raise DomainValidationError("RAGResponse.query must be a RetrievalQuery.")
        if not isinstance(self.answer_text, str) or not self.answer_text.strip():
            raise DomainValidationError("RAGResponse.answer_text cannot be empty.")
        refs = tuple(r.strip() for r in self.source_references if isinstance(r, str) and r.strip())
        if not refs and not self.uncertainty_declared:
            raise InvariantViolationError(
                "RAGResponse without source_references must explicitly declare uncertainty."
            )
        object.__setattr__(self, "answer_text", self.answer_text.strip())
        object.__setattr__(self, "source_references", refs)
        object.__setattr__(self, "suggested_issue_ids", tuple(self.suggested_issue_ids))
        object.__setattr__(self, "suggested_executor_ids", tuple(self.suggested_executor_ids))


class HybridRanker:
    @staticmethod
    def fuse(
        vector_hits: Sequence[RetrievedChunk],
        lexical_hits: Sequence[RetrievedChunk],
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> tuple[RetrievedChunk, ...]:
        if top_k <= 0:
            raise DomainValidationError("HybridRanker.fuse top_k must be > 0.")
        if rrf_k <= 0:
            raise DomainValidationError("HybridRanker.fuse rrf_k must be > 0.")

        chunks_by_id: dict[str, KnowledgeChunk] = {}
        rrf_scores: dict[str, float] = {}
        best_raw_sim: dict[str, float] = {}

        for rank, rc in enumerate(vector_hits, start=1):
            cid = rc.chunk.chunk_id
            chunks_by_id[cid] = rc.chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))
            best_raw_sim[cid] = max(best_raw_sim.get(cid, 0.0), rc.similarity.value)

        for rank, rc in enumerate(lexical_hits, start=1):
            cid = rc.chunk.chunk_id
            chunks_by_id[cid] = rc.chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))
            best_raw_sim[cid] = max(best_raw_sim.get(cid, 0.0), rc.similarity.value)

        if not rrf_scores:
            return ()

        max_possible = 2.0 / (rrf_k + 1)
        ranked_ids = sorted(
            rrf_scores.keys(),
            key=lambda cid: (rrf_scores[cid], best_raw_sim[cid]),
            reverse=True,
        )[:top_k]

        return tuple(
            RetrievedChunk(
                chunk=chunks_by_id[cid],
                similarity=SimilarityScore(
                    round(
                        min(
                            1.0,
                            0.5 * (rrf_scores[cid] / max_possible) + 0.5 * best_raw_sim[cid],
                        ),
                        6,
                    )
                ),
            )
            for cid in ranked_ids
        )


class StructureAwareContextPacker:
    def __init__(
        self,
        max_context_chars: int = 4800,
        overlap_dedup_threshold: float = 0.90,
    ) -> None:
        if max_context_chars <= 0:
            raise DomainValidationError("max_context_chars must be > 0.")
        self._max_context_chars = max_context_chars
        self._overlap_dedup_threshold = overlap_dedup_threshold

    @property
    def max_context_chars(self) -> int:
        return self._max_context_chars

    @staticmethod
    def format_chunk_block(chunk: KnowledgeChunk) -> str:
        ref = f"[{chunk.citation_reference}]"
        if chunk.heading_path:
            headings = " > ".join(chunk.heading_path)
            return f"{ref} ({headings}) {chunk.text}"
        return f"{ref} {chunk.text}"

    def pack(
        self,
        query: RetrievalQuery,
        candidates: Sequence[RetrievedChunk],
        allowed_node_ids: Sequence[NodeIdentifier] = (),
    ) -> tuple[RAGContextPackage, str]:
        selected: list[RetrievedChunk] = []
        blocks: list[str] = []
        current_len = 0

        for rc in candidates:
            is_dup = any(
                existing.chunk.normalized_text == rc.chunk.normalized_text
                or (
                    existing.chunk.source_item_id == rc.chunk.source_item_id
                    and compute_persian_token_similarity(existing.chunk.text, rc.chunk.text)
                    >= self._overlap_dedup_threshold
                )
                for existing in selected
            )
            if is_dup:
                continue

            block = self.format_chunk_block(rc.chunk)
            sep = 1 if blocks else 0
            if current_len + sep + len(block) > self._max_context_chars:
                continue

            selected.append(rc)
            blocks.append(block)
            current_len += sep + len(block)

        pkg = RAGContextPackage(
            query=query,
            retrieved_chunks=tuple(selected),
            max_context_chars=self._max_context_chars,
            allowed_node_ids=tuple(allowed_node_ids),
        )
        return pkg, "\n".join(blocks)


class CitationFirewall:
    @staticmethod
    def enforce(
        context_package: RAGContextPackage,
        answer_text: str,
        raw_citations: Iterable[str],
        uncertainty_declared: bool = False,
        uncertainty_reason: str | None = None,
        suggested_issue_ids: Iterable[str] = (),
        suggested_executor_ids: Iterable[str] = (),
    ) -> RAGResponse:
        allowed_set = set(context_package.source_references)
        valid_refs: list[str] = []
        for raw_ref in raw_citations:
            if not isinstance(raw_ref, str):
                continue
            cleaned = raw_ref.strip().strip("[]").strip()
            if cleaned in allowed_set and cleaned not in valid_refs:
                valid_refs.append(cleaned)

        final_uncertainty = bool(uncertainty_declared)
        final_reason = (
            uncertainty_reason.strip()
            if isinstance(uncertainty_reason, str) and uncertainty_reason.strip()
            else None
        )
        if not valid_refs:
            final_uncertainty = True
            if final_reason is None:
                final_reason = (
                    "هیچ استناد معتبری منطبق با قطعات بازیابی‌شده در خروجی مدل یافت نشد."
                )

        return RAGResponse(
            query=context_package.query,
            answer_text=answer_text,
            source_references=tuple(valid_refs),
            uncertainty_declared=final_uncertainty,
            uncertainty_reason=final_reason,
            suggested_issue_ids=tuple(suggested_issue_ids),
            suggested_executor_ids=tuple(suggested_executor_ids),
        )


__all__ = [
    "CitationFirewall",
    "HybridRanker",
    "NodeIdentifier",
    "RAGContextPackage",
    "RAGResponse",
    "RetrievalQuery",
    "RetrievedChunk",
    "SimilarityScore",
    "StructureAwareContextPacker",
]
