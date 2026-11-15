"""Knowledge deduplication application service (Phase 5 - Section 7.7).

Detects exact duplicates (via ``ExactDuplicateDetector`` and normalized Persian text),
near-duplicates, partial overlaps (via batch embedding cosine similarity), and
metadata divergence between a candidate KnowledgeItem version and existing
KnowledgeItems of the same Node.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from offline_rag.application.ports import EmbeddingModelPort, UnitOfWork
from offline_rag.domain.knowledge.deduplication import (
    DuplicateDetectionResult,
    DuplicateKind,
    DuplicateMatch,
    ExactDuplicateDetector,
)
from offline_rag.domain.knowledge.entities import KnowledgeChunk
from offline_rag.domain.shared.errors import InvalidValueObjectError
from offline_rag.domain.shared.value_objects import (
    MetadataRecord,
    NodeIdentifier,
    SimilarityScore,
)


@dataclass(frozen=True)
class DeduplicationPolicy:
    """Configurable thresholds and bounds for near-duplicate/overlap detection."""

    near_duplicate_threshold: float = 0.92
    overlap_threshold: float = 0.80
    max_candidates_per_node: int = 200

    def __post_init__(self) -> None:
        if not (0.0 <= self.overlap_threshold < self.near_duplicate_threshold <= 1.0):
            raise InvalidValueObjectError(
                "DeduplicationPolicy requires 0 <= overlap_threshold < "
                "near_duplicate_threshold <= 1."
            )
        if self.max_candidates_per_node <= 0:
            raise InvalidValueObjectError(
                "DeduplicationPolicy.max_candidates_per_node must be > 0."
            )


class KnowledgeDeduplicationService:
    """Detect exact/near duplicates and overlaps against a Node's active KnowledgeChunks."""

    def __init__(
        self,
        uow: UnitOfWork,
        embedding_port: EmbeddingModelPort,
        policy: DeduplicationPolicy | None = None,
    ) -> None:
        self._uow = uow
        self._embedding = embedding_port
        self._policy = policy or DeduplicationPolicy()
        self._exact_detector = ExactDuplicateDetector(uow.knowledge)

    @property
    def policy(self) -> DeduplicationPolicy:
        return self._policy

    @staticmethod
    def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(y * y for y in b)) or 1.0
        return max(0.0, min(1.0, dot / (na * nb)))

    def detect_for_chunks(
        self,
        node_id: NodeIdentifier,
        candidate_chunks: Sequence[KnowledgeChunk],
        content_hash: str,
        exclude_item_id: str | None = None,
        candidate_metadata: MetadataRecord | None = None,
    ) -> DuplicateDetectionResult:
        """Run exact + near-duplicate + overlap + metadata divergence detection for a candidate version."""
        if not isinstance(node_id, NodeIdentifier):
            raise InvalidValueObjectError("node_id must be a NodeIdentifier.")

        resolved_meta = candidate_metadata or (
            candidate_chunks[0].inherited_metadata if candidate_chunks else None
        )
        candidate_norm_text = " ".join(chk.normalized_text for chk in candidate_chunks)

        # 1) Exact duplicate short-circuit (content_hash or normalized full text)
        exact_result = self._exact_detector.detect(
            content_hash=content_hash,
            exclude_item_id=exclude_item_id,
            node_id=node_id,
            candidate_metadata=resolved_meta,
            candidate_normalized_text=candidate_norm_text,
        )
        if exact_result.is_exact_duplicate or not candidate_chunks:
            return exact_result

        # 2) Filter existing active chunks of the same Node (excluding self)
        raw_existing = self._uow.knowledge.list_active_chunks_by_node(node_id)[
            : self._policy.max_candidates_per_node
        ]
        existing_chunks = [
            chk
            for chk in raw_existing
            if not (exclude_item_id and chk.source_item_id == exclude_item_id)
        ]
        if not existing_chunks:
            return exact_result

        # 3) Batch-compute candidate and existing embeddings once
        candidate_vecs = self._embedding.embed_batch([chk.text for chk in candidate_chunks])
        existing_vecs = self._embedding.embed_batch([chk.text for chk in existing_chunks])
        candidate_norm_set = {chk.normalized_text for chk in candidate_chunks}

        # 4) Aggregate chunk-level similarities per existing KnowledgeItem
        # item_id -> (version_tag, max_similarity, matched_chunk_ids, existing_metadata)
        per_item: dict[str, tuple[str, float, list[str], MetadataRecord]] = {}

        for existing, existing_vec in zip(existing_chunks, existing_vecs):
            if existing.normalized_text in candidate_norm_set:
                best_similarity = 1.0
            else:
                best_similarity = max(
                    (self._cosine(cv, existing_vec) for cv in candidate_vecs),
                    default=0.0,
                )

            if best_similarity < self._policy.overlap_threshold:
                continue

            item_id = existing.source_item_id
            prev = per_item.get(item_id)
            if prev is None:
                per_item[item_id] = (
                    existing.version_tag.tag,
                    best_similarity,
                    [existing.chunk_id],
                    existing.inherited_metadata,
                )
            else:
                ver_tag, prev_max, chunk_ids, ex_meta = prev
                if existing.chunk_id not in chunk_ids:
                    chunk_ids.append(existing.chunk_id)
                per_item[item_id] = (
                    ver_tag,
                    max(prev_max, best_similarity),
                    chunk_ids,
                    ex_meta,
                )

        near_matches: list[DuplicateMatch] = []
        overlap_matches: list[DuplicateMatch] = []

        for item_id, (ver_tag, max_sim, chunk_ids, ex_meta) in per_item.items():
            diff_fields = (
                resolved_meta.diff_fields(ex_meta) if resolved_meta is not None else ()
            )
            kind = (
                DuplicateKind.NEAR
                if max_sim >= self._policy.near_duplicate_threshold
                else DuplicateKind.OVERLAP
            )
            match = DuplicateMatch(
                kind=kind,
                existing_item_id=item_id,
                existing_version_id=ver_tag,
                similarity=SimilarityScore(max_sim),
                matched_chunk_ids=tuple(chunk_ids),
                metadata_divergent=bool(diff_fields),
                differing_metadata_fields=diff_fields,
            )
            if kind == DuplicateKind.NEAR:
                near_matches.append(match)
            else:
                overlap_matches.append(match)

        near_matches.sort(key=lambda m: m.similarity.value, reverse=True)
        overlap_matches.sort(key=lambda m: m.similarity.value, reverse=True)

        return DuplicateDetectionResult(
            query_content_hash=content_hash,
            is_exact_duplicate=False,
            exact_matches=(),
            near_duplicate_matches=tuple(near_matches),
            overlap_matches=tuple(overlap_matches),
        )


__all__ = ["DeduplicationPolicy", "KnowledgeDeduplicationService"]
