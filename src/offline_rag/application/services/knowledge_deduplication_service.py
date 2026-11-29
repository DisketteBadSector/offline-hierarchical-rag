from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from offline_rag.application.ports import EmbeddingModelPort, UnitOfWork, VectorIndexPort
from offline_rag.domain.knowledge.deduplication import (
    DuplicateDetectionResult,
    DuplicateKind,
    DuplicateMatch,
    ExactDuplicateDetector,
)
from offline_rag.domain.knowledge.entities import KnowledgeChunk
from offline_rag.domain.shared.errors import DomainValidationError, InvalidValueObjectError
from offline_rag.domain.shared.value_objects import (
    MetadataRecord,
    NodeIdentifier,
    SimilarityScore,
)


@dataclass(frozen=True)
class DeduplicationPolicy:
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
    def __init__(
        self,
        uow: UnitOfWork,
        embedding_port: EmbeddingModelPort,
        policy: DeduplicationPolicy | None = None,
        vector_index: VectorIndexPort | None = None,
    ) -> None:
        self._uow = uow
        self._embedding = embedding_port
        self._policy = policy or DeduplicationPolicy()
        self._vector_index = vector_index
        self._exact_detector = ExactDuplicateDetector(uow.knowledge)

    @property
    def policy(self) -> DeduplicationPolicy:
        return self._policy

    @staticmethod
    def _cosine_matrix(
        cand_vecs: Sequence[Sequence[float]], existing_vecs: Sequence[Sequence[float]]
    ) -> np.ndarray:
        if not cand_vecs or not existing_vecs:
            return np.zeros((len(cand_vecs), len(existing_vecs)), dtype=np.float64)
        expected_dim = len(existing_vecs[0])
        if expected_dim == 0:
            raise DomainValidationError("Embedding vector dimension must be > 0.")
        for v in existing_vecs:
            if len(v) != expected_dim:
                raise DomainValidationError(
                    f"Existing vector dimension mismatch: expected {expected_dim}, got {len(v)}."
                )
        for cv in cand_vecs:
            if len(cv) != expected_dim:
                raise DomainValidationError(
                    f"Candidate vector dimension mismatch: expected {expected_dim}, got {len(cv)}."
                )
        c_mat = np.asarray(cand_vecs, dtype=np.float64)
        e_mat = np.asarray(existing_vecs, dtype=np.float64)
        c_norms = np.linalg.norm(c_mat, axis=1, keepdims=True)
        e_norms = np.linalg.norm(e_mat, axis=1, keepdims=True)
        c_norms = np.where(c_norms == 0.0, 1.0, c_norms)
        e_norms = np.where(e_norms == 0.0, 1.0, e_norms)
        sims = (c_mat / c_norms) @ (e_mat / e_norms).T
        return np.clip(sims, 0.0, 1.0)

    def detect_for_chunks(
        self,
        node_id: NodeIdentifier,
        candidate_chunks: Sequence[KnowledgeChunk],
        content_hash: str,
        exclude_item_id: str | None = None,
        candidate_metadata: MetadataRecord | None = None,
        candidate_vectors: Sequence[Sequence[float]] | None = None,
    ) -> DuplicateDetectionResult:
        if not isinstance(node_id, NodeIdentifier):
            raise InvalidValueObjectError("node_id must be a NodeIdentifier.")

        resolved_meta = candidate_metadata or (
            candidate_chunks[0].inherited_metadata if candidate_chunks else None
        )
        candidate_norm_text = " ".join(chk.normalized_text for chk in candidate_chunks)

        exact_result = self._exact_detector.detect(
            content_hash=content_hash,
            exclude_item_id=exclude_item_id,
            node_id=node_id,
            candidate_metadata=resolved_meta,
            candidate_normalized_text=candidate_norm_text,
        )
        if exact_result.is_exact_duplicate or not candidate_chunks:
            return exact_result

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

        if candidate_vectors is not None:
            if len(candidate_vectors) != len(candidate_chunks):
                raise DomainValidationError(
                    "candidate_vectors length must match candidate_chunks length."
                )
            resolved_cand_vecs: Sequence[Sequence[float]] = candidate_vectors
        else:
            resolved_cand_vecs = self._embedding.embed_batch(
                [chk.text for chk in candidate_chunks]
            )

        cached_vectors: dict[str, tuple[float, ...]] = {}
        if self._vector_index is not None:
            for item_id in {chk.source_item_id for chk in existing_chunks}:
                cached_vectors.update(self._vector_index.get_item_vectors(item_id))

        missing_chunks = [chk for chk in existing_chunks if chk.chunk_id not in cached_vectors]
        if missing_chunks:
            computed_vecs = self._embedding.embed_batch([chk.text for chk in missing_chunks])
            for chk, vec in zip(missing_chunks, computed_vecs):
                cached_vectors[chk.chunk_id] = vec
        existing_vecs = [cached_vectors[chk.chunk_id] for chk in existing_chunks]

        sim_matrix = self._cosine_matrix(resolved_cand_vecs, existing_vecs)
        max_per_existing = sim_matrix.max(axis=0)
        candidate_norm_set = {chk.normalized_text for chk in candidate_chunks}

        per_item: dict[str, tuple[str, float, list[str], MetadataRecord]] = {}
        for idx, existing in enumerate(existing_chunks):
            best_similarity = (
                1.0
                if existing.normalized_text in candidate_norm_set
                else float(max_per_existing[idx])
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
