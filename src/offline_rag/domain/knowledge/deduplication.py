"""Exact/Near-Duplicate and Overlap detection domain models (Phase 5 - Section 7.7).

This module defines the domain-level value objects and the exact-duplicate
detector domain service. Near-duplicate and overlap detection that requires
embedding vectors lives in the Application layer
(``KnowledgeDeduplicationService``) because it depends on
``EmbeddingModelPort``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from offline_rag.domain.knowledge.entities import KnowledgeItem
from offline_rag.domain.knowledge.repositories import KnowledgeRepository
from offline_rag.domain.shared.errors import InvalidValueObjectError
from offline_rag.domain.shared.value_objects import (
    MetadataRecord,
    NodeIdentifier,
    SimilarityScore,
    normalize_persian_text,
)


class DuplicateKind(str, Enum):
    """Classification of a duplicate/overlap finding."""

    EXACT = "exact"
    NEAR = "near"
    OVERLAP = "overlap"


@dataclass(frozen=True)
class DuplicateMatch:
    """A single duplicate or overlap finding against an existing KnowledgeItem version."""

    kind: DuplicateKind
    existing_item_id: str
    existing_version_id: str
    similarity: SimilarityScore
    matched_chunk_ids: tuple[str, ...] = ()
    metadata_divergent: bool = False
    differing_metadata_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.kind, DuplicateKind):
            raise InvalidValueObjectError("DuplicateMatch.kind must be a DuplicateKind.")
        if not isinstance(self.existing_item_id, str) or not self.existing_item_id.strip():
            raise InvalidValueObjectError("DuplicateMatch.existing_item_id cannot be empty.")
        if not isinstance(self.existing_version_id, str) or not self.existing_version_id.strip():
            raise InvalidValueObjectError("DuplicateMatch.existing_version_id cannot be empty.")
        if not isinstance(self.similarity, SimilarityScore):
            raise InvalidValueObjectError("DuplicateMatch.similarity must be a SimilarityScore.")
        cleaned_chunks = tuple(
            c.strip() for c in self.matched_chunk_ids if isinstance(c, str) and c.strip()
        )
        cleaned_fields = tuple(
            f.strip()
            for f in self.differing_metadata_fields
            if isinstance(f, str) and f.strip()
        )
        object.__setattr__(self, "existing_item_id", self.existing_item_id.strip())
        object.__setattr__(self, "existing_version_id", self.existing_version_id.strip())
        object.__setattr__(self, "matched_chunk_ids", cleaned_chunks)
        object.__setattr__(self, "metadata_divergent", bool(self.metadata_divergent or cleaned_fields))
        object.__setattr__(self, "differing_metadata_fields", cleaned_fields)


@dataclass(frozen=True)
class DuplicateDetectionResult:
    """Outcome of a duplicate/overlap check for one candidate KnowledgeItem version."""

    query_content_hash: str
    is_exact_duplicate: bool
    exact_matches: tuple[str, ...] = ()
    near_duplicate_matches: tuple[DuplicateMatch, ...] = ()
    overlap_matches: tuple[DuplicateMatch, ...] = ()
    exact_match_details: tuple[DuplicateMatch, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.query_content_hash, str) or not self.query_content_hash.strip():
            raise InvalidValueObjectError(
                "DuplicateDetectionResult.query_content_hash cannot be empty."
            )
        if self.is_exact_duplicate and not self.exact_matches:
            raise InvalidValueObjectError(
                "DuplicateDetectionResult with is_exact_duplicate=True "
                "must provide at least one exact_match."
            )
        object.__setattr__(self, "query_content_hash", self.query_content_hash.strip())
        object.__setattr__(self, "exact_matches", tuple(self.exact_matches))
        object.__setattr__(self, "near_duplicate_matches", tuple(self.near_duplicate_matches))
        object.__setattr__(self, "overlap_matches", tuple(self.overlap_matches))
        object.__setattr__(self, "exact_match_details", tuple(self.exact_match_details))

    @property
    def has_any_duplicate(self) -> bool:
        """Return True if an exact, near-duplicate, or overlap finding exists."""
        return (
            self.is_exact_duplicate
            or bool(self.near_duplicate_matches)
            or bool(self.overlap_matches)
        )

    @property
    def has_metadata_divergence(self) -> bool:
        """Return True if any detected duplicate or overlap has differing metadata (Section 7.7)."""
        all_matches = (
            *self.exact_match_details,
            *self.near_duplicate_matches,
            *self.overlap_matches,
        )
        return any(m.metadata_divergent for m in all_matches)


class ExactDuplicateDetector:
    """Domain service detecting exact duplicate content hashes or normalized text across KnowledgeItems."""

    def __init__(self, repository: KnowledgeRepository) -> None:
        self._repository = repository

    def detect(
        self,
        content_hash: str,
        exclude_item_id: str | None = None,
        node_id: NodeIdentifier | None = None,
        candidate_metadata: MetadataRecord | None = None,
        candidate_normalized_text: str | None = None,
    ) -> DuplicateDetectionResult:
        """Look for KnowledgeItems whose active version hash or normalized text matches."""
        if not isinstance(content_hash, str) or not content_hash.strip():
            raise InvalidValueObjectError(
                "ExactDuplicateDetector.detect requires a non-empty content_hash."
            )
        cleaned_hash = content_hash.strip()
        hash_matches: list[KnowledgeItem] = list(
            self._repository.find_by_active_content_hash(cleaned_hash)
        )
        if node_id is not None:
            hash_matches = [
                item for item in hash_matches if item.scope.owner_node_id == node_id
            ]

        seen_ids: set[str] = {
            item.item_id
            for item in hash_matches
            if exclude_item_id is None or item.item_id != exclude_item_id
        }
        matched_items: list[KnowledgeItem] = [
            item
            for item in hash_matches
            if exclude_item_id is None or item.item_id != exclude_item_id
        ]

        # Also check normalized full text equality within the node when provided (Section 7.7)
        norm_target = (
            normalize_persian_text(candidate_normalized_text)
            if candidate_normalized_text
            else ""
        )
        if norm_target and node_id is not None:
            for item in self._repository.list_by_node(node_id):
                if (exclude_item_id and item.item_id == exclude_item_id) or (
                    item.item_id in seen_ids
                ):
                    continue
                existing_norm = normalize_persian_text(
                    " ".join(ch.text for ch in item.active_chunks)
                )
                if existing_norm and existing_norm == norm_target:
                    seen_ids.add(item.item_id)
                    matched_items.append(item)

        exact_ids = tuple(item.item_id for item in matched_items)
        details: list[DuplicateMatch] = []
        for item in matched_items:
            diff_fields = (
                candidate_metadata.diff_fields(item.metadata)
                if candidate_metadata is not None
                else ()
            )
            details.append(
                DuplicateMatch(
                    kind=DuplicateKind.EXACT,
                    existing_item_id=item.item_id,
                    existing_version_id=item.active_version.version_tag.tag,
                    similarity=SimilarityScore(1.0),
                    matched_chunk_ids=tuple(ch.chunk_id for ch in item.active_chunks),
                    metadata_divergent=bool(diff_fields),
                    differing_metadata_fields=diff_fields,
                )
            )

        return DuplicateDetectionResult(
            query_content_hash=cleaned_hash,
            is_exact_duplicate=bool(exact_ids),
            exact_matches=exact_ids,
            exact_match_details=tuple(details),
        )


__all__ = [
    "DuplicateDetectionResult",
    "DuplicateKind",
    "DuplicateMatch",
    "ExactDuplicateDetector",
]
