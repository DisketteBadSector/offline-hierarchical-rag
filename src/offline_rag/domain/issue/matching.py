from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

import numpy as np

from offline_rag.domain.issue.entities import Issue
from offline_rag.domain.shared.errors import DomainValidationError
from offline_rag.domain.shared.value_objects import (
    SimilarityScore,
    compute_persian_token_similarity,
    normalize_persian_text,
)


class IssueMatchKind(str, Enum):
    EXACT_DUPLICATE = "exact_duplicate"
    OVERLAPPING = "overlapping"
    RELATED = "related"


@dataclass(frozen=True)
class IssueSimilarityMatch:
    existing_issue_id: str
    kind: IssueMatchKind
    similarity: SimilarityScore
    lexical_score: float
    vector_score: float


class IssueSimilarityMatcher:
    def __init__(
        self,
        embedding_port: Any | None = None,
        exact_threshold: float = 0.90,
        overlap_threshold: float = 0.35,
        related_threshold: float = 0.20,
    ) -> None:
        self._embedding = embedding_port
        self._exact_threshold = exact_threshold
        self._overlap_threshold = overlap_threshold
        self._related_threshold = related_threshold

    def match_candidate(
        self,
        title: str,
        description: str,
        existing_issues: Sequence[Issue],
        exclude_issue_id: str | None = None,
    ) -> tuple[IssueSimilarityMatch, ...]:
        if not isinstance(title, str) or not title.strip():
            raise DomainValidationError("Candidate issue title cannot be empty.")
        candidates = [
            iss for iss in existing_issues if iss.issue_id != exclude_issue_id
        ]
        if not candidates:
            return ()

        cand_full = f"{title.strip()} {description.strip()}".strip()
        cand_norm = normalize_persian_text(cand_full).lower()
        cand_title_norm = normalize_persian_text(title).lower()

        vec_scores: list[float] = [0.0] * len(candidates)
        if self._embedding is not None:
            all_texts = [cand_full, *[f"{iss.title} {iss.description}" for iss in candidates]]
            vecs = self._embedding.embed_batch(all_texts)
            q_vec = np.asarray(vecs[0], dtype=np.float64)
            e_mat = np.asarray(vecs[1:], dtype=np.float64)
            q_norm = float(np.linalg.norm(q_vec)) or 1.0
            e_norms = np.linalg.norm(e_mat, axis=1)
            e_norms = np.where(e_norms == 0.0, 1.0, e_norms)
            cos = np.clip((e_mat @ q_vec) / (e_norms * q_norm), 0.0, 1.0)
            vec_scores = [round(float(v), 6) for v in cos]

        matches: list[IssueSimilarityMatch] = []
        for idx, existing in enumerate(candidates):
            ex_full = f"{existing.title} {existing.description}"
            ex_norm = normalize_persian_text(ex_full).lower()
            ex_title_norm = normalize_persian_text(existing.title).lower()

            if cand_norm == ex_norm or cand_title_norm == ex_title_norm:
                matches.append(
                    IssueSimilarityMatch(
                        existing_issue_id=existing.issue_id,
                        kind=IssueMatchKind.EXACT_DUPLICATE,
                        similarity=SimilarityScore(1.0),
                        lexical_score=1.0,
                        vector_score=1.0 if self._embedding is not None else 0.0,
                    )
                )
                continue

            lex_full = compute_persian_token_similarity(cand_full, ex_full)
            lex_title = compute_persian_token_similarity(title, existing.title)
            lexical = max(lex_full, round(0.7 * lex_title + 0.3 * lex_full, 6))
            v_score = vec_scores[idx]
            combined = (
                round(0.55 * v_score + 0.45 * lexical, 6)
                if self._embedding is not None
                else lexical
            )
            if combined < self._related_threshold:
                continue

            if combined >= self._exact_threshold:
                kind = IssueMatchKind.EXACT_DUPLICATE
            elif combined >= self._overlap_threshold:
                kind = IssueMatchKind.OVERLAPPING
            else:
                kind = IssueMatchKind.RELATED

            matches.append(
                IssueSimilarityMatch(
                    existing_issue_id=existing.issue_id,
                    kind=kind,
                    similarity=SimilarityScore(min(1.0, combined)),
                    lexical_score=lexical,
                    vector_score=v_score,
                )
            )

        matches.sort(key=lambda m: m.similarity.value, reverse=True)
        return tuple(matches)

    def suggest_classification(
        self,
        title: str,
        description: str,
        existing_issues: Sequence[Issue] = (),
        default_domain: str = "عمومی",
        precomputed_matches: Sequence[IssueSimilarityMatch] | None = None,
    ) -> tuple[str, str]:
        combined_text = normalize_persian_text(f"{title} {description}").lower()
        if any(kw in combined_text for kw in ("بحرانی", "مسدودکننده", "توقف", "امنیتی", "critical")):
            priority = "critical"
        elif any(kw in combined_text for kw in ("فوری", "خطا", "کندی", "ریسک", "high")):
            priority = "high"
        elif any(kw in combined_text for kw in ("جزئی", "پیشنهاد", "low")):
            priority = "low"
        else:
            priority = "medium"

        matches = (
            precomputed_matches
            if precomputed_matches is not None
            else self.match_candidate(title, description, existing_issues)
        )
        if matches:
            best_id = matches[0].existing_issue_id
            for iss in existing_issues:
                if iss.issue_id == best_id:
                    return priority, iss.metadata.domain
        return priority, default_domain


__all__ = ["IssueMatchKind", "IssueSimilarityMatch", "IssueSimilarityMatcher"]
