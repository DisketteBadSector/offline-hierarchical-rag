from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any, Mapping, Sequence

import numpy as np

from offline_rag.domain.evaluation import JudgeRubric, JudgeScore, JudgeThreshold, RubricCriterion
from offline_rag.domain.issue import SubIssue
from offline_rag.domain.knowledge import (
    DocumentFormat,
    KnowledgeChunk,
    KnowledgeVersion,
    SourceReference,
)
from offline_rag.domain.model_prompt import (
    CitationPolicy,
    ExpectedOutputFormat,
    HardwareConstraints,
    PromptHistoryEntry,
)
from offline_rag.domain.organization import NodeTransferConfig
from offline_rag.domain.shared.errors import DomainValidationError
from offline_rag.domain.shared.value_objects import (
    LayerIndex,
    MetadataRecord,
    NodeIdentifier,
    ProgressPercentage,
    TransferDetailLevel,
    VersionTag,
)


def pack_vector(vec: Sequence[float]) -> tuple[bytes, float]:
    arr = np.asarray(vec, dtype="<f4")
    if arr.ndim != 1 or arr.size == 0:
        raise DomainValidationError("Embedding vector must be a non-empty 1D sequence.")
    norm = float(np.linalg.norm(arr))
    return arr.tobytes(), norm


def unpack_vector(blob: bytes, dim: int) -> tuple[float, ...]:
    arr = np.frombuffer(blob, dtype="<f4", count=dim)
    return tuple(round(float(v), 6) for v in arr)


def encode_version_tag(vt: VersionTag) -> dict[str, Any]:
    return {"sequence_number": vt.sequence_number, "tag": vt.tag}


def decode_version_tag(data: Mapping[str, Any] | str) -> VersionTag:
    if isinstance(data, str):
        return VersionTag.from_version_id(data)
    return VersionTag(sequence_number=int(data["sequence_number"]), tag=str(data["tag"]))


def encode_metadata(meta: MetadataRecord) -> str:
    payload = {
        "domain": meta.domain,
        "node_id": str(meta.node_id),
        "document_type": meta.document_type,
        "confidentiality": meta.confidentiality,
        "initial_version": encode_version_tag(meta.initial_version_tag)
        if meta.initial_version_tag
        else None,
        "active_version": encode_version_tag(meta.active_version_tag)
        if meta.active_version_tag
        else None,
        "author_or_owner": meta.author_or_owner,
        "sub_domain": meta.sub_domain,
        "project_id": meta.project_id,
        "related_issue_id": meta.related_issue_id,
        "related_executor_id": meta.related_executor_id,
        "related_rfp_id": meta.related_rfp_id,
        "status": meta.status,
        "priority": meta.priority,
        "tags": list(meta.tags),
        "source_reliability": meta.source_reliability,
        "target_transfer_layer": (
            meta.target_transfer_layer.value if meta.target_transfer_layer is not None else None
        ),
        "suggested_detail_level": (
            str(meta.suggested_detail_level) if meta.suggested_detail_level is not None else None
        ),
    }
    return json.dumps(payload, ensure_ascii=False)


def decode_metadata(raw_json: str) -> MetadataRecord:
    d = json.loads(raw_json)
    return MetadataRecord(
        domain=d["domain"],
        node_id=NodeIdentifier(d["node_id"]),
        document_type=d["document_type"],
        confidentiality=d["confidentiality"],
        initial_version_tag=decode_version_tag(d["initial_version"]),
        active_version_tag=decode_version_tag(d["active_version"]),
        author_or_owner=d["author_or_owner"],
        sub_domain=d.get("sub_domain"),
        project_id=d.get("project_id"),
        related_issue_id=d.get("related_issue_id"),
        related_executor_id=d.get("related_executor_id"),
        related_rfp_id=d.get("related_rfp_id"),
        status=d["status"],
        priority=d["priority"],
        tags=tuple(d.get("tags", ())),
        source_reliability=float(d["source_reliability"]),
        target_transfer_layer=(
            LayerIndex(int(d["target_transfer_layer"]))
            if d.get("target_transfer_layer") is not None
            else None
        ),
        suggested_detail_level=(
            TransferDetailLevel(d["suggested_detail_level"])
            if d.get("suggested_detail_level") is not None
            else None
        ),
    )


def encode_source_ref(ref: SourceReference) -> str:
    return json.dumps(
        {
            "document_id": ref.document_id,
            "version_id": ref.version_id,
            "file_format": ref.file_format.value,
            "page_number": ref.page_number,
            "section_reference": ref.section_reference,
            "heading_path": list(ref.heading_path),
        },
        ensure_ascii=False,
    )


def decode_source_ref(raw_json: str) -> SourceReference:
    d = json.loads(raw_json)
    return SourceReference(
        document_id=d["document_id"],
        version_id=d["version_id"],
        file_format=DocumentFormat(d["file_format"]),
        page_number=d.get("page_number"),
        section_reference=d.get("section_reference"),
        heading_path=tuple(d.get("heading_path", ())),
    )


def encode_chunk(chunk: KnowledgeChunk) -> str:
    return json.dumps(
        {
            "chunk_id": chunk.chunk_id,
            "source_item_id": chunk.source_item_id,
            "version": encode_version_tag(chunk.version_tag),
            "sequence_index": chunk.sequence_index,
            "text": chunk.text,
            "inherited_metadata_json": encode_metadata(chunk.inherited_metadata),
            "source_reference_json": encode_source_ref(chunk.source_reference),
            "context_boundary_start": chunk.context_boundary_start,
            "context_boundary_end": chunk.context_boundary_end,
        },
        ensure_ascii=False,
    )


def decode_chunk(raw_json: str) -> KnowledgeChunk:
    d = json.loads(raw_json)
    return KnowledgeChunk(
        chunk_id=d["chunk_id"],
        source_item_id=d["source_item_id"],
        version_tag=decode_version_tag(d["version"]),
        sequence_index=int(d["sequence_index"]),
        text=d["text"],
        inherited_metadata=decode_metadata(d["inherited_metadata_json"]),
        source_reference=decode_source_ref(d["source_reference_json"]),
        context_boundary_start=int(d["context_boundary_start"]),
        context_boundary_end=int(d["context_boundary_end"]),
    )


def decode_chunk_row(row: sqlite3.Row | Mapping[str, Any]) -> KnowledgeChunk:
    return KnowledgeChunk(
        chunk_id=row["chunk_id"],
        source_item_id=row["source_item_id"],
        version_tag=VersionTag(
            sequence_number=int(row["version_seq"]), tag=str(row["version_tag"])
        ),
        sequence_index=int(row["sequence_index"]),
        text=row["text"],
        inherited_metadata=decode_metadata(row["inherited_metadata_json"]),
        source_reference=decode_source_ref(row["source_reference_json"]),
        context_boundary_start=int(row["context_boundary_start"]),
        context_boundary_end=int(row["context_boundary_end"]),
    )


def decode_version_row(
    row: Mapping[str, Any], chunks: Sequence[KnowledgeChunk]
) -> KnowledgeVersion:
    prev_raw = row["previous_version_tag"]
    prev_vtag = decode_version_tag(json.loads(prev_raw)) if prev_raw else None
    return KnowledgeVersion(
        knowledge_item_id=row["item_id"],
        version_tag=VersionTag(
            sequence_number=int(row["sequence_number"]), tag=str(row["version_tag"])
        ),
        content_hash=row["content_hash"],
        change_reason=row["change_reason"],
        metadata_snapshot=decode_metadata(row["metadata_json"]),
        previous_version_tag=prev_vtag,
        is_active=bool(row["is_active"]),
        chunks=chunks,
        diff_summary=row["diff_summary"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def encode_node_transfer(cfg: NodeTransferConfig | None) -> str | None:
    if cfg is None:
        return None
    return json.dumps(
        {
            "rule_layer_index": cfg.rule_layer_index.value,
            "extra_required_fields": list(cfg.extra_required_fields),
            "excluded_topics": list(cfg.excluded_topics),
        },
        ensure_ascii=False,
    )


def decode_node_transfer(raw_json: str | None) -> NodeTransferConfig | None:
    if not raw_json:
        return None
    d = json.loads(raw_json)
    return NodeTransferConfig(
        rule_layer_index=LayerIndex(int(d["rule_layer_index"])),
        extra_required_fields=tuple(d.get("extra_required_fields", ())),
        excluded_topics=tuple(d.get("excluded_topics", ())),
    )


def encode_sub_issue(s: SubIssue) -> dict[str, Any]:
    return {
        "sub_issue_id": s.sub_issue_id,
        "parent_issue_id": s.parent_issue_id,
        "title": s.title,
        "description": s.description,
        "relative_order": s.relative_order,
        "status": s.status.value,
        "progress": s.progress.value,
        "dependency_sub_issue_ids": list(s.dependency_sub_issue_ids),
        "metadata_json": encode_metadata(getattr(s, "metadata"))
        if getattr(s, "metadata", None) is not None
        else None,
        "linked_knowledge_ids": list(getattr(s, "linked_knowledge_ids", ())),
        "candidate_executor_ids": list(getattr(s, "candidate_executor_ids", ())),
        "proposed_solution": getattr(s, "proposed_solution", None),
    }


def decode_sub_issue(s: Mapping[str, Any]) -> SubIssue:
    kwargs: dict[str, Any] = {
        "sub_issue_id": s["sub_issue_id"],
        "parent_issue_id": s["parent_issue_id"],
        "title": s["title"],
        "description": s["description"],
        "relative_order": int(s["relative_order"]),
        "status": s["status"],
        "progress": ProgressPercentage(float(s["progress"])),
        "dependency_sub_issue_ids": tuple(s.get("dependency_sub_issue_ids", ())),
    }
    if s.get("metadata_json") is not None:
        kwargs["metadata"] = decode_metadata(s["metadata_json"])
    if s.get("linked_knowledge_ids"):
        kwargs["linked_knowledge_ids"] = tuple(s["linked_knowledge_ids"])
    if s.get("candidate_executor_ids"):
        kwargs["candidate_executor_ids"] = tuple(s["candidate_executor_ids"])
    if s.get("proposed_solution") is not None:
        kwargs["proposed_solution"] = s["proposed_solution"]
    return SubIssue(**kwargs)


def encode_sub_issues(sub_issues: Sequence[SubIssue]) -> str:
    return json.dumps([encode_sub_issue(s) for s in sub_issues], ensure_ascii=False)


def decode_sub_issues(raw_json: str) -> tuple[SubIssue, ...]:
    return tuple(decode_sub_issue(s) for s in json.loads(raw_json))


def encode_judge_score(score: JudgeScore | None) -> str | None:
    if score is None:
        return None
    return json.dumps(
        {
            "score_id": score.score_id,
            "target_artifact_id": score.target_artifact_id,
            "criterion_scores": dict(score.criterion_scores),
            "explanation": score.explanation,
            "rubric": {
                "expected_total_ceiling": score.rubric.expected_total_ceiling,
                "criteria": [
                    {"key": c.key, "title_fa": c.title_fa, "max_points": c.max_points}
                    for c in score.rubric.criteria
                ],
            },
            "threshold": {
                "min_acceptable_score": score.threshold.min_acceptable_score,
                "max_possible_score": score.threshold.max_possible_score,
            },
            "missing_information": list(score.missing_information),
            "unsupported_claims": list(score.unsupported_claims),
            "excessive_details": list(score.excessive_details),
            "insufficient_details": list(score.insufficient_details),
            "revision_suggestions": list(score.revision_suggestions),
        },
        ensure_ascii=False,
    )


def decode_judge_score(raw_json: str | None) -> JudgeScore | None:
    if not raw_json:
        return None
    d = json.loads(raw_json)
    rub = JudgeRubric(
        criteria=tuple(
            RubricCriterion(c["key"], c["title_fa"], float(c["max_points"]))
            for c in d["rubric"]["criteria"]
        ),
        expected_total_ceiling=float(d["rubric"]["expected_total_ceiling"]),
    )
    thr = JudgeThreshold(
        min_acceptable_score=float(d["threshold"]["min_acceptable_score"]),
        max_possible_score=float(d["threshold"]["max_possible_score"]),
    )
    js = JudgeScore(
        score_id=d["score_id"],
        target_artifact_id=d["target_artifact_id"],
        criterion_scores=d["criterion_scores"],
        explanation=d["explanation"],
        rubric=rub,
        threshold=thr,
        missing_information=d.get("missing_information", ()),
        unsupported_claims=d.get("unsupported_claims", ()),
        excessive_details=d.get("excessive_details", ()),
        insufficient_details=d.get("insufficient_details", ()),
        revision_suggestions=d.get("revision_suggestions", ()),
    )
    js.pull_domain_events()
    return js


def encode_hardware(hw: HardwareConstraints) -> str:
    return json.dumps(
        {
            "min_vram_gb": hw.min_vram_gb,
            "min_ram_gb": hw.min_ram_gb,
            "preferred_device": hw.preferred_device,
            "cpu_fallback_supported": hw.cpu_fallback_supported,
            "execution_mode": hw.execution_mode,
            "extra_constraints": dict(hw.extra_constraints),
        },
        ensure_ascii=False,
    )


def decode_hardware(raw_json: str) -> HardwareConstraints:
    d = json.loads(raw_json)
    return HardwareConstraints(
        min_vram_gb=float(d["min_vram_gb"]),
        min_ram_gb=float(d["min_ram_gb"]),
        preferred_device=d["preferred_device"],
        cpu_fallback_supported=bool(d["cpu_fallback_supported"]),
        execution_mode=d["execution_mode"],
        extra_constraints=d.get("extra_constraints", {}),
    )


def encode_prompt_history(entries: Sequence[PromptHistoryEntry]) -> str:
    return json.dumps(
        [
            {
                "version": encode_version_tag(h.version),
                "last_updated": h.last_updated,
                "system_template": h.system_template,
                "user_template": h.user_template,
                "required_variables": list(h.required_variables),
                "expected_output_format": {
                    "format": h.expected_output_format.format,
                    "required_keys": list(h.expected_output_format.required_keys),
                },
                "citation_policy": h.citation_policy.value,
                "judge_rubric_id": h.judge_rubric_id,
                "change_note": h.change_note,
            }
            for h in entries
        ],
        ensure_ascii=False,
    )


def decode_prompt_history(raw_json: str) -> tuple[PromptHistoryEntry, ...]:
    items = json.loads(raw_json)
    return tuple(
        PromptHistoryEntry(
            version=decode_version_tag(h["version"]),
            last_updated=h["last_updated"],
            system_template=h["system_template"],
            user_template=h["user_template"],
            required_variables=tuple(h["required_variables"]),
            expected_output_format=ExpectedOutputFormat.from_dict(h["expected_output_format"]),
            citation_policy=CitationPolicy(h["citation_policy"]),
            judge_rubric_id=h["judge_rubric_id"],
            change_note=h.get("change_note", ""),
        )
        for h in items
    )

