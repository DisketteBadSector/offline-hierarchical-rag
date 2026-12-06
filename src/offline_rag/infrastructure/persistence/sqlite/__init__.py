from __future__ import annotations

import dataclasses
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from enum import Enum
from pathlib import Path
from types import TracebackType
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from offline_rag.application.ports import UnitOfWork, VectorIndexPort
from offline_rag.domain.executor import Executor, ExecutorRepository
from offline_rag.domain.ike_model import IKERelationship, IKERepository
from offline_rag.domain.issue import Issue, IssueRepository, IssueStatus, SubIssue
from offline_rag.domain.knowledge import (
    DocumentFormat,
    KnowledgeChunk,
    KnowledgeItem,
    KnowledgeRepository,
)
from offline_rag.domain.model_prompt import (
    CitationPolicy,
    ExpectedOutputFormat,
    ModelRegistryRepository,
    ModelRole,
    OfflineModelSpec,
    PromptTaskCategory,
    PromptTemplate,
    PromptTemplateRepository,
)
from offline_rag.domain.organization import (
    Layer,
    LayerRepository,
    LayerTransferRule,
    Node,
    NodeRepository,
)
from offline_rag.domain.rag import RetrievalQuery, RetrievedChunk
from offline_rag.domain.rfp import FeedbackReport, Proposal, RFP, RFPRepository
from offline_rag.domain.shared.base import AggregateRoot, utc_now
from offline_rag.domain.shared.errors import DomainValidationError
from offline_rag.domain.shared.value_objects import (
    CONFIDENTIALITY_RANK,
    JudgeThreshold,
    KnowledgeScope,
    LayerIndex,
    NodeIdentifier,
    ProgressPercentage,
    SimilarityScore,
    TransferDetailLevel,
    VersionTag,
    normalize_persian_text,
)
from offline_rag.domain.transfer import (
    TransferPackage,
    TransferPackageRepository,
    TransferPackageStatus,
)
from offline_rag.infrastructure.persistence.sqlite.codecs import (
    decode_chunk_row,
    decode_hardware,
    decode_judge_score,
    decode_metadata,
    decode_node_transfer,
    decode_prompt_history,
    decode_version_row,
    encode_hardware,
    encode_judge_score,
    encode_metadata,
    encode_node_transfer,
    encode_prompt_history,
    encode_source_ref,
    encode_version_tag,
    pack_vector,
    unpack_vector,
)
from offline_rag.infrastructure.persistence.sqlite.migrations import apply_migrations

ALLOWED_OPERATIONAL_TABLES = frozenset(
    {
        "file_artifacts",
        "duplicate_detections",
        "rag_runs",
        "research_gaps",
        "projects",
        "cyclic_processing_runs",
        "transfer_delivery_logs",
        "judge_rubrics",
        "judge_scores",
        "evaluation_benchmarks",
    }
)


@contextmanager
def _atomic_write(conn: sqlite3.Connection) -> Iterator[None]:
    if conn.in_transaction:
        yield
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        conn.commit()
    except BaseException:
        if conn.in_transaction:
            conn.rollback()
        raise


def _allowed_confidentialities(max_confidentiality: str) -> tuple[str, ...]:
    ceiling = CONFIDENTIALITY_RANK[max_confidentiality]
    return tuple(lvl for lvl, rank in CONFIDENTIALITY_RANK.items() if rank <= ceiling)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, VersionTag):
        return obj.tag
    if isinstance(obj, LayerIndex):
        return obj.value
    if isinstance(obj, NodeIdentifier):
        return str(obj)
    return str(obj)


def _flush_outbox_events(conn: sqlite3.Connection, aggregate: AggregateRoot) -> None:
    events = aggregate.pull_domain_events()
    if not events:
        return
    agg_type = aggregate.__class__.__name__
    agg_id = str(aggregate.id)
    for ev in events:
        raw_dict = (
            {
                f.name: getattr(ev, f.name)
                for f in dataclasses.fields(ev)
                if f.name not in ("event_id", "occurred_at")
            }
            if dataclasses.is_dataclass(ev)
            else {}
        )
        conn.execute(
            """
            INSERT INTO domain_events_outbox (
                event_id, aggregate_type, aggregate_id, event_name, payload_json, occurred_at, published
            ) VALUES (?, ?, ?, ?, ?, ?, 0)
            ON CONFLICT(event_id) DO NOTHING
            """,
            (
                ev.event_id,
                agg_type,
                agg_id,
                ev.event_name,
                json.dumps(raw_dict, ensure_ascii=False, default=_json_default),
                ev.occurred_at.isoformat(),
            ),
        )


_PERSIAN_QUERY_PUNCT = ".,،؛:؟?!()[]{}<>'\"*+^~\\/-"


def _tokenize_persian_query(text: str) -> tuple[str, ...]:
    cleaned = normalize_persian_text(text).replace("\x00", " ")
    if not cleaned:
        return ()
    tokens: list[str] = []
    for raw_tok in cleaned.split():
        stripped = raw_tok.strip(_PERSIAN_QUERY_PUNCT)
        if stripped:
            tokens.append(stripped)
    return tuple(tokens)


def _to_fts_query(text: str) -> str:
    tokens = _tokenize_persian_query(text)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok.replace(chr(34), chr(34) * 2)}"' for tok in tokens)


class SqliteLayerRepository(LayerRepository):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save_layer(self, layer: Layer) -> None:
        with _atomic_write(self._conn):
            if layer.transfer_rule is not None:
                self.save_transfer_rule(layer.transfer_rule)
            self._conn.execute(
                """
                INSERT INTO layers (layer_index, name, description, required)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(layer_index) DO UPDATE SET
                    name=excluded.name,
                    description=excluded.description,
                    required=excluded.required
                """,
                (layer.layer_index.value, layer.name, layer.description, int(layer.required)),
            )

    @staticmethod
    def _row_to_rule(row: sqlite3.Row | Mapping[str, Any]) -> LayerTransferRule:
        return LayerTransferRule(
            target_layer_index=LayerIndex(int(row["target_layer_index"])),
            detail_level=TransferDetailLevel(row["detail_level"]),
            required_fields=tuple(json.loads(row["required_fields_json"])),
            max_length=int(row["max_length"]),
            min_judge_score=JudgeThreshold(
                min_acceptable_score=float(row["min_acceptable_score"]),
                max_possible_score=float(row["max_possible_score"]),
            ),
            usage_scope=row["usage_scope"],
            required_topics=tuple(json.loads(row["required_topics_json"])),
            excluded_topics=tuple(json.loads(row["excluded_topics_json"])),
            preferred_output_format=row["preferred_output_format"],
            citation_requirement=row["citation_requirement"],
        )

    def get_by_index(self, layer_index: LayerIndex) -> Layer | None:
        row = self._conn.execute(
            "SELECT * FROM layers WHERE layer_index = ?", (layer_index.value,)
        ).fetchone()
        if row is None:
            return None
        rule = self.get_transfer_rule(layer_index)
        return Layer(
            layer_index=LayerIndex(int(row["layer_index"])),
            name=row["name"],
            description=row["description"],
            required=bool(row["required"]),
            transfer_rule=rule,
        )

    def list_layers(self) -> Sequence[Layer]:
        rows = self._conn.execute("SELECT * FROM layers ORDER BY layer_index ASC").fetchall()
        rules_by_idx = {r.target_layer_index.value: r for r in self.list_transfer_rules()}
        return tuple(
            Layer(
                layer_index=LayerIndex(int(r["layer_index"])),
                name=r["name"],
                description=r["description"],
                required=bool(r["required"]),
                transfer_rule=rules_by_idx.get(int(r["layer_index"])),
            )
            for r in rows
        )

    def save_transfer_rule(self, rule: LayerTransferRule) -> None:
        with _atomic_write(self._conn):
            self._conn.execute(
                """
                INSERT INTO layer_transfer_rules (
                    target_layer_index, detail_level, required_fields_json, max_length,
                    min_acceptable_score, max_possible_score, usage_scope,
                    required_topics_json, excluded_topics_json, preferred_output_format,
                    citation_requirement
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(target_layer_index) DO UPDATE SET
                    detail_level=excluded.detail_level,
                    required_fields_json=excluded.required_fields_json,
                    max_length=excluded.max_length,
                    min_acceptable_score=excluded.min_acceptable_score,
                    max_possible_score=excluded.max_possible_score,
                    usage_scope=excluded.usage_scope,
                    required_topics_json=excluded.required_topics_json,
                    excluded_topics_json=excluded.excluded_topics_json,
                    preferred_output_format=excluded.preferred_output_format,
                    citation_requirement=excluded.citation_requirement
                """,
                (
                    rule.target_layer_index.value,
                    str(rule.detail_level),
                    json.dumps(list(rule.required_fields), ensure_ascii=False),
                    rule.max_length,
                    rule.min_judge_score.min_acceptable_score,
                    rule.min_judge_score.max_possible_score,
                    rule.usage_scope,
                    json.dumps(list(rule.required_topics), ensure_ascii=False),
                    json.dumps(list(rule.excluded_topics), ensure_ascii=False),
                    rule.preferred_output_format,
                    rule.citation_requirement,
                ),
            )

    def get_transfer_rule(self, target_layer_index: LayerIndex) -> LayerTransferRule | None:
        row = self._conn.execute(
            "SELECT * FROM layer_transfer_rules WHERE target_layer_index = ?",
            (target_layer_index.value,),
        ).fetchone()
        return self._row_to_rule(row) if row is not None else None

    def list_transfer_rules(self) -> Sequence[LayerTransferRule]:
        rows = self._conn.execute(
            "SELECT * FROM layer_transfer_rules ORDER BY target_layer_index ASC"
        ).fetchall()
        return tuple(self._row_to_rule(r) for r in rows)


class SqliteNodeRepository(NodeRepository):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save(self, node: Node) -> None:
        with _atomic_write(self._conn):
            self._conn.execute(
                """
                INSERT INTO nodes (
                    node_id, name, layer_index, parent_node_id, activity_domain,
                    boundary_type, confidentiality, transfer_json, attributes_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    name=excluded.name,
                    layer_index=excluded.layer_index,
                    parent_node_id=excluded.parent_node_id,
                    activity_domain=excluded.activity_domain,
                    boundary_type=excluded.boundary_type,
                    confidentiality=excluded.confidentiality,
                    transfer_json=excluded.transfer_json,
                    attributes_json=excluded.attributes_json
                """,
                (
                    str(node.node_id),
                    node.name,
                    node.layer_index.value,
                    str(node.parent_node_id) if node.parent_node_id is not None else None,
                    node.activity_domain,
                    node.boundary_type.value,
                    node.confidentiality,
                    encode_node_transfer(node.transfer),
                    json.dumps(dict(node.attributes), ensure_ascii=False),
                ),
            )
            _flush_outbox_events(self._conn, node)

    @staticmethod
    def _row_to_node(row: sqlite3.Row) -> Node:
        n = Node(
            node_id=NodeIdentifier(row["node_id"]),
            name=row["name"],
            layer_index=LayerIndex(int(row["layer_index"])),
            parent_node_id=(
                NodeIdentifier(row["parent_node_id"]) if row["parent_node_id"] else None
            ),
            activity_domain=row["activity_domain"],
            boundary_type=row["boundary_type"],
            confidentiality=row["confidentiality"],
            transfer=decode_node_transfer(row["transfer_json"]),
            attributes=json.loads(row["attributes_json"]),
        )
        n.pull_domain_events()
        return n

    def get_by_id(self, node_id: NodeIdentifier) -> Node | None:
        row = self._conn.execute(
            "SELECT * FROM nodes WHERE node_id = ?", (str(node_id),)
        ).fetchone()
        return self._row_to_node(row) if row is not None else None

    def list_all(self) -> Sequence[Node]:
        rows = self._conn.execute(
            "SELECT * FROM nodes ORDER BY layer_index ASC, node_id ASC"
        ).fetchall()
        return tuple(self._row_to_node(r) for r in rows)

    def list_by_layer(self, layer_index: LayerIndex) -> Sequence[Node]:
        rows = self._conn.execute(
            "SELECT * FROM nodes WHERE layer_index = ? ORDER BY node_id ASC",
            (layer_index.value,),
        ).fetchall()
        return tuple(self._row_to_node(r) for r in rows)

    def list_children(self, parent_node_id: NodeIdentifier) -> Sequence[Node]:
        rows = self._conn.execute(
            "SELECT * FROM nodes WHERE parent_node_id = ? ORDER BY layer_index ASC, node_id ASC",
            (str(parent_node_id),),
        ).fetchall()
        return tuple(self._row_to_node(r) for r in rows)


class SqliteKnowledgeRepository(KnowledgeRepository):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save(self, item: KnowledgeItem) -> None:
        active = item.active_version
        with _atomic_write(self._conn):
            self._conn.execute(
                """
                INSERT INTO knowledge_items (
                    item_id, title, owner_node_id, confidentiality, usage_domain,
                    allow_upward_transfer, allowed_layers_json, metadata_json,
                    document_format, source_path, requires_lvm, lvm_notes,
                    active_version_tag, active_content_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    title=excluded.title,
                    owner_node_id=excluded.owner_node_id,
                    confidentiality=excluded.confidentiality,
                    usage_domain=excluded.usage_domain,
                    allow_upward_transfer=excluded.allow_upward_transfer,
                    allowed_layers_json=excluded.allowed_layers_json,
                    metadata_json=excluded.metadata_json,
                    document_format=excluded.document_format,
                    source_path=excluded.source_path,
                    requires_lvm=excluded.requires_lvm,
                    lvm_notes=excluded.lvm_notes,
                    active_version_tag=excluded.active_version_tag,
                    active_content_hash=excluded.active_content_hash
                """,
                (
                    item.item_id,
                    item.title,
                    str(item.scope.owner_node_id),
                    item.scope.confidentiality,
                    item.scope.usage_domain,
                    int(item.scope.allow_upward_transfer),
                    json.dumps([lyr.value for lyr in item.scope.allowed_layer_indices]),
                    encode_metadata(item.metadata),
                    item.document_format.value,
                    item.source_path,
                    int(item.requires_lvm_interpretation),
                    item.lvm_extracted_notes,
                    active.version_tag.tag,
                    active.content_hash,
                ),
            )

            self._conn.execute(
                "UPDATE knowledge_versions SET is_active = 0 WHERE item_id = ?",
                (item.item_id,),
            )
            self._conn.execute(
                "UPDATE knowledge_chunks SET is_active = 0 WHERE source_item_id = ?",
                (item.item_id,),
            )

            for ver in item.versions:
                version_id = f"{item.item_id}:{ver.version_tag.tag}"
                self._conn.execute(
                    """
                    INSERT INTO knowledge_versions (
                        version_id, item_id, sequence_number, version_tag,
                        content_hash, change_reason, metadata_json, previous_version_tag,
                        is_active, diff_summary, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(version_id) DO UPDATE SET
                        content_hash=excluded.content_hash,
                        change_reason=excluded.change_reason,
                        metadata_json=excluded.metadata_json,
                        previous_version_tag=excluded.previous_version_tag,
                        is_active=excluded.is_active,
                        diff_summary=excluded.diff_summary
                    """,
                    (
                        version_id,
                        item.item_id,
                        ver.version_tag.sequence_number,
                        ver.version_tag.tag,
                        ver.content_hash,
                        ver.change_reason,
                        encode_metadata(ver.metadata_snapshot),
                        (
                            json.dumps(encode_version_tag(ver.previous_version_tag))
                            if ver.previous_version_tag is not None
                            else None
                        ),
                        int(ver.is_active),
                        ver.diff_summary,
                        ver.created_at.isoformat(),
                    ),
                )
                kept_chunk_ids = [chk.chunk_id for chk in ver.chunks]
                if kept_chunk_ids:
                    ph = ",".join("?" for _ in kept_chunk_ids)
                    self._conn.execute(
                        f"DELETE FROM knowledge_chunks WHERE version_id = ? AND chunk_id NOT IN ({ph})",
                        [version_id, *kept_chunk_ids],
                    )
                else:
                    self._conn.execute(
                        "DELETE FROM knowledge_chunks WHERE version_id = ?",
                        (version_id,),
                    )

                for chk in ver.chunks:
                    self._conn.execute(
                        """
                        INSERT INTO knowledge_chunks (
                            chunk_id, source_item_id, version_id, version_seq, version_tag,
                            sequence_index, node_id, confidentiality, domain, text,
                            normalized_text, inherited_metadata_json, source_reference_json,
                            context_boundary_start, context_boundary_end, is_active
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(chunk_id) DO UPDATE SET
                            sequence_index=excluded.sequence_index,
                            node_id=excluded.node_id,
                            confidentiality=excluded.confidentiality,
                            domain=excluded.domain,
                            text=excluded.text,
                            normalized_text=excluded.normalized_text,
                            inherited_metadata_json=excluded.inherited_metadata_json,
                            source_reference_json=excluded.source_reference_json,
                            context_boundary_start=excluded.context_boundary_start,
                            context_boundary_end=excluded.context_boundary_end,
                            is_active=excluded.is_active
                        """,
                        (
                            chk.chunk_id,
                            chk.source_item_id,
                            version_id,
                            ver.version_tag.sequence_number,
                            ver.version_tag.tag,
                            chk.sequence_index,
                            str(chk.inherited_metadata.node_id),
                            chk.inherited_metadata.confidentiality,
                            chk.inherited_metadata.domain,
                            chk.text,
                            chk.normalized_text,
                            encode_metadata(chk.inherited_metadata),
                            encode_source_ref(chk.source_reference),
                            chk.context_boundary_start,
                            chk.context_boundary_end,
                            int(ver.is_active),
                        ),
                    )
            _flush_outbox_events(self._conn, item)

    def _rows_to_items(self, item_rows: Sequence[sqlite3.Row]) -> tuple[KnowledgeItem, ...]:
        if not item_rows:
            return ()
        item_ids = [r["item_id"] for r in item_rows]
        ph = ",".join("?" for _ in item_ids)
        ver_rows = self._conn.execute(
            f"SELECT * FROM knowledge_versions WHERE item_id IN ({ph}) ORDER BY item_id ASC, sequence_number ASC",
            item_ids,
        ).fetchall()
        chk_rows = self._conn.execute(
            f"SELECT * FROM knowledge_chunks WHERE source_item_id IN ({ph}) ORDER BY source_item_id ASC, version_seq ASC, sequence_index ASC",
            item_ids,
        ).fetchall()

        chunks_by_ver: dict[str, list[KnowledgeChunk]] = {}
        for cr in chk_rows:
            chunks_by_ver.setdefault(cr["version_id"], []).append(decode_chunk_row(cr))

        vers_by_item: dict[str, list[Any]] = {}
        for vr in ver_rows:
            vers_by_item.setdefault(vr["item_id"], []).append(
                decode_version_row(vr, chunks_by_ver.get(vr["version_id"], ()))
            )

        built: list[KnowledgeItem] = []
        for row in item_rows:
            item_id = row["item_id"]
            versions = vers_by_item.get(item_id, [])
            if not versions:
                raise DomainValidationError(
                    f"Corrupted KnowledgeItem '{item_id}': no KnowledgeVersion rows found."
                )
            scope = KnowledgeScope(
                owner_node_id=NodeIdentifier(row["owner_node_id"]),
                confidentiality=row["confidentiality"],
                usage_domain=row["usage_domain"],
                allow_upward_transfer=bool(row["allow_upward_transfer"]),
                allowed_layer_indices=tuple(
                    LayerIndex(int(x)) for x in json.loads(row["allowed_layers_json"])
                ),
            )
            built.append(
                KnowledgeItem.rehydrate(
                    item_id=item_id,
                    title=row["title"],
                    scope=scope,
                    metadata=decode_metadata(row["metadata_json"]),
                    document_format=DocumentFormat(row["document_format"]),
                    versions=versions,
                    source_path=row["source_path"],
                    requires_lvm_interpretation=bool(row["requires_lvm"]),
                    lvm_extracted_notes=row["lvm_notes"],
                )
            )
        return tuple(built)

    def get_by_id(self, item_id: str) -> KnowledgeItem | None:
        row = self._conn.execute(
            "SELECT * FROM knowledge_items WHERE item_id = ?", (item_id,)
        ).fetchone()
        return self._rows_to_items((row,))[0] if row is not None else None

    def list_by_node(self, node_id: NodeIdentifier) -> Sequence[KnowledgeItem]:
        rows = self._conn.execute(
            "SELECT * FROM knowledge_items WHERE owner_node_id = ? ORDER BY item_id ASC",
            (str(node_id),),
        ).fetchall()
        return self._rows_to_items(rows)

    def find_by_active_content_hash(self, content_hash: str) -> Sequence[KnowledgeItem]:
        rows = self._conn.execute(
            "SELECT * FROM knowledge_items WHERE active_content_hash = ?",
            (content_hash,),
        ).fetchall()
        return self._rows_to_items(rows)

    def list_active_chunks_by_node(self, node_id: NodeIdentifier) -> Sequence[KnowledgeChunk]:
        rows = self._conn.execute(
            "SELECT * FROM knowledge_chunks WHERE node_id = ? AND is_active = 1 ORDER BY source_item_id ASC, sequence_index ASC",
            (str(node_id),),
        ).fetchall()
        return tuple(decode_chunk_row(r) for r in rows)


class SqliteIssueRepository(IssueRepository):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save(self, issue: Issue) -> None:
        now_iso = utc_now().isoformat()
        with _atomic_write(self._conn):
            self._conn.execute(
                """
                INSERT INTO issues (
                    issue_id, node_id, title, description, metadata_json,
                    status, priority, progress, proposed_solution, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(issue_id) DO UPDATE SET
                    node_id=excluded.node_id,
                    title=excluded.title,
                    description=excluded.description,
                    metadata_json=excluded.metadata_json,
                    status=excluded.status,
                    priority=excluded.priority,
                    progress=excluded.progress,
                    proposed_solution=excluded.proposed_solution,
                    updated_at=excluded.updated_at
                """,
                (
                    issue.issue_id,
                    str(issue.node_id),
                    issue.title,
                    issue.description,
                    encode_metadata(issue.metadata),
                    issue.status.value,
                    issue.priority,
                    issue.progress.value,
                    issue.proposed_solution,
                    now_iso,
                    now_iso,
                ),
            )
            kept_sub_ids = [sub.sub_issue_id for sub in issue.sub_issues]
            if kept_sub_ids:
                ph = ",".join("?" for _ in kept_sub_ids)
                self._conn.execute(
                    f"DELETE FROM sub_issues WHERE parent_issue_id = ? AND sub_issue_id NOT IN ({ph})",
                    [issue.issue_id, *kept_sub_ids],
                )
            else:
                self._conn.execute(
                    "DELETE FROM sub_issues WHERE parent_issue_id = ?", (issue.issue_id,)
                )
            for sub in issue.sub_issues:
                sub_meta = getattr(sub, "metadata", None)
                self._conn.execute(
                    """
                    INSERT INTO sub_issues (
                        sub_issue_id, parent_issue_id, title, description, relative_order,
                        status, progress, dependency_ids_json, metadata_json,
                        linked_knowledge_ids_json, candidate_executor_ids_json, proposed_solution
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(sub_issue_id) DO UPDATE SET
                        parent_issue_id=excluded.parent_issue_id,
                        title=excluded.title,
                        description=excluded.description,
                        relative_order=excluded.relative_order,
                        status=excluded.status,
                        progress=excluded.progress,
                        dependency_ids_json=excluded.dependency_ids_json,
                        metadata_json=excluded.metadata_json,
                        linked_knowledge_ids_json=excluded.linked_knowledge_ids_json,
                        candidate_executor_ids_json=excluded.candidate_executor_ids_json,
                        proposed_solution=excluded.proposed_solution
                    """,
                    (
                        sub.sub_issue_id,
                        sub.parent_issue_id,
                        sub.title,
                        sub.description,
                        sub.relative_order,
                        sub.status.value,
                        sub.progress.value,
                        json.dumps(list(sub.dependency_sub_issue_ids), ensure_ascii=False),
                        encode_metadata(sub_meta) if sub_meta is not None else None,
                        json.dumps(
                            list(getattr(sub, "linked_knowledge_ids", ())), ensure_ascii=False
                        ),
                        json.dumps(
                            list(getattr(sub, "candidate_executor_ids", ())), ensure_ascii=False
                        ),
                        getattr(sub, "proposed_solution", None),
                    ),
                )
            _flush_outbox_events(self._conn, issue)

    @staticmethod
    def _decode_sub_row(sr: sqlite3.Row) -> SubIssue:
        kwargs: dict[str, Any] = {
            "sub_issue_id": sr["sub_issue_id"],
            "parent_issue_id": sr["parent_issue_id"],
            "title": sr["title"],
            "description": sr["description"],
            "relative_order": int(sr["relative_order"]),
            "status": sr["status"],
            "progress": ProgressPercentage(float(sr["progress"])),
            "dependency_sub_issue_ids": tuple(json.loads(sr["dependency_ids_json"])),
        }
        if sr["metadata_json"] is not None:
            kwargs["metadata"] = decode_metadata(sr["metadata_json"])
        linked = json.loads(sr["linked_knowledge_ids_json"])
        if linked:
            kwargs["linked_knowledge_ids"] = tuple(linked)
        cands = json.loads(sr["candidate_executor_ids_json"])
        if cands:
            kwargs["candidate_executor_ids"] = tuple(cands)
        if sr["proposed_solution"] is not None:
            kwargs["proposed_solution"] = sr["proposed_solution"]
        return SubIssue(**kwargs)

    def _rows_to_issues(self, issue_rows: Sequence[sqlite3.Row]) -> tuple[Issue, ...]:
        if not issue_rows:
            return ()
        issue_ids = [r["issue_id"] for r in issue_rows]
        ph = ",".join("?" for _ in issue_ids)
        sub_rows = self._conn.execute(
            f"SELECT * FROM sub_issues WHERE parent_issue_id IN ({ph}) ORDER BY parent_issue_id ASC, relative_order ASC",
            issue_ids,
        ).fetchall()
        subs_by_issue: dict[str, list[SubIssue]] = {}
        for sr in sub_rows:
            subs_by_issue.setdefault(sr["parent_issue_id"], []).append(self._decode_sub_row(sr))

        built: list[Issue] = []
        for row in issue_rows:
            iss = Issue(
                issue_id=row["issue_id"],
                node_id=NodeIdentifier(row["node_id"]),
                title=row["title"],
                description=row["description"],
                metadata=decode_metadata(row["metadata_json"]),
                status=IssueStatus(row["status"]),
                priority=row["priority"],
                progress=ProgressPercentage(float(row["progress"])),
                sub_issues=subs_by_issue.get(row["issue_id"], ()),
                proposed_solution=row["proposed_solution"],
            )
            iss.pull_domain_events()
            built.append(iss)
        return tuple(built)

    def get_by_id(self, issue_id: str) -> Issue | None:
        row = self._conn.execute(
            "SELECT * FROM issues WHERE issue_id = ?", (issue_id,)
        ).fetchone()
        return self._rows_to_issues((row,))[0] if row is not None else None

    def list_by_node(self, node_id: NodeIdentifier) -> Sequence[Issue]:
        rows = self._conn.execute(
            "SELECT * FROM issues WHERE node_id = ? ORDER BY issue_id ASC",
            (str(node_id),),
        ).fetchall()
        return self._rows_to_issues(rows)


class SqliteExecutorRepository(ExecutorRepository):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save(self, executor: Executor) -> None:
        with _atomic_write(self._conn):
            self._conn.execute(
                """
                INSERT INTO executors (
                    executor_id, name, node_id, organizational_role, executor_type,
                    expertise_domains_json, technical_tags_json, past_project_ids_json,
                    authored_knowledge_ids_json, past_issue_ids_json,
                    availability_status, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(executor_id) DO UPDATE SET
                    name=excluded.name,
                    node_id=excluded.node_id,
                    organizational_role=excluded.organizational_role,
                    executor_type=excluded.executor_type,
                    expertise_domains_json=excluded.expertise_domains_json,
                    technical_tags_json=excluded.technical_tags_json,
                    past_project_ids_json=excluded.past_project_ids_json,
                    authored_knowledge_ids_json=excluded.authored_knowledge_ids_json,
                    past_issue_ids_json=excluded.past_issue_ids_json,
                    availability_status=excluded.availability_status,
                    metadata_json=excluded.metadata_json
                """,
                (
                    executor.executor_id,
                    executor.name,
                    str(executor.node_id),
                    executor.organizational_role,
                    executor.executor_type.value,
                    json.dumps(list(executor.expertise_domains), ensure_ascii=False),
                    json.dumps(list(executor.technical_tags), ensure_ascii=False),
                    json.dumps(list(executor.past_project_ids), ensure_ascii=False),
                    json.dumps(list(executor.authored_knowledge_ids), ensure_ascii=False),
                    json.dumps(list(executor.past_issue_ids), ensure_ascii=False),
                    executor.availability_status.value,
                    json.dumps(dict(executor.metadata), ensure_ascii=False),
                ),
            )
            _flush_outbox_events(self._conn, executor)

    @staticmethod
    def _row_to_executor(row: sqlite3.Row) -> Executor:
        ex = Executor(
            executor_id=row["executor_id"],
            name=row["name"],
            node_id=NodeIdentifier(row["node_id"]),
            organizational_role=row["organizational_role"],
            executor_type=row["executor_type"],
            expertise_domains=json.loads(row["expertise_domains_json"]),
            technical_tags=json.loads(row["technical_tags_json"]),
            past_project_ids=json.loads(row["past_project_ids_json"]),
            authored_knowledge_ids=json.loads(row["authored_knowledge_ids_json"]),
            past_issue_ids=json.loads(row["past_issue_ids_json"]),
            availability_status=row["availability_status"],
            metadata=json.loads(row["metadata_json"]) if row["metadata_json"] else None,
        )
        ex.pull_domain_events()
        return ex

    def get_by_id(self, executor_id: str) -> Executor | None:
        row = self._conn.execute(
            "SELECT * FROM executors WHERE executor_id = ?", (executor_id,)
        ).fetchone()
        return self._row_to_executor(row) if row is not None else None

    def list_by_node(self, node_id: NodeIdentifier) -> Sequence[Executor]:
        rows = self._conn.execute(
            "SELECT * FROM executors WHERE node_id = ? ORDER BY executor_id ASC",
            (str(node_id),),
        ).fetchall()
        return tuple(self._row_to_executor(r) for r in rows)

    def find_by_expertise(
        self, domain_keyword: str, node_id: NodeIdentifier | None = None
    ) -> Sequence[Executor]:
        if node_id is not None:
            candidates = self.list_by_node(node_id)
        else:
            rows = self._conn.execute(
                "SELECT * FROM executors ORDER BY executor_id ASC"
            ).fetchall()
            candidates = tuple(self._row_to_executor(r) for r in rows)
        return tuple(ex for ex in candidates if ex.matches_expertise(domain_keyword))


class SqliteIKERepository(IKERepository):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save(self, relationship: IKERelationship) -> None:
        with _atomic_write(self._conn):
            self._conn.execute(
                """
                INSERT INTO ike_relationships (
                    relationship_id, node_id, relationship_type, source_entity_id,
                    target_entity_id, confidence, created_in_version_seq,
                    created_in_version_tag, evidence_reference
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id, relationship_type, source_entity_id, target_entity_id) DO UPDATE SET
                    confidence=excluded.confidence,
                    created_in_version_seq=excluded.created_in_version_seq,
                    created_in_version_tag=excluded.created_in_version_tag,
                    evidence_reference=excluded.evidence_reference
                """,
                (
                    relationship.relationship_id,
                    str(relationship.node_id),
                    relationship.relationship_type.value,
                    relationship.source_entity_id,
                    relationship.target_entity_id,
                    relationship.confidence.value,
                    relationship.created_in_version.sequence_number,
                    relationship.created_in_version.tag,
                    relationship.evidence_reference,
                ),
            )
            _flush_outbox_events(self._conn, relationship)

    @staticmethod
    def _row_to_ike(row: sqlite3.Row) -> IKERelationship:
        rel = IKERelationship(
            relationship_id=row["relationship_id"],
            node_id=NodeIdentifier(row["node_id"]),
            relationship_type=row["relationship_type"],
            source_entity_id=row["source_entity_id"],
            target_entity_id=row["target_entity_id"],
            confidence=SimilarityScore(float(row["confidence"])),
            created_in_version=VersionTag(
                sequence_number=int(row["created_in_version_seq"]),
                tag=row["created_in_version_tag"],
            ),
            evidence_reference=row["evidence_reference"],
        )
        rel.pull_domain_events()
        return rel

    def get_by_id(self, relationship_id: str) -> IKERelationship | None:
        row = self._conn.execute(
            "SELECT * FROM ike_relationships WHERE relationship_id = ?", (relationship_id,)
        ).fetchone()
        return self._row_to_ike(row) if row is not None else None

    def list_by_node(self, node_id: NodeIdentifier) -> Sequence[IKERelationship]:
        rows = self._conn.execute(
            "SELECT * FROM ike_relationships WHERE node_id = ? ORDER BY relationship_id ASC",
            (str(node_id),),
        ).fetchall()
        return tuple(self._row_to_ike(r) for r in rows)

    def list_by_source(self, source_entity_id: str) -> Sequence[IKERelationship]:
        rows = self._conn.execute(
            "SELECT * FROM ike_relationships WHERE source_entity_id = ? ORDER BY relationship_id ASC",
            (source_entity_id,),
        ).fetchall()
        return tuple(self._row_to_ike(r) for r in rows)


class SqliteTransferPackageRepository(TransferPackageRepository):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save(self, package: TransferPackage) -> None:
        score_json = encode_judge_score(package.judge_score)
        with _atomic_write(self._conn):
            self._conn.execute(
                """
                INSERT INTO transfer_packages (
                    package_id, source_node_id, target_parent_node_id, target_layer_index,
                    detail_level, version_seq, version_tag, reporting_phase,
                    payload_sections_json, source_references_json,
                    ai_improvement_suggestions_json, status,
                    judge_score_json, previous_accepted_package_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(package_id) DO UPDATE SET
                    detail_level=excluded.detail_level,
                    reporting_phase=excluded.reporting_phase,
                    payload_sections_json=excluded.payload_sections_json,
                    source_references_json=excluded.source_references_json,
                    ai_improvement_suggestions_json=excluded.ai_improvement_suggestions_json,
                    status=excluded.status,
                    judge_score_json=excluded.judge_score_json,
                    previous_accepted_package_id=excluded.previous_accepted_package_id
                """,
                (
                    package.package_id,
                    str(package.source_node_id),
                    str(package.target_parent_node_id),
                    package.target_layer_index.value,
                    str(package.detail_level),
                    package.version_tag.sequence_number,
                    package.version_tag.tag,
                    package.reporting_phase,
                    json.dumps(dict(package.payload_sections), ensure_ascii=False),
                    json.dumps(list(package.source_references), ensure_ascii=False),
                    json.dumps(list(package.ai_improvement_suggestions), ensure_ascii=False),
                    package.status.value,
                    score_json,
                    package.previous_accepted_package_id,
                    package.created_at.isoformat(),
                ),
            )
            if package.judge_score is not None and score_json is not None:
                js = package.judge_score
                self._conn.execute(
                    """
                    INSERT INTO judge_scores (
                        score_id, target_artifact_id, target_type, node_id,
                        total_score, passed, explanation, payload_json, created_at
                    ) VALUES (?, ?, 'transfer_package', ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(score_id) DO UPDATE SET
                        total_score=excluded.total_score,
                        passed=excluded.passed,
                        explanation=excluded.explanation,
                        payload_json=excluded.payload_json
                    """,
                    (
                        js.score_id,
                        js.target_artifact_id,
                        str(package.source_node_id),
                        js.total_score,
                        int(js.passed),
                        js.explanation,
                        score_json,
                        package.created_at.isoformat(),
                    ),
                )
                _flush_outbox_events(self._conn, js)
            _flush_outbox_events(self._conn, package)

    @staticmethod
    def _row_to_package(row: sqlite3.Row) -> TransferPackage:
        pkg = TransferPackage(
            package_id=row["package_id"],
            source_node_id=NodeIdentifier(row["source_node_id"]),
            target_parent_node_id=NodeIdentifier(row["target_parent_node_id"]),
            target_layer_index=LayerIndex(int(row["target_layer_index"])),
            detail_level=TransferDetailLevel(row["detail_level"]),
            version_tag=VersionTag(
                sequence_number=int(row["version_seq"]), tag=row["version_tag"]
            ),
            reporting_phase=row["reporting_phase"],
            payload_sections=json.loads(row["payload_sections_json"]),
            source_references=json.loads(row["source_references_json"]),
            max_length=0,
            previous_accepted_package_id=row["previous_accepted_package_id"],
            created_at=datetime.fromisoformat(row["created_at"]),
            ai_improvement_suggestions=json.loads(row["ai_improvement_suggestions_json"]),
            status=TransferPackageStatus(row["status"]),
            judge_score=decode_judge_score(row["judge_score_json"]),
        )
        pkg.pull_domain_events()
        return pkg

    def get_by_id(self, package_id: str) -> TransferPackage | None:
        row = self._conn.execute(
            "SELECT * FROM transfer_packages WHERE package_id = ?", (package_id,)
        ).fetchone()
        return self._row_to_package(row) if row is not None else None

    def list_by_node(self, source_node_id: NodeIdentifier) -> Sequence[TransferPackage]:
        rows = self._conn.execute(
            "SELECT * FROM transfer_packages WHERE source_node_id = ? ORDER BY version_seq ASC",
            (str(source_node_id),),
        ).fetchall()
        return tuple(self._row_to_package(r) for r in rows)

    def get_latest_by_node(self, source_node_id: NodeIdentifier) -> TransferPackage | None:
        row = self._conn.execute(
            "SELECT * FROM transfer_packages WHERE source_node_id = ? ORDER BY version_seq DESC LIMIT 1",
            (str(source_node_id),),
        ).fetchone()
        return self._row_to_package(row) if row is not None else None

    def get_latest_accepted_by_node(self, source_node_id: NodeIdentifier) -> TransferPackage | None:
        row = self._conn.execute(
            "SELECT * FROM transfer_packages WHERE source_node_id = ? AND status = ? ORDER BY version_seq DESC LIMIT 1",
            (str(source_node_id), TransferPackageStatus.ACCEPTED.value),
        ).fetchone()
        return self._row_to_package(row) if row is not None else None


class SqliteRFPRepository(RFPRepository):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save_rfp(self, rfp: RFP) -> None:
        with _atomic_write(self._conn):
            self._conn.execute(
                """
                INSERT INTO rfps (
                    rfp_id, node_id, origin_issue_id, knowledge_item_id, title,
                    problem_statement, scope, technical_requirements_json,
                    expected_deliverables_json, evaluation_criteria_json,
                    constraints_json, required_expertise_json,
                    research_gaps_json, expected_documents_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rfp_id) DO UPDATE SET
                    node_id=excluded.node_id,
                    origin_issue_id=excluded.origin_issue_id,
                    knowledge_item_id=excluded.knowledge_item_id,
                    title=excluded.title,
                    problem_statement=excluded.problem_statement,
                    scope=excluded.scope,
                    technical_requirements_json=excluded.technical_requirements_json,
                    expected_deliverables_json=excluded.expected_deliverables_json,
                    evaluation_criteria_json=excluded.evaluation_criteria_json,
                    constraints_json=excluded.constraints_json,
                    required_expertise_json=excluded.required_expertise_json,
                    research_gaps_json=excluded.research_gaps_json,
                    expected_documents_json=excluded.expected_documents_json
                """,
                (
                    rfp.rfp_id,
                    str(rfp.node_id),
                    rfp.origin_issue_id,
                    rfp.knowledge_item_id,
                    rfp.title,
                    rfp.problem_statement,
                    rfp.scope,
                    json.dumps(list(rfp.technical_requirements), ensure_ascii=False),
                    json.dumps(list(rfp.expected_deliverables), ensure_ascii=False),
                    json.dumps(list(rfp.evaluation_criteria), ensure_ascii=False),
                    json.dumps(list(rfp.constraints), ensure_ascii=False),
                    json.dumps(list(rfp.required_expertise), ensure_ascii=False),
                    json.dumps(list(rfp.research_gaps), ensure_ascii=False),
                    json.dumps(list(rfp.expected_documents), ensure_ascii=False),
                    utc_now().isoformat(),
                ),
            )
            _flush_outbox_events(self._conn, rfp)

    @staticmethod
    def _row_to_rfp(row: sqlite3.Row) -> RFP:
        r = RFP(
            rfp_id=row["rfp_id"],
            node_id=NodeIdentifier(row["node_id"]),
            origin_issue_id=row["origin_issue_id"],
            title=row["title"],
            problem_statement=row["problem_statement"],
            scope=row["scope"],
            technical_requirements=json.loads(row["technical_requirements_json"]),
            expected_deliverables=json.loads(row["expected_deliverables_json"]),
            evaluation_criteria=json.loads(row["evaluation_criteria_json"]),
            constraints=json.loads(row["constraints_json"]),
            required_expertise=json.loads(row["required_expertise_json"]),
            research_gaps=json.loads(row["research_gaps_json"]),
            knowledge_item_id=row["knowledge_item_id"],
            expected_documents=json.loads(row["expected_documents_json"]),
        )
        r.pull_domain_events()
        return r

    def get_rfp_by_id(self, rfp_id: str) -> RFP | None:
        row = self._conn.execute("SELECT * FROM rfps WHERE rfp_id = ?", (rfp_id,)).fetchone()
        return self._row_to_rfp(row) if row is not None else None

    def list_rfps_by_node(self, node_id: NodeIdentifier) -> Sequence[RFP]:
        rows = self._conn.execute(
            "SELECT * FROM rfps WHERE node_id = ? ORDER BY rfp_id ASC", (str(node_id),)
        ).fetchall()
        return tuple(self._row_to_rfp(r) for r in rows)

    def save_proposal(self, proposal: Proposal) -> None:
        with _atomic_write(self._conn):
            self._conn.execute(
                """
                INSERT INTO proposals (
                    proposal_id, rfp_id, proposer_name, proposed_methodology,
                    technical_summary, meets_mandatory_requirements, evaluation_score, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(proposal_id) DO UPDATE SET
                    rfp_id=excluded.rfp_id,
                    proposer_name=excluded.proposer_name,
                    proposed_methodology=excluded.proposed_methodology,
                    technical_summary=excluded.technical_summary,
                    meets_mandatory_requirements=excluded.meets_mandatory_requirements,
                    evaluation_score=excluded.evaluation_score,
                    status=excluded.status
                """,
                (
                    proposal.proposal_id,
                    proposal.rfp_id,
                    proposal.proposer_name,
                    proposal.proposed_methodology,
                    proposal.technical_summary,
                    int(proposal.meets_mandatory_requirements),
                    proposal.evaluation_score,
                    proposal.status,
                ),
            )
            _flush_outbox_events(self._conn, proposal)

    @staticmethod
    def _row_to_proposal(row: sqlite3.Row) -> Proposal:
        p = Proposal(
            proposal_id=row["proposal_id"],
            rfp_id=row["rfp_id"],
            proposer_name=row["proposer_name"],
            proposed_methodology=row["proposed_methodology"],
            technical_summary=row["technical_summary"],
            meets_mandatory_requirements=bool(row["meets_mandatory_requirements"]),
            evaluation_score=row["evaluation_score"],
            status=row["status"],
        )
        p.pull_domain_events()
        return p

    def get_proposal_by_id(self, proposal_id: str) -> Proposal | None:
        row = self._conn.execute(
            "SELECT * FROM proposals WHERE proposal_id = ?", (proposal_id,)
        ).fetchone()
        return self._row_to_proposal(row) if row is not None else None

    def list_proposals_by_rfp(self, rfp_id: str) -> Sequence[Proposal]:
        rows = self._conn.execute(
            "SELECT * FROM proposals WHERE rfp_id = ? ORDER BY proposal_id ASC", (rfp_id,)
        ).fetchall()
        return tuple(self._row_to_proposal(r) for r in rows)

    def save_feedback_report(self, report: FeedbackReport) -> None:
        with _atomic_write(self._conn):
            self._conn.execute(
                """
                INSERT INTO feedback_reports (
                    feedback_id, proposal_id, rfp_id, strengths_json, weaknesses_json,
                    missing_requirements_json, technical_risks_json,
                    ambiguous_assumptions_json, clarifications_needed_json,
                    suggested_score, recommendation, criterion_references_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(proposal_id) DO UPDATE SET
                    feedback_id=excluded.feedback_id,
                    rfp_id=excluded.rfp_id,
                    strengths_json=excluded.strengths_json,
                    weaknesses_json=excluded.weaknesses_json,
                    missing_requirements_json=excluded.missing_requirements_json,
                    technical_risks_json=excluded.technical_risks_json,
                    ambiguous_assumptions_json=excluded.ambiguous_assumptions_json,
                    clarifications_needed_json=excluded.clarifications_needed_json,
                    suggested_score=excluded.suggested_score,
                    recommendation=excluded.recommendation,
                    criterion_references_json=excluded.criterion_references_json
                """,
                (
                    report.feedback_id,
                    report.proposal_id,
                    report.rfp_id,
                    json.dumps(list(report.strengths), ensure_ascii=False),
                    json.dumps(list(report.weaknesses), ensure_ascii=False),
                    json.dumps(list(report.missing_requirements), ensure_ascii=False),
                    json.dumps(list(report.technical_risks), ensure_ascii=False),
                    json.dumps(list(report.ambiguous_assumptions), ensure_ascii=False),
                    json.dumps(list(report.clarifications_needed), ensure_ascii=False),
                    report.suggested_score,
                    report.recommendation.value,
                    json.dumps(list(report.criterion_references), ensure_ascii=False),
                ),
            )
            _flush_outbox_events(self._conn, report)

    def get_feedback_by_proposal(self, proposal_id: str) -> FeedbackReport | None:
        row = self._conn.execute(
            "SELECT * FROM feedback_reports WHERE proposal_id = ?", (proposal_id,)
        ).fetchone()
        if row is None:
            return None
        fb = FeedbackReport(
            feedback_id=row["feedback_id"],
            proposal_id=row["proposal_id"],
            rfp_id=row["rfp_id"],
            strengths=json.loads(row["strengths_json"]),
            weaknesses=json.loads(row["weaknesses_json"]),
            missing_requirements=json.loads(row["missing_requirements_json"]),
            technical_risks=json.loads(row["technical_risks_json"]),
            suggested_score=float(row["suggested_score"]),
            recommendation=row["recommendation"],
            criterion_references=json.loads(row["criterion_references_json"]),
            ambiguous_assumptions=json.loads(row["ambiguous_assumptions_json"]),
            clarifications_needed=json.loads(row["clarifications_needed_json"]),
        )
        fb.pull_domain_events()
        return fb


class SqliteModelRegistryRepository(ModelRegistryRepository):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save(self, model_spec: OfflineModelSpec) -> None:
        with _atomic_write(self._conn):
            self._conn.execute(
                """
                INSERT INTO offline_models (
                    model_id, role, provider_endpoint, context_window, max_output_tokens,
                    temperature_default, supported_tasks_json, hardware_constraints_json,
                    source_name, weights_format, local_weights_path, evaluation_notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    role=excluded.role,
                    provider_endpoint=excluded.provider_endpoint,
                    context_window=excluded.context_window,
                    max_output_tokens=excluded.max_output_tokens,
                    temperature_default=excluded.temperature_default,
                    supported_tasks_json=excluded.supported_tasks_json,
                    hardware_constraints_json=excluded.hardware_constraints_json,
                    source_name=excluded.source_name,
                    weights_format=excluded.weights_format,
                    local_weights_path=excluded.local_weights_path,
                    evaluation_notes=excluded.evaluation_notes
                """,
                (
                    model_spec.model_id,
                    model_spec.role.value,
                    model_spec.provider_endpoint,
                    model_spec.context_window,
                    model_spec.max_output_tokens,
                    model_spec.temperature_default,
                    json.dumps(list(model_spec.supported_tasks), ensure_ascii=False),
                    encode_hardware(model_spec.hardware_constraints),
                    model_spec.source_name,
                    model_spec.weights_format,
                    model_spec.local_weights_path,
                    model_spec.evaluation_notes,
                ),
            )
            _flush_outbox_events(self._conn, model_spec)

    @staticmethod
    def _row_to_model(row: sqlite3.Row) -> OfflineModelSpec:
        m = OfflineModelSpec(
            model_id=row["model_id"],
            role=row["role"],
            provider_endpoint=row["provider_endpoint"],
            context_window=int(row["context_window"]),
            max_output_tokens=int(row["max_output_tokens"]),
            temperature_default=float(row["temperature_default"]),
            supported_tasks=json.loads(row["supported_tasks_json"]),
            hardware_constraints=decode_hardware(row["hardware_constraints_json"]),
            source_name=row["source_name"],
            weights_format=row["weights_format"],
            local_weights_path=row["local_weights_path"],
            evaluation_notes=row["evaluation_notes"],
        )
        m.pull_domain_events()
        return m

    def get_by_id(self, model_id: str) -> OfflineModelSpec | None:
        row = self._conn.execute(
            "SELECT * FROM offline_models WHERE model_id = ?", (model_id,)
        ).fetchone()
        return self._row_to_model(row) if row is not None else None

    def get_by_role(self, role: ModelRole | str) -> OfflineModelSpec | None:
        target = role if isinstance(role, ModelRole) else ModelRole(str(role).lower())
        row = self._conn.execute(
            "SELECT * FROM offline_models WHERE role = ? LIMIT 1", (target.value,)
        ).fetchone()
        return self._row_to_model(row) if row is not None else None

    def list_all(self) -> Sequence[OfflineModelSpec]:
        rows = self._conn.execute("SELECT * FROM offline_models ORDER BY model_id ASC").fetchall()
        return tuple(self._row_to_model(r) for r in rows)


class SqlitePromptTemplateRepository(PromptTemplateRepository):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def _upsert_row(
        self,
        *,
        prompt_id: str,
        version_tag: str,
        version_seq: int,
        task_type: str,
        is_active: int,
        last_updated: str,
        target_model_id: str,
        system_template: str,
        user_template: str,
        required_variables: Sequence[str],
        expected_output_format: ExpectedOutputFormat,
        citation_policy: str,
        judge_rubric_id: str,
        history_json: str,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO prompt_templates (
                prompt_id, version_tag, version_seq, task_type, is_active,
                last_updated, target_model_id, system_template, user_template,
                required_variables_json, expected_output_format_json,
                citation_policy, judge_rubric_id, history_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(prompt_id, version_tag) DO UPDATE SET
                is_active=excluded.is_active,
                last_updated=excluded.last_updated,
                target_model_id=excluded.target_model_id,
                system_template=excluded.system_template,
                user_template=excluded.user_template,
                required_variables_json=excluded.required_variables_json,
                expected_output_format_json=excluded.expected_output_format_json,
                citation_policy=excluded.citation_policy,
                judge_rubric_id=excluded.judge_rubric_id,
                history_json=excluded.history_json
            """,
            (
                prompt_id,
                version_tag,
                version_seq,
                task_type,
                is_active,
                last_updated,
                target_model_id,
                system_template,
                user_template,
                json.dumps(list(required_variables), ensure_ascii=False),
                json.dumps(
                    {
                        "format": expected_output_format.format,
                        "required_keys": list(expected_output_format.required_keys),
                    },
                    ensure_ascii=False,
                ),
                citation_policy,
                judge_rubric_id,
                history_json,
            ),
        )

    def save(self, template: PromptTemplate) -> None:
        with _atomic_write(self._conn):
            self._conn.execute(
                "UPDATE prompt_templates SET is_active = 0 WHERE prompt_id = ?",
                (template.prompt_id,),
            )
            for hist in template.history:
                self._upsert_row(
                    prompt_id=template.prompt_id,
                    version_tag=hist.version.tag,
                    version_seq=hist.version.sequence_number,
                    task_type=template.task_type.value,
                    is_active=0,
                    last_updated=hist.last_updated,
                    target_model_id=template.target_model_id,
                    system_template=hist.system_template,
                    user_template=hist.user_template,
                    required_variables=hist.required_variables,
                    expected_output_format=hist.expected_output_format,
                    citation_policy=hist.citation_policy.value,
                    judge_rubric_id=hist.judge_rubric_id,
                    history_json="[]",
                )
            self._upsert_row(
                prompt_id=template.prompt_id,
                version_tag=template.version.tag,
                version_seq=template.version.sequence_number,
                task_type=template.task_type.value,
                is_active=1,
                last_updated=template.last_updated,
                target_model_id=template.target_model_id,
                system_template=template.system_template,
                user_template=template.user_template,
                required_variables=template.required_variables,
                expected_output_format=template.expected_output_format,
                citation_policy=template.citation_policy.value,
                judge_rubric_id=template.judge_rubric_id,
                history_json=encode_prompt_history(template.history),
            )
            _flush_outbox_events(self._conn, template)

    @staticmethod
    def _row_to_template(row: sqlite3.Row) -> PromptTemplate:
        t = PromptTemplate(
            prompt_id=row["prompt_id"],
            task_type=row["task_type"],
            version=VersionTag(
                sequence_number=int(row["version_seq"]), tag=row["version_tag"]
            ),
            last_updated=row["last_updated"],
            target_model_id=row["target_model_id"],
            system_template=row["system_template"],
            user_template=row["user_template"],
            required_variables=json.loads(row["required_variables_json"]),
            expected_output_format=ExpectedOutputFormat.from_dict(
                json.loads(row["expected_output_format_json"])
            ),
            citation_policy=CitationPolicy(row["citation_policy"]),
            judge_rubric_id=row["judge_rubric_id"],
            history=decode_prompt_history(row["history_json"]),
        )
        t.pull_domain_events()
        return t

    def get_active_by_id(self, prompt_id: str) -> PromptTemplate | None:
        row = self._conn.execute(
            "SELECT * FROM prompt_templates WHERE prompt_id = ? AND is_active = 1 LIMIT 1",
            (prompt_id,),
        ).fetchone()
        return self._row_to_template(row) if row is not None else None

    def get_by_id_and_version(
        self, template_id: str, version_tag: VersionTag | str
    ) -> PromptTemplate | None:
        tag = version_tag.tag if isinstance(version_tag, VersionTag) else str(version_tag).strip()
        row = self._conn.execute(
            "SELECT * FROM prompt_templates WHERE prompt_id = ? AND version_tag = ?",
            (template_id, tag),
        ).fetchone()
        if row is not None:
            return self._row_to_template(row)
        active = self.get_active_by_id(template_id)
        return active.get_version_snapshot(tag) if active is not None else None

    def get_latest_by_task(self, task_category: PromptTaskCategory | str) -> PromptTemplate | None:
        cat = (
            task_category
            if isinstance(task_category, PromptTaskCategory)
            else PromptTaskCategory(str(task_category))
        )
        row = self._conn.execute(
            "SELECT * FROM prompt_templates WHERE task_type = ? AND is_active = 1 ORDER BY version_seq DESC LIMIT 1",
            (cat.value,),
        ).fetchone()
        return self._row_to_template(row) if row is not None else None

    def list_by_task(self, task_category: PromptTaskCategory | str) -> Sequence[PromptTemplate]:
        cat = (
            task_category
            if isinstance(task_category, PromptTaskCategory)
            else PromptTaskCategory(str(task_category))
        )
        rows = self._conn.execute(
            "SELECT * FROM prompt_templates WHERE task_type = ? ORDER BY version_seq ASC, prompt_id ASC",
            (cat.value,),
        ).fetchall()
        return tuple(self._row_to_template(r) for r in rows)


class SqliteVectorIndex(VectorIndexPort):
    # shortcut: vectorized NumPy cosine over float32 BLOBs; upgrade to sqlite-vec or FAISS above ~50k chunks/node.
    def __init__(self, conn: sqlite3.Connection, default_model_id: str = "bge-m3") -> None:
        self._conn = conn
        self._default_model_id = default_model_id

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def index_chunk(
        self,
        chunk: KnowledgeChunk,
        vector: Sequence[float],
        model_id: str | None = None,
    ) -> None:
        meta = chunk.inherited_metadata
        blob, l2_norm = pack_vector(vector)
        with _atomic_write(self._conn):
            self._conn.execute(
                """
                INSERT INTO chunk_vectors (
                    chunk_id, item_id, owner_node_id, confidentiality, domain,
                    model_id, embedding_dim, vector_blob, l2_norm
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    item_id=excluded.item_id,
                    owner_node_id=excluded.owner_node_id,
                    confidentiality=excluded.confidentiality,
                    domain=excluded.domain,
                    model_id=excluded.model_id,
                    embedding_dim=excluded.embedding_dim,
                    vector_blob=excluded.vector_blob,
                    l2_norm=excluded.l2_norm
                """,
                (
                    chunk.chunk_id,
                    chunk.source_item_id,
                    str(meta.node_id),
                    meta.confidentiality,
                    meta.domain,
                    model_id or self._default_model_id,
                    len(vector),
                    blob,
                    l2_norm,
                ),
            )
            self._conn.execute(
                "DELETE FROM knowledge_chunks_fts WHERE chunk_id = ?", (chunk.chunk_id,)
            )
            self._conn.execute(
                """
                INSERT INTO knowledge_chunks_fts (chunk_id, item_id, owner_node_id, normalized_text)
                VALUES (?, ?, ?, ?)
                """,
                (chunk.chunk_id, chunk.source_item_id, str(meta.node_id), chunk.normalized_text),
            )

    def remove_item_chunks(self, source_item_id: str) -> None:
        with _atomic_write(self._conn):
            self._conn.execute(
                "DELETE FROM chunk_vectors WHERE item_id = ?", (source_item_id,)
            )
            self._conn.execute(
                "DELETE FROM knowledge_chunks_fts WHERE item_id = ?", (source_item_id,)
            )

    def get_item_vectors(self, source_item_id: str) -> dict[str, tuple[float, ...]]:
        rows = self._conn.execute(
            """
            SELECT cv.chunk_id, cv.embedding_dim, cv.vector_blob
            FROM chunk_vectors cv
            JOIN knowledge_chunks kc ON kc.chunk_id = cv.chunk_id
            WHERE cv.item_id = ? AND kc.is_active = 1
            """,
            (source_item_id,),
        ).fetchall()
        return {
            r["chunk_id"]: unpack_vector(r["vector_blob"], int(r["embedding_dim"]))
            for r in rows
        }

    def _resolve_requesting_layer(self, requesting_node_id: NodeIdentifier) -> int | None:
        row = self._conn.execute(
            "SELECT layer_index FROM nodes WHERE node_id = ?",
            (str(requesting_node_id),),
        ).fetchone()
        return int(row["layer_index"]) if row is not None else None

    @staticmethod
    def _scope_allows_retrieval(
        row: sqlite3.Row,
        req_node_str: str,
        req_layer: int | None,
    ) -> bool:
        if row["owner_node_id"] != req_node_str and not bool(row["allow_upward_transfer"]):
            return False
        if req_layer is not None:
            allowed_layers = json.loads(row["allowed_layers_json"])
            if req_layer not in allowed_layers:
                return False
        return True

    def search(
        self,
        query: RetrievalQuery,
        query_vector: Sequence[float],
        allowed_node_ids: Sequence[NodeIdentifier] | None = None,
        model_id: str | None = None,
    ) -> Sequence[RetrievedChunk]:
        q_arr = np.asarray(query_vector, dtype=np.float32)
        if q_arr.ndim != 1 or q_arr.size == 0:
            raise DomainValidationError("Query vector must be a non-empty 1D sequence.")
        q_dim = int(q_arr.size)
        q_norm = float(np.linalg.norm(q_arr)) or 1.0

        req_node_str = str(query.requesting_node_id)
        allowed_strs = (
            [str(n) for n in allowed_node_ids]
            if allowed_node_ids is not None
            else [req_node_str]
        )
        if not allowed_strs:
            return ()

        eff_model_id = model_id or self._default_model_id
        req_layer = self._resolve_requesting_layer(query.requesting_node_id)
        allowed_confs = _allowed_confidentialities(query.max_confidentiality)
        node_ph = ",".join("?" for _ in allowed_strs)
        conf_ph = ",".join("?" for _ in allowed_confs)
        params: list[Any] = [eff_model_id, *allowed_strs, *allowed_confs]
        domain_clause = ""
        if query.domain_filter:
            domain_clause = " AND cv.domain = ?"
            params.append(query.domain_filter)

        rows = self._conn.execute(
            f"""
            SELECT
                kc.chunk_id, kc.source_item_id, kc.version_seq, kc.version_tag,
                kc.sequence_index, kc.text, kc.inherited_metadata_json,
                kc.source_reference_json, kc.context_boundary_start, kc.context_boundary_end,
                cv.owner_node_id, cv.embedding_dim, cv.vector_blob, cv.l2_norm,
                ki.allow_upward_transfer, ki.allowed_layers_json
            FROM chunk_vectors cv
            JOIN knowledge_chunks kc ON kc.chunk_id = cv.chunk_id
            JOIN knowledge_items ki ON ki.item_id = kc.source_item_id
            WHERE kc.is_active = 1
              AND cv.model_id = ?
              AND cv.owner_node_id IN ({node_ph})
              AND cv.confidentiality IN ({conf_ph})
              {domain_clause}
            """,
            params,
        ).fetchall()
        if not rows:
            return ()

        filtered_chunks: list[KnowledgeChunk] = []
        blobs: list[np.ndarray] = []
        norms: list[float] = []

        for r in rows:
            row_dim = int(r["embedding_dim"])
            if row_dim != q_dim:
                raise DomainValidationError(
                    f"Vector dimension mismatch: query has {q_dim}, indexed chunk has {row_dim}."
                )
            if not self._scope_allows_retrieval(r, req_node_str, req_layer):
                continue
            chunk = decode_chunk_row(r)
            if query.metadata_filters and not chunk.inherited_metadata.matches_filters(
                query.metadata_filters
            ):
                continue
            filtered_chunks.append(chunk)
            blobs.append(np.frombuffer(r["vector_blob"], dtype="<f4", count=q_dim))
            norms.append(float(r["l2_norm"]) or 1.0)

        if not filtered_chunks:
            return ()

        mat = np.vstack(blobs).astype(np.float32, copy=False)
        denom = np.asarray(norms, dtype=np.float32) * q_norm
        denom = np.where(denom == 0.0, 1.0, denom)
        sims = np.clip((mat @ q_arr) / denom, 0.0, 1.0)

        results: list[RetrievedChunk] = []
        for chunk, sim_val in zip(filtered_chunks, sims):
            sim = SimilarityScore(float(sim_val))
            if sim.meets_threshold(query.min_similarity):
                results.append(RetrievedChunk(chunk=chunk, similarity=sim))

        results.sort(key=lambda rc: rc.similarity.value, reverse=True)
        return tuple(results[: query.top_k])

    def lexical_search(
        self,
        query: RetrievalQuery,
        allowed_node_ids: Sequence[NodeIdentifier] | None = None,
    ) -> Sequence[RetrievedChunk]:
        fts_expr = _to_fts_query(query.normalized_text)
        if not fts_expr:
            return ()
        req_node_str = str(query.requesting_node_id)
        allowed_strs = (
            [str(n) for n in allowed_node_ids]
            if allowed_node_ids is not None
            else [req_node_str]
        )
        if not allowed_strs:
            return ()

        req_layer = self._resolve_requesting_layer(query.requesting_node_id)
        allowed_confs = _allowed_confidentialities(query.max_confidentiality)
        node_ph = ",".join("?" for _ in allowed_strs)
        conf_ph = ",".join("?" for _ in allowed_confs)
        params: list[Any] = [fts_expr, *allowed_strs, *allowed_confs]
        domain_clause = ""
        if query.domain_filter:
            domain_clause = " AND cv.domain = ?"
            params.append(query.domain_filter)
        sql_limit = max(query.top_k * 5, 25)
        params.append(sql_limit)

        rows = self._conn.execute(
            f"""
            SELECT
                kc.chunk_id, kc.source_item_id, kc.version_seq, kc.version_tag,
                kc.sequence_index, kc.text, kc.inherited_metadata_json,
                kc.source_reference_json, kc.context_boundary_start, kc.context_boundary_end,
                cv.owner_node_id, ki.allow_upward_transfer, ki.allowed_layers_json,
                bm25(knowledge_chunks_fts) AS rank_score
            FROM knowledge_chunks_fts f
            JOIN chunk_vectors cv ON cv.chunk_id = f.chunk_id
            JOIN knowledge_chunks kc ON kc.chunk_id = cv.chunk_id
            JOIN knowledge_items ki ON ki.item_id = kc.source_item_id
            WHERE knowledge_chunks_fts MATCH ?
              AND kc.is_active = 1
              AND cv.owner_node_id IN ({node_ph})
              AND cv.confidentiality IN ({conf_ph})
              {domain_clause}
            ORDER BY rank_score ASC
            LIMIT ?
            """,
            params,
        ).fetchall()

        q_tokens = set(_tokenize_persian_query(query.normalized_text))
        results: list[RetrievedChunk] = []
        for r in rows:
            if not self._scope_allows_retrieval(r, req_node_str, req_layer):
                continue
            chunk = decode_chunk_row(r)
            if query.metadata_filters and not chunk.inherited_metadata.matches_filters(
                query.metadata_filters
            ):
                continue
            raw_bm25 = abs(float(r["rank_score"]))
            bm25_norm = raw_bm25 / (1.0 + raw_bm25)
            c_tokens = set(_tokenize_persian_query(chunk.normalized_text))
            tok_cov = (
                len(q_tokens & c_tokens) / len(q_tokens)
                if q_tokens
                else 0.0
            )
            norm_score = round(min(1.0, max(bm25_norm, 0.7 * tok_cov + 0.3 * bm25_norm)), 6)
            sim = SimilarityScore(norm_score)
            if sim.meets_threshold(query.min_similarity):
                results.append(RetrievedChunk(chunk=chunk, similarity=sim))
        return tuple(results[: query.top_k])

    keyword_search = lexical_search


class SqliteUnitOfWork(UnitOfWork):
    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        try:
            apply_migrations(self._conn)
        except BaseException:
            self._conn.close()
            raise

        self._tx_depth = 0
        self._tx_settled: list[bool] = []
        self._table_schema_cache: dict[str, tuple[frozenset[str], tuple[str, ...]]] = {}

        self.layers = SqliteLayerRepository(self._conn)
        self.nodes = SqliteNodeRepository(self._conn)
        self.knowledge = SqliteKnowledgeRepository(self._conn)
        self.issues = SqliteIssueRepository(self._conn)
        self.executors = SqliteExecutorRepository(self._conn)
        self.ike = SqliteIKERepository(self._conn)
        self.transfers = SqliteTransferPackageRepository(self._conn)
        self.rfps = SqliteRFPRepository(self._conn)
        self.models = SqliteModelRegistryRepository(self._conn)
        self.prompts = SqlitePromptTemplateRepository(self._conn)
        self._vector_index = SqliteVectorIndex(self._conn)

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    @property
    def vector_index(self) -> SqliteVectorIndex:
        return self._vector_index

    @property
    def db_path(self) -> Path:
        return self._db_path

    def __enter__(self) -> SqliteUnitOfWork:
        if self._tx_depth == 0:
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE")
        else:
            self._conn.execute(f"SAVEPOINT uow_sp_{self._tx_depth}")
        self._tx_depth += 1
        self._tx_settled.append(False)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._tx_depth <= 0:
            if exc_type is not None and self._conn.in_transaction:
                self._conn.rollback()
            return
        settled = self._tx_settled.pop()
        level = self._tx_depth - 1
        self._tx_depth = level
        if exc_type is not None or not settled:
            if level == 0:
                if self._conn.in_transaction:
                    self._conn.rollback()
            else:
                self._conn.execute(f"ROLLBACK TO SAVEPOINT uow_sp_{level}")
                self._conn.execute(f"RELEASE SAVEPOINT uow_sp_{level}")

    def commit(self) -> None:
        if self._tx_depth <= 0:
            if self._conn.in_transaction:
                self._conn.commit()
            return
        if self._tx_settled[-1]:
            return
        level = self._tx_depth - 1
        if level == 0:
            if self._conn.in_transaction:
                self._conn.commit()
        else:
            self._conn.execute(f"RELEASE SAVEPOINT uow_sp_{level}")
        self._tx_settled[-1] = True

    def rollback(self) -> None:
        if self._tx_depth <= 0:
            if self._conn.in_transaction:
                self._conn.rollback()
            return
        if self._tx_settled[-1]:
            return
        level = self._tx_depth - 1
        if level == 0:
            if self._conn.in_transaction:
                self._conn.rollback()
        else:
            self._conn.execute(f"ROLLBACK TO SAVEPOINT uow_sp_{level}")
            self._conn.execute(f"RELEASE SAVEPOINT uow_sp_{level}")
        self._tx_settled[-1] = True

    def close(self) -> None:
        self._tx_depth = 0
        self._tx_settled.clear()
        if self._conn.in_transaction:
            self._conn.rollback()
        self._conn.close()

    def _get_operational_table_meta(
        self, table_name: str
    ) -> tuple[frozenset[str], tuple[str, ...]]:
        cached = self._table_schema_cache.get(table_name)
        if cached is not None:
            return cached
        info = self._conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        valid_cols = frozenset(str(r["name"]) for r in info)
        pk_cols = tuple(
            str(r["name"])
            for r in sorted((r for r in info if int(r["pk"]) > 0), key=lambda r: int(r["pk"]))
        )
        res = (valid_cols, pk_cols)
        self._table_schema_cache[table_name] = res
        return res

    def record_operational_row(self, table_name: str, values: Mapping[str, Any]) -> None:
        if table_name not in ALLOWED_OPERATIONAL_TABLES:
            raise DomainValidationError(f"Unsupported operational table: '{table_name}'.")
        if not values:
            raise DomainValidationError("Operational row values cannot be empty.")
        valid_cols, pk_cols = self._get_operational_table_meta(table_name)
        cols = list(values.keys())
        invalid = [c for c in cols if not isinstance(c, str) or c not in valid_cols]
        if invalid:
            raise DomainValidationError(
                f"Invalid column(s) {invalid} for operational table '{table_name}'."
            )
        col_sql = ", ".join(cols)
        placeholders = ", ".join("?" for _ in cols)
        non_pk = [c for c in cols if c not in pk_cols]
        if pk_cols and non_pk:
            pk_sql = ", ".join(pk_cols)
            update_sql = ", ".join(f"{c}=excluded.{c}" for c in non_pk)
            conflict_sql = f" ON CONFLICT({pk_sql}) DO UPDATE SET {update_sql}"
        elif pk_cols:
            pk_sql = ", ".join(pk_cols)
            conflict_sql = f" ON CONFLICT({pk_sql}) DO NOTHING"
        else:
            conflict_sql = ""

        with _atomic_write(self._conn):
            self._conn.execute(
                f"INSERT INTO {table_name} ({col_sql}) VALUES ({placeholders}){conflict_sql}",
                [values[c] for c in cols],
            )

    def verify_integrity(self) -> bool:
        integrity_rows = self._conn.execute("PRAGMA integrity_check").fetchall()
        status = str(integrity_rows[0][0]).lower() if integrity_rows else ""
        if status != "ok":
            raise DomainValidationError(f"SQLite integrity_check failed: {status}")
        fk_violations = self._conn.execute("PRAGMA foreign_key_check").fetchall()
        if fk_violations:
            raise DomainValidationError(
                f"SQLite foreign_key_check found {len(fk_violations)} violation(s)."
            )
        return True

    def hot_backup(self, destination_path: Path | str) -> Path:
        dest = Path(destination_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest_conn = sqlite3.connect(str(dest))
        try:
            self._conn.backup(dest_conn)
        finally:
            dest_conn.close()
        return dest


__all__ = [
    "SqliteExecutorRepository",
    "SqliteIKERepository",
    "SqliteIssueRepository",
    "SqliteKnowledgeRepository",
    "SqliteLayerRepository",
    "SqliteModelRegistryRepository",
    "SqliteNodeRepository",
    "SqlitePromptTemplateRepository",
    "SqliteRFPRepository",
    "SqliteTransferPackageRepository",
    "SqliteUnitOfWork",
    "SqliteVectorIndex",
]
