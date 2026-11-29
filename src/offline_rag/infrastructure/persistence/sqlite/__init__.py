from __future__ import annotations

import dataclasses
import json
import sqlite3
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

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
from offline_rag.domain.shared.base import AggregateRoot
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
    decode_chunk,
    decode_chunk_row,
    decode_hardware,
    decode_judge_score,
    decode_metadata,
    decode_node_transfer,
    decode_prompt_history,
    decode_version_row,
    encode_chunk,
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


def _to_fts_query(text: str) -> str:
    cleaned = normalize_persian_text(text)
    if not cleaned:
        return ""
    terms: list[str] = []
    for raw_tok in cleaned.split():
        stripped = raw_tok.strip(".,،؛:؟?!()[]{}<>'\"*+^~\\/")
        if not stripped:
            continue
        escaped = stripped.replace('"', '""')
        terms.append(f'"{escaped}"')
    return " OR ".join(terms)


class SqliteLayerRepository(LayerRepository):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save_layer(self, layer: Layer) -> None:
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

    def _row_to_rule(self, row: sqlite3.Row) -> LayerTransferRule:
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
        return tuple(
            Layer(
                layer_index=LayerIndex(int(r["layer_index"])),
                name=r["name"],
                description=r["description"],
                required=bool(r["required"]),
                transfer_rule=self.get_transfer_rule(LayerIndex(int(r["layer_index"]))),
            )
            for r in rows
        )

    def save_transfer_rule(self, rule: LayerTransferRule) -> None:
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

        self._conn.execute("DELETE FROM knowledge_versions WHERE item_id = ?", (item.item_id,))
        self._conn.execute(
            "DELETE FROM knowledge_chunks WHERE source_item_id = ?", (item.item_id,)
        )
        for ver in item.versions:
            self._conn.execute(
                """
                INSERT INTO knowledge_versions (
                    version_id, item_id, sequence_number, version_tag,
                    content_hash, change_reason, metadata_json, previous_version_tag,
                    is_active, diff_summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"{item.item_id}:{ver.version_tag.tag}",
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
            for chk in ver.chunks:
                self._conn.execute(
                    """
                    INSERT INTO knowledge_chunks (
                        chunk_id, source_item_id, version_id, version_seq, version_tag,
                        sequence_index, node_id, confidentiality, domain, text,
                        normalized_text, inherited_metadata_json, source_reference_json,
                        context_boundary_start, context_boundary_end, is_active
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chk.chunk_id,
                        chk.source_item_id,
                        f"{item.item_id}:{ver.version_tag.tag}",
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

    def _row_to_item(self, row: sqlite3.Row) -> KnowledgeItem:
        item_id = row["item_id"]
        ver_rows = self._conn.execute(
            "SELECT * FROM knowledge_versions WHERE item_id = ? ORDER BY sequence_number ASC",
            (item_id,),
        ).fetchall()
        chk_rows = self._conn.execute(
            "SELECT * FROM knowledge_chunks WHERE source_item_id = ? ORDER BY version_seq ASC, sequence_index ASC",
            (item_id,),
        ).fetchall()
        chunks_by_ver: dict[str, list[KnowledgeChunk]] = {}
        for cr in chk_rows:
            chunks_by_ver.setdefault(cr["version_id"], []).append(decode_chunk_row(cr))

        versions = [
            decode_version_row(vr, chunks_by_ver.get(vr["version_id"], ()))
            for vr in ver_rows
        ]
        first_ver = versions[0]
        scope = KnowledgeScope(
            owner_node_id=NodeIdentifier(row["owner_node_id"]),
            confidentiality=row["confidentiality"],
            usage_domain=row["usage_domain"],
            allow_upward_transfer=bool(row["allow_upward_transfer"]),
            allowed_layer_indices=tuple(
                LayerIndex(int(x)) for x in json.loads(row["allowed_layers_json"])
            ),
        )
        item = KnowledgeItem(
            item_id=item_id,
            title=row["title"],
            scope=scope,
            metadata=first_ver.metadata_snapshot,
            initial_content_hash=first_ver.content_hash,
            document_format=DocumentFormat(row["document_format"]),
            initial_chunks=first_ver.chunks,
            initial_change_reason=first_ver.change_reason,
            source_path=row["source_path"],
            requires_lvm_interpretation=bool(row["requires_lvm"]),
        )
        if row["lvm_notes"]:
            item._lvm_extracted_notes = row["lvm_notes"]
        item._versions = list(versions)
        item._metadata = decode_metadata(row["metadata_json"])
        item.pull_domain_events()
        return item

    def get_by_id(self, item_id: str) -> KnowledgeItem | None:
        row = self._conn.execute(
            "SELECT * FROM knowledge_items WHERE item_id = ?", (item_id,)
        ).fetchone()
        return self._row_to_item(row) if row is not None else None

    def list_by_node(self, node_id: NodeIdentifier) -> Sequence[KnowledgeItem]:
        rows = self._conn.execute(
            "SELECT * FROM knowledge_items WHERE owner_node_id = ? ORDER BY item_id ASC",
            (str(node_id),),
        ).fetchall()
        return tuple(self._row_to_item(r) for r in rows)

    def find_by_active_content_hash(self, content_hash: str) -> Sequence[KnowledgeItem]:
        rows = self._conn.execute(
            "SELECT * FROM knowledge_items WHERE active_content_hash = ?",
            (content_hash,),
        ).fetchall()
        return tuple(self._row_to_item(r) for r in rows)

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
        self._conn.execute(
            """
            INSERT INTO issues (
                issue_id, node_id, title, description, metadata_json,
                status, priority, progress, proposed_solution
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(issue_id) DO UPDATE SET
                node_id=excluded.node_id,
                title=excluded.title,
                description=excluded.description,
                metadata_json=excluded.metadata_json,
                status=excluded.status,
                priority=excluded.priority,
                progress=excluded.progress,
                proposed_solution=excluded.proposed_solution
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
            ),
        )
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
                    json.dumps(list(getattr(sub, "linked_knowledge_ids", ())), ensure_ascii=False),
                    json.dumps(list(getattr(sub, "candidate_executor_ids", ())), ensure_ascii=False),
                    getattr(sub, "proposed_solution", None),
                ),
            )
        _flush_outbox_events(self._conn, issue)

    def _row_to_issue(self, row: sqlite3.Row) -> Issue:
        sub_rows = self._conn.execute(
            "SELECT * FROM sub_issues WHERE parent_issue_id = ? ORDER BY relative_order ASC",
            (row["issue_id"],),
        ).fetchall()
        subs: list[SubIssue] = []
        for sr in sub_rows:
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
            subs.append(SubIssue(**kwargs))

        iss = Issue(
            issue_id=row["issue_id"],
            node_id=NodeIdentifier(row["node_id"]),
            title=row["title"],
            description=row["description"],
            metadata=decode_metadata(row["metadata_json"]),
            status=IssueStatus(row["status"]),
            priority=row["priority"],
            progress=ProgressPercentage(float(row["progress"])),
            sub_issues=subs,
        )
        if row["proposed_solution"]:
            iss._proposed_solution = row["proposed_solution"]
        iss.pull_domain_events()
        return iss

    def get_by_id(self, issue_id: str) -> Issue | None:
        row = self._conn.execute(
            "SELECT * FROM issues WHERE issue_id = ?", (issue_id,)
        ).fetchone()
        return self._row_to_issue(row) if row is not None else None

    def list_by_node(self, node_id: NodeIdentifier) -> Sequence[Issue]:
        rows = self._conn.execute(
            "SELECT * FROM issues WHERE node_id = ? ORDER BY issue_id ASC",
            (str(node_id),),
        ).fetchall()
        return tuple(self._row_to_issue(r) for r in rows)


class SqliteExecutorRepository(ExecutorRepository):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save(self, executor: Executor) -> None:
        self._conn.execute(
            """
            INSERT INTO executors (
                executor_id, name, node_id, organizational_role,
                expertise_domains_json, past_project_ids_json,
                authored_knowledge_ids_json, availability_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(executor_id) DO UPDATE SET
                name=excluded.name,
                node_id=excluded.node_id,
                organizational_role=excluded.organizational_role,
                expertise_domains_json=excluded.expertise_domains_json,
                past_project_ids_json=excluded.past_project_ids_json,
                authored_knowledge_ids_json=excluded.authored_knowledge_ids_json,
                availability_status=excluded.availability_status
            """,
            (
                executor.executor_id,
                executor.name,
                str(executor.node_id),
                executor.organizational_role,
                json.dumps(list(executor.expertise_domains), ensure_ascii=False),
                json.dumps(list(executor.past_project_ids), ensure_ascii=False),
                json.dumps(list(executor.authored_knowledge_ids), ensure_ascii=False),
                executor.availability_status,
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
            expertise_domains=json.loads(row["expertise_domains_json"]),
            past_project_ids=json.loads(row["past_project_ids_json"]),
            authored_knowledge_ids=json.loads(row["authored_knowledge_ids_json"]),
            availability_status=row["availability_status"],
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
        self._conn.execute(
            """
            INSERT INTO ike_relationships (
                relationship_id, node_id, relationship_type, source_entity_id,
                target_entity_id, confidence, created_in_version_tag, evidence_reference
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(relationship_id) DO UPDATE SET
                node_id=excluded.node_id,
                relationship_type=excluded.relationship_type,
                source_entity_id=excluded.source_entity_id,
                target_entity_id=excluded.target_entity_id,
                confidence=excluded.confidence,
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
            created_in_version=VersionTag.from_version_id(row["created_in_version_tag"]),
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
        self._conn.execute(
            """
            INSERT INTO transfer_packages (
                package_id, source_node_id, target_parent_node_id, target_layer_index,
                detail_level, version_seq, version_tag, reporting_phase,
                payload_sections_json, source_references_json, status,
                judge_score_json, previous_accepted_package_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(package_id) DO UPDATE SET
                payload_sections_json=excluded.payload_sections_json,
                source_references_json=excluded.source_references_json,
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
                    score_id, target_artifact_id, total_score, passed, explanation, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(score_id) DO UPDATE SET
                    total_score=excluded.total_score,
                    passed=excluded.passed,
                    explanation=excluded.explanation,
                    payload_json=excluded.payload_json
                """,
                (
                    js.score_id,
                    js.target_artifact_id,
                    js.total_score,
                    int(js.passed),
                    js.explanation,
                    score_json,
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
        )
        pkg._status = TransferPackageStatus(row["status"])
        pkg._judge_score = decode_judge_score(row["judge_score_json"])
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
        self._conn.execute(
            """
            INSERT INTO rfps (
                rfp_id, node_id, origin_issue_id, title, problem_statement, scope,
                technical_requirements_json, expected_deliverables_json,
                evaluation_criteria_json, constraints_json, required_expertise_json,
                research_gaps_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(rfp_id) DO UPDATE SET
                title=excluded.title,
                problem_statement=excluded.problem_statement,
                scope=excluded.scope,
                technical_requirements_json=excluded.technical_requirements_json,
                expected_deliverables_json=excluded.expected_deliverables_json,
                evaluation_criteria_json=excluded.evaluation_criteria_json,
                constraints_json=excluded.constraints_json,
                required_expertise_json=excluded.required_expertise_json,
                research_gaps_json=excluded.research_gaps_json
            """,
            (
                rfp.rfp_id,
                str(rfp.node_id),
                rfp.origin_issue_id,
                rfp.title,
                rfp.problem_statement,
                rfp.scope,
                json.dumps(list(rfp.technical_requirements), ensure_ascii=False),
                json.dumps(list(rfp.expected_deliverables), ensure_ascii=False),
                json.dumps(list(rfp.evaluation_criteria), ensure_ascii=False),
                json.dumps(list(rfp.constraints), ensure_ascii=False),
                json.dumps(list(rfp.required_expertise), ensure_ascii=False),
                json.dumps(list(rfp.research_gaps), ensure_ascii=False),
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
        self._conn.execute(
            """
            INSERT INTO proposals (
                proposal_id, rfp_id, proposer_name, proposed_methodology,
                technical_summary, meets_mandatory_requirements, evaluation_score, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(proposal_id) DO UPDATE SET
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
        self._conn.execute(
            """
            INSERT INTO feedback_reports (
                feedback_id, proposal_id, rfp_id, strengths_json, weaknesses_json,
                missing_requirements_json, technical_risks_json, suggested_score,
                recommendation, criterion_references_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(proposal_id) DO UPDATE SET
                strengths_json=excluded.strengths_json,
                weaknesses_json=excluded.weaknesses_json,
                missing_requirements_json=excluded.missing_requirements_json,
                technical_risks_json=excluded.technical_risks_json,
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
        )
        fb.pull_domain_events()
        return fb


class SqliteModelRegistryRepository(ModelRegistryRepository):
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save(self, model_spec: OfflineModelSpec) -> None:
        self._conn.execute(
            """
            INSERT INTO offline_models (
                model_id, role, provider_endpoint, context_window, max_output_tokens,
                temperature_default, supported_tasks_json, hardware_constraints_json,
                source_name, weights_format, local_weights_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                local_weights_path=excluded.local_weights_path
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
            "SELECT * FROM prompt_templates WHERE task_type = ? ORDER BY version_seq ASC",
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
        self._conn.execute(
            """
            INSERT INTO chunk_vectors (
                chunk_id, item_id, owner_node_id, confidentiality, domain,
                chunk_json, model_id, embedding_dim, vector_blob, l2_norm
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(chunk_id) DO UPDATE SET
                item_id=excluded.item_id,
                owner_node_id=excluded.owner_node_id,
                confidentiality=excluded.confidentiality,
                domain=excluded.domain,
                chunk_json=excluded.chunk_json,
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
                encode_chunk(chunk),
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
        self._conn.execute(
            "DELETE FROM chunk_vectors WHERE item_id = ?", (source_item_id,)
        )
        self._conn.execute(
            "DELETE FROM knowledge_chunks_fts WHERE item_id = ?", (source_item_id,)
        )

    def get_item_vectors(self, source_item_id: str) -> dict[str, tuple[float, ...]]:
        rows = self._conn.execute(
            "SELECT chunk_id, embedding_dim, vector_blob FROM chunk_vectors WHERE item_id = ?",
            (source_item_id,),
        ).fetchall()
        return {
            r["chunk_id"]: unpack_vector(r["vector_blob"], int(r["embedding_dim"]))
            for r in rows
        }

    def search(
        self,
        query: RetrievalQuery,
        query_vector: Sequence[float],
        allowed_node_ids: Sequence[NodeIdentifier] | None = None,
    ) -> Sequence[RetrievedChunk]:
        q_arr = np.asarray(query_vector, dtype=np.float32)
        if q_arr.ndim != 1 or q_arr.size == 0:
            raise DomainValidationError("Query vector must be a non-empty 1D sequence.")
        q_dim = int(q_arr.size)
        q_norm = float(np.linalg.norm(q_arr)) or 1.0

        allowed_strs = (
            [str(n) for n in allowed_node_ids]
            if allowed_node_ids is not None
            else [str(query.requesting_node_id)]
        )
        if not allowed_strs:
            return ()
        placeholders = ",".join("?" for _ in allowed_strs)
        rows = self._conn.execute(
            f"""
            SELECT chunk_json, embedding_dim, vector_blob, l2_norm
            FROM chunk_vectors
            WHERE owner_node_id IN ({placeholders})
            """,
            allowed_strs,
        ).fetchall()
        if not rows:
            return ()

        max_conf_rank = CONFIDENTIALITY_RANK[query.max_confidentiality]
        filtered_chunks: list[KnowledgeChunk] = []
        blobs: list[np.ndarray] = []
        norms: list[float] = []

        for r in rows:
            row_dim = int(r["embedding_dim"])
            if row_dim != q_dim:
                raise DomainValidationError(
                    f"Vector dimension mismatch: query has {q_dim}, indexed chunk has {row_dim}."
                )
            chunk = decode_chunk(r["chunk_json"])
            meta = chunk.inherited_metadata
            if CONFIDENTIALITY_RANK[meta.confidentiality] > max_conf_rank:
                continue
            if query.domain_filter and meta.domain != query.domain_filter:
                continue
            if query.metadata_filters and not meta.matches_filters(query.metadata_filters):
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
        allowed_strs = (
            [str(n) for n in allowed_node_ids]
            if allowed_node_ids is not None
            else [str(query.requesting_node_id)]
        )
        if not allowed_strs:
            return ()
        placeholders = ",".join("?" for _ in allowed_strs)
        rows = self._conn.execute(
            f"""
            SELECT cv.chunk_json, bm25(knowledge_chunks_fts) AS rank_score
            FROM knowledge_chunks_fts f
            JOIN chunk_vectors cv ON cv.chunk_id = f.chunk_id
            WHERE knowledge_chunks_fts MATCH ? AND cv.owner_node_id IN ({placeholders})
            ORDER BY rank_score ASC
            LIMIT ?
            """,
            [fts_expr, *allowed_strs, query.top_k * 3],
        ).fetchall()

        max_conf_rank = CONFIDENTIALITY_RANK[query.max_confidentiality]
        results: list[RetrievedChunk] = []
        for r in rows:
            chunk = decode_chunk(r["chunk_json"])
            meta = chunk.inherited_metadata
            if CONFIDENTIALITY_RANK[meta.confidentiality] > max_conf_rank:
                continue
            if query.domain_filter and meta.domain != query.domain_filter:
                continue
            if query.metadata_filters and not meta.matches_filters(query.metadata_filters):
                continue
            raw_bm25 = abs(float(r["rank_score"]))
            norm_score = round(raw_bm25 / (1.0 + raw_bm25), 6) if raw_bm25 > 0 else 0.5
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
        apply_migrations(self._conn)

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
        if not self._conn.in_transaction:
            self._conn.execute("BEGIN IMMEDIATE")
        return self

    def commit(self) -> None:
        if self._conn.in_transaction:
            self._conn.commit()

    def rollback(self) -> None:
        if self._conn.in_transaction:
            self._conn.rollback()

    def close(self) -> None:
        if self._conn.in_transaction:
            self._conn.rollback()
        self._conn.close()

    def record_operational_row(self, table_name: str, values: Mapping[str, Any]) -> None:
        if table_name not in ALLOWED_OPERATIONAL_TABLES:
            raise DomainValidationError(f"Unsupported operational table: '{table_name}'.")
        if not values:
            raise DomainValidationError("Operational row values cannot be empty.")
        cols = list(values.keys())
        col_sql = ", ".join(cols)
        placeholders = ", ".join("?" for _ in cols)
        self._conn.execute(
            f"INSERT OR REPLACE INTO {table_name} ({col_sql}) VALUES ({placeholders})",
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
