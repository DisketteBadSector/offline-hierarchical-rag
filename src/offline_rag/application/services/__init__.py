"""Application Services coordinating domain use cases across Bounded Contexts."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence
from uuid import uuid4

from offline_rag.application.ports import (
    CSVTransferExporterPort,
    EmbeddingModelPort,
    UnitOfWork,
    VectorIndexPort,
)
from offline_rag.application.services.document_ingestion_service import (
    DocumentIngestionResult,
    DocumentIngestionService,
)
from offline_rag.application.services.issue_application_service import (
    IssueApplicationService,
    IssueCreationResult,
    parse_llm_json_object,
)
from offline_rag.application.services.knowledge_deduplication_service import (
    DeduplicationPolicy,
    KnowledgeDeduplicationService,
)
from offline_rag.domain.evaluation import JudgeRubric, JudgeScore, JudgeThreshold
from offline_rag.domain.knowledge import (
    DuplicateDetectionResult,
    KnowledgeChunk,
    KnowledgeItem,
    MetadataRecord,
)
from offline_rag.domain.organization import (
    BoundaryType,
    Layer,
    LayerTransferRule,
    Node,
    NodePath,
    NodeTransferConfig,
    OrganizationHierarchyValidator,
)
from offline_rag.domain.shared.base import utc_now
from offline_rag.domain.shared.errors import EntityNotFoundError, HierarchyRuleViolationError
from offline_rag.domain.shared.value_objects import (
    CONFIDENTIALITY_RANK,
    LayerIndex,
    NodeIdentifier,
    VersionTag,
)
from offline_rag.domain.transfer import TransferDeliveryResolution, TransferPackage

_UNSET = object()


class HierarchyApplicationService:
    """Application service for organizational Layer registry, Node definitions, boundaries, and transfer rules (Phase 6)."""

    def __init__(self, uow: UnitOfWork) -> None:
        self._uow = uow

    def register_hierarchy(
        self,
        layers: Sequence[Layer],
        nodes: Sequence[Node],
        transfer_rules: Sequence[LayerTransferRule] = (),
    ) -> None:
        """Validate R-01..R-08 and persist all layers, transfer rules, and nodes."""
        OrganizationHierarchyValidator.validate_hierarchy(
            layers=layers, nodes=nodes, transfer_rules=transfer_rules
        )
        with self._uow:
            for rule in transfer_rules:
                self._uow.layers.save_transfer_rule(rule)
            for layer in layers:
                self._uow.layers.save_layer(layer)
            for node in sorted(nodes, key=lambda n: n.layer_index.value):
                self._uow.nodes.save(node)
            self._uow.commit()

    def register_node(self, node: Node) -> Node:
        """Register a new Node into an existing hierarchy after validating R-01..R-08."""
        layers = self._uow.layers.list_layers()
        rules = self._uow.layers.list_transfer_rules()
        existing_nodes = [n for n in self._uow.nodes.list_all() if n.node_id != node.node_id]
        OrganizationHierarchyValidator.validate_hierarchy(
            layers=layers,
            nodes=[*existing_nodes, node],
            transfer_rules=rules,
        )
        with self._uow:
            self._uow.nodes.save(node)
            self._uow.commit()
        return node

    def update_node(
        self,
        node_id: NodeIdentifier,
        *,
        name: str | None = None,
        activity_domain: str | None = None,
        confidentiality: str | None = None,
        boundary_type: BoundaryType | str | None = None,
        transfer: NodeTransferConfig | None | object = _UNSET,
        attributes: Mapping[str, str] | None = None,
    ) -> Node:
        """Update an existing Node's definition, enforcing R-04 if children already exist."""
        node = self._uow.nodes.get_by_id(node_id)
        if node is None:
            raise EntityNotFoundError(f"Node '{node_id}' not found.")

        children = self._uow.nodes.list_children(node_id)
        if boundary_type is not None:
            parsed_btype = (
                boundary_type
                if isinstance(boundary_type, BoundaryType)
                else BoundaryType(str(boundary_type))
            )
            if children and parsed_btype in (BoundaryType.LEAF, BoundaryType.KNOWLEDGE_SOURCE):
                raise HierarchyRuleViolationError(
                    "R-04",
                    f"Node '{node_id}' has {len(children)} child node(s) and cannot become {parsed_btype.value}.",
                )

        node.update_definition(
            name=name,
            activity_domain=activity_domain,
            confidentiality=confidentiality,
            boundary_type=boundary_type,
            transfer=transfer,
            attributes=attributes,
        )
        OrganizationHierarchyValidator.validate_hierarchy(
            layers=self._uow.layers.list_layers(),
            nodes=self._uow.nodes.list_all(),
            transfer_rules=self._uow.layers.list_transfer_rules(),
        )
        with self._uow:
            self._uow.nodes.save(node)
            self._uow.commit()
        return node

    def mark_node_as_leaf(self, node_id: NodeIdentifier) -> Node:
        """Mark an existing child-free node as a terminal LEAF boundary (Section 6.2 & 19.1)."""
        return self.update_node(node_id, boundary_type=BoundaryType.LEAF)

    def get_node_ancestry_path(self, node_id: NodeIdentifier) -> NodePath:
        """Return the root-to-node ancestry path (NodePath) for ``node_id``."""
        return OrganizationHierarchyValidator.resolve_node_path(
            node_id=node_id,
            nodes=self._uow.nodes.list_all(),
        )

    def list_subtree_nodes(self, root_node_id: NodeIdentifier) -> tuple[Node, ...]:
        """Return all descendant nodes beneath ``root_node_id`` ordered by LayerIndex."""
        if self._uow.nodes.get_by_id(root_node_id) is None:
            raise EntityNotFoundError(f"Node '{root_node_id}' not found.")
        descendants: list[Node] = []
        queue: list[NodeIdentifier] = [root_node_id]
        while queue:
            current_id = queue.pop(0)
            for child in self._uow.nodes.list_children(current_id):
                descendants.append(child)
                queue.append(child.node_id)
        descendants.sort(key=lambda n: (n.layer_index.value, str(n.node_id)))
        return tuple(descendants)

    def resolve_readable_knowledge_node_ids(
        self, node_id: NodeIdentifier
    ) -> tuple[NodeIdentifier, ...]:
        node = self._uow.nodes.get_by_id(node_id)
        if node is None:
            raise EntityNotFoundError(f"Node '{node_id}' not found.")
        ceiling = CONFIDENTIALITY_RANK[node.confidentiality]
        readable = [node_id]
        for child in self._uow.nodes.list_children(node_id):
            if (
                child.boundary_type == BoundaryType.KNOWLEDGE_SOURCE
                and CONFIDENTIALITY_RANK[child.confidentiality] <= ceiling
            ):
                readable.append(child.node_id)
        return tuple(readable)

    def get_layer_membership(self, layer_index: LayerIndex) -> tuple[Layer, tuple[Node, ...]]:
        """Return the Layer entity and all member Nodes belonging to ``layer_index``."""
        layer = self._uow.layers.get_by_index(layer_index)
        if layer is None:
            raise EntityNotFoundError(f"Layer {layer_index.value} not found.")
        members = tuple(self._uow.nodes.list_by_layer(layer_index))
        return layer, members

    def get_effective_transfer_rule(self, node_id: NodeIdentifier) -> LayerTransferRule:
        """Resolve the merged LayerTransferRule applicable to ``node_id``'s upward transfer."""
        node = self._uow.nodes.get_by_id(node_id)
        if node is None:
            raise EntityNotFoundError(f"Node '{node_id}' not found.")
        if node.transfer is None:
            raise HierarchyRuleViolationError(
                "R-08",
                f"Node '{node_id}' ({node.boundary_type.value}) does not transfer packages upward.",
            )
        base_rule = self._uow.layers.get_transfer_rule(node.transfer.rule_layer_index)
        if base_rule is None:
            raise HierarchyRuleViolationError(
                "R-07",
                f"Missing transfer rule for target layer {node.transfer.rule_layer_index.value}.",
            )
        return node.resolve_effective_transfer_rule(base_rule)


class KnowledgeApplicationService:
    """Application service managing KnowledgeItem registration, versioning, and vector indexing."""

    def __init__(
        self,
        uow: UnitOfWork,
        vector_index: VectorIndexPort | None = None,
        embedding_port: EmbeddingModelPort | None = None,
        deduplication_service: KnowledgeDeduplicationService | None = None,
    ) -> None:
        self._uow = uow
        self._vector_index = vector_index
        self._embedding_port = embedding_port
        self._deduplication_service = deduplication_service

    def register_knowledge_item(self, item: KnowledgeItem) -> KnowledgeItem:
        """Save a new KnowledgeItem and optionally index its active chunks."""
        with self._uow:
            self._uow.knowledge.save(item)
            self._index_active_chunks(item)
            self._uow.commit()
        return item

    def update_knowledge_item(
        self,
        item_id: str,
        content_hash: str,
        change_reason: str,
        chunks: Iterable[KnowledgeChunk] = (),
        diff_summary: str | None = None,
        updated_metadata: MetadataRecord | None = None,
    ) -> KnowledgeItem:
        """Create a new active version on an existing KnowledgeItem and re-index active chunks."""
        with self._uow:
            item = self._uow.knowledge.get_by_id(item_id)
            if item is None:
                raise EntityNotFoundError(f"KnowledgeItem '{item_id}' not found.")
            item.add_version(
                content_hash=content_hash,
                change_reason=change_reason,
                chunks=chunks,
                diff_summary=diff_summary,
                updated_metadata=updated_metadata,
            )
            self._uow.knowledge.save(item)
            self._index_active_chunks(item)
            self._uow.commit()
        return item

    def check_duplicate_before_update(
        self,
        item_id: str,
        content_hash: str,
        candidate_chunks: Sequence[KnowledgeChunk],
        deduplication_service: KnowledgeDeduplicationService | None = None,
        candidate_metadata: MetadataRecord | None = None,
    ) -> DuplicateDetectionResult:
        """Phase 5: run duplicate/overlap detection excluding the item being updated."""
        item = self._uow.knowledge.get_by_id(item_id)
        if item is None:
            raise EntityNotFoundError(f"KnowledgeItem '{item_id}' not found.")
        service = deduplication_service or self._deduplication_service
        if service is None:
            raise RuntimeError(
                "KnowledgeDeduplicationService is not configured for "
                "KnowledgeApplicationService.check_duplicate_before_update."
            )
        return service.detect_for_chunks(
            node_id=item.scope.owner_node_id,
            candidate_chunks=candidate_chunks,
            content_hash=content_hash,
            exclude_item_id=item_id,
            candidate_metadata=candidate_metadata,
        )

    def _index_active_chunks(self, item: KnowledgeItem) -> None:
        if self._vector_index is None or self._embedding_port is None:
            return
        active = item.active_chunks
        vecs = self._embedding_port.embed_batch([c.text for c in active]) if active else ()
        self._vector_index.remove_item_chunks(item.item_id)
        for chunk, vec in zip(active, vecs):
            self._vector_index.index_chunk(chunk, vec)


class TransferApplicationService:
    """Application service coordinating cyclic TransferPackage creation, Judge scoring, and upward delivery."""

    def __init__(
        self,
        uow: UnitOfWork,
        csv_exporter: CSVTransferExporterPort | None = None,
        vector_index: VectorIndexPort | None = None,
        embedding_port: EmbeddingModelPort | None = None,
    ) -> None:
        self._uow = uow
        self._csv_exporter = csv_exporter
        self._vector_index = vector_index
        self._embedding_port = embedding_port

    def prepare_and_judge_package(
        self,
        package_id: str,
        source_node_id: NodeIdentifier,
        reporting_phase: str,
        payload_sections: Mapping[str, Any],
        source_references: Iterable[str],
        criterion_scores: Mapping[str, float],
        judge_explanation: str,
        rubric: JudgeRubric | None = None,
        threshold: JudgeThreshold | None = None,
    ) -> TransferPackage:
        """Assemble a TransferPackage according to Node/Layer rules, score it with Judge, and save."""
        with self._uow:
            node = self._uow.nodes.get_by_id(source_node_id)
            if node is None:
                raise EntityNotFoundError(f"Node '{source_node_id}' not found.")
            if node.transfer is None or node.parent_node_id is None:
                raise HierarchyRuleViolationError(
                    "R-08",
                    f"Node '{source_node_id}' ({node.boundary_type.value}) does not transfer packages upward.",
                )
            rule = self._uow.layers.get_transfer_rule(node.transfer.rule_layer_index)
            if rule is None:
                raise HierarchyRuleViolationError(
                    "R-07",
                    f"Missing transfer rule for target layer {node.transfer.rule_layer_index.value}.",
                )

            prev_accepted = self._uow.transfers.get_latest_accepted_by_node(source_node_id)
            existing = self._uow.transfers.list_by_node(source_node_id)
            next_seq = max((p.version_tag.sequence_number for p in existing), default=0) + 1
            version_tag = VersionTag(sequence_number=next_seq)

            effective_required = node.effective_required_fields(rule)
            pkg = TransferPackage(
                package_id=package_id,
                source_node_id=source_node_id,
                target_parent_node_id=node.parent_node_id,
                target_layer_index=rule.target_layer_index,
                detail_level=rule.detail_level,
                version_tag=version_tag,
                reporting_phase=reporting_phase,
                payload_sections=payload_sections,
                source_references=source_references,
                required_fields=effective_required,
                max_length=rule.max_length,
                previous_accepted_package_id=(
                    prev_accepted.package_id if prev_accepted is not None else None
                ),
            )

            judge_score = JudgeScore(
                score_id=f"JUDGE-{package_id}",
                target_artifact_id=package_id,
                criterion_scores=criterion_scores,
                explanation=judge_explanation,
                rubric=rubric or JudgeRubric(),
                threshold=threshold or rule.min_judge_score,
            )
            pkg.apply_judge_score(judge_score)
            self._uow.transfers.save(pkg)

            if pkg.is_accepted:
                parent_node = self._uow.nodes.get_by_id(node.parent_node_id)
                parent_conf = parent_node.confidentiality if parent_node else "internal"
                parent_domain = (
                    parent_node.activity_domain if parent_node else node.activity_domain
                )
                summary_lines = [
                    f"گزارش انتقال تاییدشده از گره {source_node_id} در فاز {reporting_phase}:"
                ]
                for sec_key, sec_val in pkg.payload_sections.items():
                    summary_lines.append(f"- {sec_key}: {sec_val}")
                derived_item = KnowledgeItem.from_generated_answer(
                    item_id=f"TRK-{pkg.package_id}",
                    title=f"بسته انتقال {pkg.package_id} ({source_node_id} -> {node.parent_node_id})",
                    answer_text="\n".join(summary_lines),
                    owner_node_id=node.parent_node_id,
                    domain=parent_domain,
                    source_citations=pkg.source_references,
                    confidentiality=parent_conf,
                    author_or_owner=str(source_node_id),
                    document_type="transfer_package_summary",
                    tags=("derived", "transfer-summary", reporting_phase),
                )
                self._uow.knowledge.save(derived_item)
                if self._vector_index is not None and self._embedding_port is not None:
                    active_chunks = derived_item.active_chunks
                    vecs = (
                        self._embedding_port.embed_batch([c.text for c in active_chunks])
                        if active_chunks
                        else ()
                    )
                    self._vector_index.remove_item_chunks(derived_item.item_id)
                    for chk, vec in zip(active_chunks, vecs):
                        self._vector_index.index_chunk(chk, vec)

            self._uow.commit()
            return pkg

    def request_latest_deliverable_package(
        self, child_node_id: NodeIdentifier
    ) -> TransferDeliveryResolution:
        """Deliver latest accepted package, or fallback to previous accepted if latest failed Judge (Section 9.2)."""
        latest = self._uow.transfers.get_latest_by_node(child_node_id)
        if latest is None:
            raise EntityNotFoundError(
                f"No TransferPackage found for child node '{child_node_id}'."
            )
        prev_accepted = self._uow.transfers.get_latest_accepted_by_node(child_node_id)
        resolution = latest.resolve_delivery(previous_accepted_package=prev_accepted)
        recorder = getattr(self._uow, "record_operational_row", None)
        if recorder is not None:
            with self._uow:
                recorder(
                    "transfer_delivery_logs",
                    {
                        "delivery_id": f"DEL-{uuid4().hex[:12]}",
                        "requesting_parent_node_id": str(
                            resolution.delivered_package.target_parent_node_id
                        ),
                        "child_node_id": str(child_node_id),
                        "delivered_package_id": resolution.delivered_package.package_id,
                        "rejected_latest_package_id": resolution.rejected_latest_package_id,
                        "used_fallback": int(resolution.used_previous_accepted_fallback),
                        "warning_message": resolution.warning_message,
                        "delivered_at": utc_now().isoformat(),
                    },
                )
                self._uow.commit()
        return resolution

    def export_package_csv(self, package: TransferPackage) -> str:
        """Export a TransferPackage using the configured CSVTransferExporterPort."""
        if self._csv_exporter is None:
            raise RuntimeError("CSVTransferExporterPort is not configured.")
        return self._csv_exporter.export_package(package)


from offline_rag.application.services.executor_application_service import ExecutorApplicationService  # noqa: E402
from offline_rag.application.services.rag_application_service import RAGApplicationService  # noqa: E402

__all__ = [
    "DeduplicationPolicy",
    "DocumentIngestionResult",
    "DocumentIngestionService",
    "ExecutorApplicationService",
    "HierarchyApplicationService",
    "IssueApplicationService",
    "IssueCreationResult",
    "KnowledgeApplicationService",
    "KnowledgeDeduplicationService",
    "RAGApplicationService",
    "TransferApplicationService",
    "parse_llm_json_object",
]
