"""Document Ingestion Application Service (Phase 4 & Phase 5)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

from offline_rag.application.ports import (
    DocumentStoragePort,
    EmbeddingModelPort,
    LvmLayoutAssistantPort,
    UnitOfWork,
    VectorIndexPort,
)
from offline_rag.application.services.knowledge_deduplication_service import (
    KnowledgeDeduplicationService,
)
from offline_rag.domain.knowledge import (
    ChunkingPolicy,
    DocumentFormat,
    DuplicateDetectionResult,
    ExtractedDocumentContent,
    KnowledgeChunk,
    KnowledgeChunker,
    KnowledgeItem,
    KnowledgeScope,
    KnowledgeVersion,
    MetadataRecord,
)
from offline_rag.domain.shared.base import utc_now
from offline_rag.domain.shared.errors import (
    DomainValidationError,
    EntityNotFoundError,
    InvariantViolationError,
)
from offline_rag.domain.shared.value_objects import (
    CONFIDENTIALITY_RANK,
    NodeIdentifier,
)
from offline_rag.infrastructure.ingestion import DocumentExtractorRegistry

VALID_DEDUPLICATION_POLICIES: tuple[str, ...] = ("allow", "warn", "reject")


@dataclass(frozen=True)
class DocumentIngestionResult:
    knowledge_item: KnowledgeItem
    active_version: KnowledgeVersion
    chunks: tuple[KnowledgeChunk, ...]
    extracted_content: ExtractedDocumentContent
    lvm_assisted: bool
    storage_uri: str | None = None
    duplicate_detection: DuplicateDetectionResult | None = None


class DocumentIngestionService:
    """Application service orchestrating offline document ingestion (DOC, DOCX, PDF)."""

    def __init__(
        self,
        uow: UnitOfWork,
        extractor_registry: DocumentExtractorRegistry | None = None,
        chunker: KnowledgeChunker | None = None,
        lvm_assistant: LvmLayoutAssistantPort | None = None,
        document_storage: DocumentStoragePort | None = None,
        vector_index: VectorIndexPort | None = None,
        embedding_port: EmbeddingModelPort | None = None,
        deduplication_service: KnowledgeDeduplicationService | None = None,
    ) -> None:
        self._uow = uow
        self._extractor_registry = extractor_registry or DocumentExtractorRegistry()
        self._chunker = chunker or KnowledgeChunker(ChunkingPolicy())
        self._lvm_assistant = lvm_assistant
        self._document_storage = document_storage
        self._vector_index = vector_index
        self._embedding_port = embedding_port
        self._deduplication_service = deduplication_service

    @property
    def deduplication_service(self) -> KnowledgeDeduplicationService | None:
        return self._deduplication_service

    def ingest_file(
        self,
        file_path: Path | str,
        owner_node_id: NodeIdentifier,
        metadata: MetadataRecord,
        document_id: str | None = None,
        title: str | None = None,
        force_lvm_assistance: bool = False,
        enforce_strict_node_confidentiality: bool = False,
        deduplication_policy: str = "allow",
    ) -> DocumentIngestionResult:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document file not found: {path}")

        raw_bytes = path.read_bytes()
        resolved_doc_id = document_id.strip() if document_id and document_id.strip() else path.stem
        resolved_title = title.strip() if title and title.strip() else path.stem

        return self.ingest_bytes(
            raw_bytes=raw_bytes,
            file_extension_or_format=path.suffix,
            document_id=resolved_doc_id,
            title=resolved_title,
            owner_node_id=owner_node_id,
            metadata=metadata,
            source_path=str(path),
            force_lvm_assistance=force_lvm_assistance,
            enforce_strict_node_confidentiality=enforce_strict_node_confidentiality,
            deduplication_policy=deduplication_policy,
        )

    def ingest_bytes(
        self,
        raw_bytes: bytes,
        file_extension_or_format: DocumentFormat | str,
        document_id: str,
        title: str,
        owner_node_id: NodeIdentifier,
        metadata: MetadataRecord,
        source_path: str | None = None,
        force_lvm_assistance: bool = False,
        enforce_strict_node_confidentiality: bool = False,
        deduplication_policy: str = "allow",
    ) -> DocumentIngestionResult:
        if not isinstance(owner_node_id, NodeIdentifier):
            raise DomainValidationError("owner_node_id must be a NodeIdentifier.")
        if not isinstance(metadata, MetadataRecord):
            raise DomainValidationError("metadata must be a MetadataRecord.")
        if deduplication_policy not in VALID_DEDUPLICATION_POLICIES:
            raise DomainValidationError(
                f"Invalid deduplication_policy '{deduplication_policy}'. "
                f"Allowed: {VALID_DEDUPLICATION_POLICIES}"
            )

        node = self._uow.nodes.get_by_id(owner_node_id)
        if node is None:
            raise EntityNotFoundError(
                f"Owner Node '{owner_node_id}' is not registered in NodeRepository."
            )
        if metadata.node_id != owner_node_id:
            raise InvariantViolationError(
                f"Metadata node_id ('{metadata.node_id}') does not match owner_node_id ('{owner_node_id}')."
            )
        if enforce_strict_node_confidentiality and (
            CONFIDENTIALITY_RANK[metadata.confidentiality]
            > CONFIDENTIALITY_RANK[node.confidentiality]
        ):
            raise InvariantViolationError(
                f"Document confidentiality ('{metadata.confidentiality}') exceeds "
                f"Node '{owner_node_id}' ceiling ('{node.confidentiality}')."
            )

        extractor = self._extractor_registry.get_extractor(file_extension_or_format)
        extracted = extractor.extract_from_bytes(raw_bytes=raw_bytes, document_id=document_id)

        if force_lvm_assistance and not extracted.requires_lvm_assistance:
            extracted = replace(
                extracted,
                requires_lvm_assistance=True,
                flagged_lvm_pages=extracted.flagged_lvm_pages or (1,),
            )

        existing_item = self._uow.knowledge.get_by_id(document_id)
        if existing_item is not None and deduplication_policy != "reject":
            target_vtag = existing_item.active_version_tag.next_version()
            eff_metadata = metadata.with_active_version(target_vtag)
        else:
            assert metadata.active_version_tag is not None
            target_vtag = metadata.active_version_tag
            eff_metadata = metadata

        lvm_used = False
        if extracted.requires_lvm_assistance and self._lvm_assistant is not None:
            extracted = self._lvm_assistant.enrich_extracted_content(
                extracted=extracted, version_id=target_vtag.tag
            )
            lvm_used = True

        chunks = self._chunker.chunk_document(
            extracted=extracted,
            version_tag=target_vtag,
            inherited_metadata=eff_metadata,
        )

        need_dedup = deduplication_policy != "allow" and self._deduplication_service is not None
        need_index = self._vector_index is not None and self._embedding_port is not None
        precomputed_vecs: tuple[tuple[float, ...], ...] | None = None
        if chunks and self._embedding_port is not None and (need_dedup or need_index):
            precomputed_vecs = self._embedding_port.embed_batch([chk.text for chk in chunks])

        content_hash = extracted.raw_content_hash or "hash-v1"
        dedup_result: DuplicateDetectionResult | None = None
        if need_dedup and self._deduplication_service is not None:
            dedup_result = self._deduplication_service.detect_for_chunks(
                node_id=owner_node_id,
                candidate_chunks=chunks,
                content_hash=content_hash,
                exclude_item_id=document_id if existing_item is not None and deduplication_policy != "reject" else None,
                candidate_vectors=precomputed_vecs,
            )
            if deduplication_policy == "reject" and dedup_result.has_any_duplicate:
                raise InvariantViolationError(
                    "Duplicate knowledge detected and deduplication_policy='reject': "
                    f"exact={dedup_result.exact_matches}, "
                    f"near={[m.existing_item_id for m in dedup_result.near_duplicate_matches]}, "
                    f"overlap={[m.existing_item_id for m in dedup_result.overlap_matches]}"
                )

        if existing_item is not None:
            item = existing_item
            item.add_version(
                content_hash=content_hash,
                change_reason=f"Re-ingested document ({target_vtag.tag})",
                chunks=chunks,
                updated_metadata=eff_metadata,
            )
        else:
            scope = KnowledgeScope(
                owner_node_id=owner_node_id,
                confidentiality=eff_metadata.confidentiality,
                usage_domain=eff_metadata.domain,
            )
            item = KnowledgeItem(
                item_id=document_id,
                title=title,
                scope=scope,
                metadata=eff_metadata,
                initial_content_hash=content_hash,
                document_format=extracted.file_format,
                initial_chunks=chunks,
                initial_change_reason="Initial document ingestion (v1)",
                source_path=source_path,
                requires_lvm_interpretation=extracted.requires_lvm_assistance,
            )
        if lvm_used and extracted.lvm_annotations:
            item.attach_lvm_interpretation("\n".join(extracted.lvm_annotations))

        storage_uri: str | None = None
        storage_key: str | None = None
        recorder = getattr(self._uow, "record_operational_row", None)
        now_iso = utc_now().isoformat()

        try:
            with self._uow:
                if self._document_storage is not None:
                    storage_key = (
                        f"{owner_node_id}/{document_id}@{target_vtag.tag}.{extracted.file_format.value.lower()}"
                    )
                    storage_uri = self._document_storage.save_document(storage_key, raw_bytes)
                    if recorder is not None:
                        recorder(
                            "file_artifacts",
                            {
                                "artifact_id": f"ART-{uuid4().hex[:12]}",
                                "node_id": str(owner_node_id),
                                "item_id": item.item_id,
                                "version_tag": target_vtag.tag,
                                "storage_key": storage_key,
                                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                                "byte_size": len(raw_bytes),
                                "created_at": now_iso,
                            },
                        )

                self._uow.knowledge.save(item)

                if recorder is not None and dedup_result is not None:
                    matches_payload = {
                        "exact": list(dedup_result.exact_matches),
                        "near": [
                            {
                                "item_id": m.existing_item_id,
                                "version_id": m.existing_version_id,
                                "similarity": m.similarity.value,
                            }
                            for m in dedup_result.near_duplicate_matches
                        ],
                        "overlap": [
                            {
                                "item_id": m.existing_item_id,
                                "version_id": m.existing_version_id,
                                "similarity": m.similarity.value,
                            }
                            for m in dedup_result.overlap_matches
                        ],
                    }
                    recorder(
                        "duplicate_detections",
                        {
                            "detection_id": f"DUP-{uuid4().hex[:12]}",
                            "node_id": str(owner_node_id),
                            "candidate_item_id": item.item_id,
                            "query_content_hash": dedup_result.query_content_hash,
                            "is_exact_duplicate": int(dedup_result.is_exact_duplicate),
                            "has_any_duplicate": int(dedup_result.has_any_duplicate),
                            "matches_json": json.dumps(matches_payload, ensure_ascii=False),
                            "created_at": now_iso,
                        },
                    )

                if self._vector_index is not None and self._embedding_port is not None:
                    vecs = (
                        precomputed_vecs
                        if precomputed_vecs is not None
                        else (
                            self._embedding_port.embed_batch([chk.text for chk in chunks])
                            if chunks
                            else ()
                        )
                    )
                    self._vector_index.remove_item_chunks(item.item_id)
                    for chk, vec in zip(item.active_chunks, vecs):
                        self._vector_index.index_chunk(chk, vec)

                self._uow.commit()
        except BaseException:
            if storage_key is not None and self._document_storage is not None:
                self._document_storage.delete_document(storage_key)
            raise

        return DocumentIngestionResult(
            knowledge_item=item,
            active_version=item.active_version,
            chunks=item.active_chunks,
            extracted_content=extracted,
            lvm_assisted=lvm_used,
            storage_uri=storage_uri,
            duplicate_detection=dedup_result,
        )


__all__ = ["DocumentIngestionResult", "DocumentIngestionService"]
