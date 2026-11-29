"""Persistence adapters for the Infrastructure Layer."""

from offline_rag.infrastructure.persistence.filesystem import LocalFilesystemDocumentStorage
from offline_rag.infrastructure.persistence.in_memory import (
    DeterministicMockEmbeddingAdapter,
    DeterministicMockLLMAdapter,
    DeterministicMockLVMAdapter,
    InMemoryCSVTransferExporter,
    InMemoryDocumentStorage,
    InMemoryExecutorRepository,
    InMemoryIKERepository,
    InMemoryIssueRepository,
    InMemoryKnowledgeRepository,
    InMemoryLayerRepository,
    InMemoryModelRegistryRepository,
    InMemoryModelRuntime,
    InMemoryNodeRepository,
    InMemoryPromptTemplateRepository,
    InMemoryRFPRepository,
    InMemoryTransferPackageRepository,
    InMemoryUnitOfWork,
    InMemoryVectorIndex,
)
from offline_rag.infrastructure.persistence.sqlite import (
    SqliteUnitOfWork,
    SqliteVectorIndex,
)

__all__ = [
    "DeterministicMockEmbeddingAdapter",
    "DeterministicMockLLMAdapter",
    "DeterministicMockLVMAdapter",
    "InMemoryCSVTransferExporter",
    "InMemoryDocumentStorage",
    "InMemoryExecutorRepository",
    "InMemoryIKERepository",
    "InMemoryIssueRepository",
    "InMemoryKnowledgeRepository",
    "InMemoryLayerRepository",
    "InMemoryModelRegistryRepository",
    "InMemoryModelRuntime",
    "InMemoryNodeRepository",
    "InMemoryPromptTemplateRepository",
    "InMemoryRFPRepository",
    "InMemoryTransferPackageRepository",
    "InMemoryUnitOfWork",
    "InMemoryVectorIndex",
    "LocalFilesystemDocumentStorage",
    "SqliteUnitOfWork",
    "SqliteVectorIndex",
]
