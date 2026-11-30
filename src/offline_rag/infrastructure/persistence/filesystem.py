from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from offline_rag.application.ports import DocumentStoragePort
from offline_rag.domain.shared.errors import DomainValidationError, EntityNotFoundError


class LocalFilesystemDocumentStorage(DocumentStoragePort):
    def __init__(self, root_dir: Path | str) -> None:
        self._root = Path(root_dir).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root_dir(self) -> Path:
        return self._root

    def _resolve_safe_path(self, document_key: str) -> Path:
        if not isinstance(document_key, str) or not document_key.strip():
            raise DomainValidationError("document_key cannot be empty.")
        rel = Path(document_key.strip().lstrip("/\\"))
        candidate = (self._root / rel).resolve()
        if not candidate.is_relative_to(self._root) or candidate == self._root:
            raise DomainValidationError(
                f"Invalid document_key '{document_key}': path escapes storage root."
            )
        return candidate

    @staticmethod
    def _atomic_write_bytes(target: Path, data: bytes) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def save_document(self, document_key: str, raw_bytes: bytes) -> str:
        target = self._resolve_safe_path(document_key)
        digest = hashlib.sha256(raw_bytes).hexdigest().encode("utf-8")
        self._atomic_write_bytes(target, raw_bytes)
        sha256_path = target.with_suffix(target.suffix + ".sha256")
        self._atomic_write_bytes(sha256_path, digest)
        return str(target)

    def load_document(self, document_key: str) -> bytes:
        target = self._resolve_safe_path(document_key)
        if not target.is_file():
            raise EntityNotFoundError(f"Document '{document_key}' not found in local storage.")
        data = target.read_bytes()
        sha256_path = target.with_suffix(target.suffix + ".sha256")
        if sha256_path.is_file():
            expected = sha256_path.read_text(encoding="utf-8").strip()
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected:
                raise DomainValidationError(
                    f"SHA-256 integrity mismatch for '{document_key}': expected {expected}, got {actual}."
                )
        return data

    def exists(self, document_key: str) -> bool:
        try:
            target = self._resolve_safe_path(document_key)
        except DomainValidationError:
            return False
        return target.is_file()

    def delete_document(self, document_key: str) -> None:
        try:
            target = self._resolve_safe_path(document_key)
        except DomainValidationError:
            return
        sha256_path = target.with_suffix(target.suffix + ".sha256")
        for p in (target, sha256_path):
            if p.is_file():
                p.unlink()


__all__ = ["LocalFilesystemDocumentStorage"]
