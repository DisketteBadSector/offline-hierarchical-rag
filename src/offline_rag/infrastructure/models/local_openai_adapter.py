from __future__ import annotations

from typing import Callable, Iterable, Sequence
from urllib.parse import urlparse

import requests

from offline_rag.application.ports import (
    EmbeddingModelPort,
    LLMModelPort,
    ModelRuntimePort,
)
from offline_rag.domain.shared.errors import DomainValidationError

ALLOWED_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


def validate_loopback_endpoint(endpoint_url: str) -> str:
    if not isinstance(endpoint_url, str) or not endpoint_url.strip():
        raise DomainValidationError("endpoint_url cannot be empty.")
    cleaned = endpoint_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise DomainValidationError(
            f"Invalid endpoint scheme '{parsed.scheme}'; expected http or https."
        )
    if parsed.hostname not in ALLOWED_LOOPBACK_HOSTS:
        raise DomainValidationError(
            f"Offline security violation: endpoint host '{parsed.hostname}' is not in {sorted(ALLOWED_LOOPBACK_HOSTS)}."
        )
    return cleaned


def _build_offline_loopback_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


class LocalhostOpenAICompatLLMAdapter(LLMModelPort):
    def __init__(
        self,
        endpoint_url: str = "http://localhost:1235/v1",
        model_id: str = "diba-base",
        timeout_seconds: float = 60.0,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise DomainValidationError("model_id cannot be empty.")
        self._endpoint_url = validate_loopback_endpoint(endpoint_url)
        self._model_id = model_id.strip()
        self._timeout = float(timeout_seconds)
        self._session = _build_offline_loopback_session()

    @property
    def endpoint_url(self) -> str:
        return self._endpoint_url

    @property
    def model_id(self) -> str:
        return self._model_id

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> str:
        resp = self._session.post(
            f"{self._endpoint_url}/chat/completions",
            json={
                "model": self._model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=self._timeout,
            allow_redirects=False,
        )
        if 300 <= resp.status_code < 400:
            raise DomainValidationError(
                f"Offline security violation: redirect ({resp.status_code}) from local endpoint is disallowed."
            )
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"])


class LocalhostOpenAICompatEmbeddingAdapter(EmbeddingModelPort):
    def __init__(
        self,
        endpoint_url: str = "http://localhost:1235/v1",
        model_id: str = "bge-m3",
        timeout_seconds: float = 30.0,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise DomainValidationError("model_id cannot be empty.")
        self._endpoint_url = validate_loopback_endpoint(endpoint_url)
        self._model_id = model_id.strip()
        self._timeout = float(timeout_seconds)
        self._session = _build_offline_loopback_session()

    @property
    def endpoint_url(self) -> str:
        return self._endpoint_url

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed_text(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        if not texts:
            return ()
        resp = self._session.post(
            f"{self._endpoint_url}/embeddings",
            json={"model": self._model_id, "input": list(texts)},
            timeout=self._timeout,
            allow_redirects=False,
        )
        if 300 <= resp.status_code < 400:
            raise DomainValidationError(
                f"Offline security violation: redirect ({resp.status_code}) from local endpoint is disallowed."
            )
        resp.raise_for_status()
        payload = resp.json()
        ordered = sorted(payload["data"], key=lambda item: int(item["index"]))
        return tuple(tuple(float(v) for v in row["embedding"]) for row in ordered)


class LocalModelRuntimeAdapter(ModelRuntimePort):
    def __init__(
        self,
        allow_cpu_embedding_coexistence: bool = False,
        cpu_embedding_model_ids: Iterable[str] = ("bge-m3",),
        on_load_hook: Callable[[str], None] | None = None,
        on_unload_hook: Callable[[str], None] | None = None,
    ) -> None:
        self._allow_cpu_coexistence = bool(allow_cpu_embedding_coexistence)
        self._cpu_models = frozenset(m.strip() for m in cpu_embedding_model_ids if m.strip())
        self._on_load = on_load_hook
        self._on_unload = on_unload_hook
        self._loaded: list[str] = []
        self.operations_log: list[tuple[str, str]] = []

    def load_model(self, model_id: str) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise DomainValidationError("model_id cannot be empty.")
        target = model_id.strip()
        if target in self._loaded:
            return

        if self._allow_cpu_coexistence:
            if target not in self._cpu_models:
                for active in list(self._loaded):
                    if active not in self._cpu_models:
                        self.unload_model(active)
        else:
            for active in list(self._loaded):
                self.unload_model(active)

        if self._on_load is not None:
            self._on_load(target)
        self._loaded.append(target)
        self.operations_log.append(("load", target))

    def unload_model(self, model_id: str) -> None:
        target = model_id.strip()
        if target in self._loaded:
            if self._on_unload is not None:
                self._on_unload(target)
            self._loaded.remove(target)
            self.operations_log.append(("unload", target))

    def get_loaded_models(self) -> tuple[str, ...]:
        return tuple(self._loaded)


__all__ = [
    "ALLOWED_LOOPBACK_HOSTS",
    "LocalModelRuntimeAdapter",
    "LocalhostOpenAICompatEmbeddingAdapter",
    "LocalhostOpenAICompatLLMAdapter",
    "validate_loopback_endpoint",
]
