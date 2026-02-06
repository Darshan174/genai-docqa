from __future__ import annotations

from typing import Protocol

import httpx

from docqa.config import settings
from docqa.logging_config import logger


class Embedder(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def dimension(self) -> int:
        ...


class LocalSentenceTransformerEmbedder:
    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(settings.embedding_model)
        self._dim = self.model.get_sentence_embedding_dimension()
        if self._dim != settings.embedding_dim:
            logger.warning(
                "embedding_dim_mismatch",
                model=settings.embedding_model,
                model_dim=self._dim,
                config_dim=settings.embedding_dim,
            )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        )
        return vectors.tolist()

    def dimension(self) -> int:
        return self._dim


class OpenAICompatibleEmbedder:
    def __init__(self) -> None:
        if not settings.embedding_base_url:
            raise ValueError("EMBEDDING_BASE_URL is required for api embeddings")
        if not settings.embedding_model:
            raise ValueError("EMBEDDING_MODEL is required for api embeddings")
        self._client = httpx.Client(timeout=settings.request_timeout_sec)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": settings.embedding_model, "input": texts}
        headers = {}
        if settings.embedding_api_key:
            headers["Authorization"] = f"Bearer {settings.embedding_api_key}"
        url = settings.embedding_base_url.rstrip("/") + "/embeddings"
        response = self._client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()["data"]
        data_sorted = sorted(data, key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in data_sorted]

    def dimension(self) -> int:
        return settings.embedding_dim


def get_embedder() -> Embedder:
    if settings.embedding_provider == "local":
        return LocalSentenceTransformerEmbedder()
    if settings.embedding_provider == "api":
        return OpenAICompatibleEmbedder()
    raise ValueError(f"Unknown embedding provider: {settings.embedding_provider}")
