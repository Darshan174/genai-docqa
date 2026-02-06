from __future__ import annotations

from docqa.config import settings
from docqa.ingestion.embedder import get_embedder
from docqa.logging_config import logger
from docqa.retrieval.vector_store import VectorStore
from docqa.utils.tokens import count_tokens


class Retriever:
    def __init__(self) -> None:
        self.embedder = get_embedder()
        self.store = VectorStore()

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        top_k = top_k or settings.top_k
        query_embedding = self.embedder.embed_texts([query])[0]
        results = self.store.search(query_embedding, limit=top_k)

        selected: list[dict] = []
        token_total = 0
        for idx, result in enumerate(results, start=1):
            token_count = result.get("token_count") or count_tokens(result["text"])
            if token_total + token_count > settings.max_context_tokens:
                break
            token_total += token_count
            result = dict(result)
            result["source_id"] = f"S{idx}"
            selected.append(result)

        logger.info(
            "retrieval_complete",
            query=query,
            retrieved=len(results),
            selected=len(selected),
        )
        return selected
