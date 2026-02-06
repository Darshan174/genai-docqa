from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from tqdm import tqdm

from docqa.ingestion.chunking import chunk_text
from docqa.ingestion.embedder import get_embedder
from docqa.ingestion.loaders import load_document
from docqa.logging_config import logger
from docqa.retrieval.vector_store import VectorStore


SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt"}


def _hash_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def iter_paths(path: str) -> Iterable[Path]:
    root = Path(path)
    if root.is_file():
        if root.suffix.lower() in SUPPORTED_SUFFIXES:
            yield root
        return
    for file_path in root.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield file_path


def ingest_path(path: str) -> dict:
    embedder = get_embedder()
    store = VectorStore()

    total_docs = 0
    total_chunks = 0

    for file_path in tqdm(list(iter_paths(path)), desc="ingesting"):
        source_hash = _hash_file(file_path)
        document = load_document(str(file_path))
        doc_id, inserted = store.upsert_document(
            source_path=document.source_path,
            source_hash=source_hash,
            metadata=document.metadata,
        )
        if not inserted:
            logger.info("document_skipped", source_path=document.source_path)
            continue

        chunks = []
        for section in document.sections:
            base_metadata = dict(section.metadata)
            base_metadata.update(
                {
                    "source_path": document.source_path,
                    "document": document.metadata,
                }
            )
            chunks.extend(chunk_text(section.text, base_metadata))

        if not chunks:
            logger.warning("no_chunks", source_path=document.source_path)
            continue

        embeddings = embedder.embed_texts([chunk.text for chunk in chunks])
        inserted_chunks = store.insert_chunks(doc_id, chunks, embeddings)

        total_docs += 1
        total_chunks += inserted_chunks

    return {"documents": total_docs, "chunks": total_chunks}
