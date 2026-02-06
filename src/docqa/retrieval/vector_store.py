from __future__ import annotations

from typing import Iterable
import uuid

from pgvector.psycopg import Vector

from docqa.db import get_conn
from docqa.ingestion.chunking import Chunk
from docqa.logging_config import logger


class VectorStore:
    def upsert_document(self, source_path: str, source_hash: str, metadata: dict) -> tuple[uuid.UUID, bool]:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM documents WHERE source_hash = %s",
                    (source_hash,),
                )
                row = cur.fetchone()
                if row:
                    return row[0], False

                doc_id = uuid.uuid4()
                cur.execute(
                    "INSERT INTO documents (id, source_path, source_hash, metadata) VALUES (%s, %s, %s, %s)",
                    (doc_id, source_path, source_hash, metadata),
                )
                logger.info("document_inserted", doc_id=str(doc_id), source_path=source_path)
                return doc_id, True

    def insert_chunks(
        self,
        document_id: uuid.UUID,
        chunks: Iterable[Chunk],
        embeddings: list[list[float]],
    ) -> int:
        chunk_list = list(chunks)
        if not chunk_list:
            return 0
        if len(chunk_list) != len(embeddings):
            raise ValueError("Embeddings length mismatch")

        rows = []
        for idx, chunk in enumerate(chunk_list):
            chunk_id = uuid.uuid4()
            rows.append(
                (
                    chunk_id,
                    document_id,
                    idx,
                    chunk.text,
                    chunk.metadata,
                    Vector(embeddings[idx]),
                    chunk.token_count,
                    chunk.char_start,
                    chunk.char_end,
                )
            )

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO chunks (
                        id, document_id, chunk_index, text, metadata, embedding,
                        token_count, char_start, char_end
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    rows,
                )

        logger.info("chunks_inserted", document_id=str(document_id), count=len(rows))
        return len(rows)

    def search(self, query_embedding: list[float], limit: int = 8) -> list[dict]:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        c.id,
                        c.text,
                        c.metadata,
                        c.chunk_index,
                        c.token_count,
                        c.char_start,
                        c.char_end,
                        d.source_path,
                        d.metadata AS doc_metadata,
                        (c.embedding <=> %s) AS distance
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    ORDER BY c.embedding <=> %s
                    LIMIT %s
                    """,
                    (Vector(query_embedding), Vector(query_embedding), limit),
                )
                rows = cur.fetchall()

        results = []
        for row in rows:
            results.append(
                {
                    "chunk_id": str(row[0]),
                    "text": row[1],
                    "metadata": row[2],
                    "chunk_index": row[3],
                    "token_count": row[4],
                    "char_start": row[5],
                    "char_end": row[6],
                    "source_path": row[7],
                    "doc_metadata": row[8],
                    "distance": float(row[9]),
                }
            )
        return results
