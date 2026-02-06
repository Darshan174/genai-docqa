from __future__ import annotations

import time
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from docqa.api.metrics import REQUEST_COUNT, REQUEST_LATENCY, TOKENS_IN, TOKENS_OUT
from docqa.ingestion.pipeline import ingest_path
from docqa.logging_config import logger
from docqa.rag.generator import get_generator
from docqa.retrieval.retriever import Retriever
from docqa.utils.text import safe_excerpt


router = APIRouter()
_retriever = Retriever()
_generator = get_generator()


class IngestPathRequest(BaseModel):
    path: str = Field(..., description="Absolute or relative path to file or folder")


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    tokens_in: int
    tokens_out: int
    latency_sec: float
    cost_estimate: float | None = None


@router.post("/ingest/path")
def ingest_from_path(request: IngestPathRequest) -> dict:
    start = time.perf_counter()
    try:
        result = ingest_path(request.path)
        REQUEST_COUNT.labels(endpoint="/ingest/path", status="200").inc()
        return result
    except Exception as exc:
        REQUEST_COUNT.labels(endpoint="/ingest/path", status="500").inc()
        logger.exception("ingest_failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        REQUEST_LATENCY.labels(endpoint="/ingest/path").observe(
            time.perf_counter() - start
        )


@router.post("/ingest/upload")
async def ingest_upload(file: UploadFile = File(...)) -> dict:
    start = time.perf_counter()
    temp_path: Path | None = None
    try:
        suffix = Path(file.filename).suffix
        temp_dir = Path("/tmp/docqa_uploads")
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / f"{uuid.uuid4().hex}{suffix}"
        content = await file.read()
        temp_path.write_bytes(content)
        result = ingest_path(str(temp_path))
        REQUEST_COUNT.labels(endpoint="/ingest/upload", status="200").inc()
        return result
    except Exception as exc:
        REQUEST_COUNT.labels(endpoint="/ingest/upload", status="500").inc()
        logger.exception("ingest_failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()
        REQUEST_LATENCY.labels(endpoint="/ingest/upload").observe(
            time.perf_counter() - start
        )


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    start = time.perf_counter()
    try:
        contexts = _retriever.retrieve(request.question, top_k=request.top_k)
        response = _generator.generate(request.question, contexts)

        sources = []
        for ctx in contexts:
            sources.append(
                {
                    "id": ctx["source_id"],
                    "source_path": ctx["source_path"],
                    "metadata": ctx.get("metadata", {}),
                    "excerpt": safe_excerpt(ctx["text"], max_chars=400),
                }
            )

        TOKENS_IN.inc(response.get("tokens_in", 0))
        TOKENS_OUT.inc(response.get("tokens_out", 0))
        REQUEST_COUNT.labels(endpoint="/query", status="200").inc()

        return QueryResponse(
            answer=response["answer"],
            sources=sources,
            tokens_in=response.get("tokens_in", 0),
            tokens_out=response.get("tokens_out", 0),
            latency_sec=response.get("latency_sec", 0.0),
            cost_estimate=response.get("cost_estimate"),
        )
    except Exception as exc:
        REQUEST_COUNT.labels(endpoint="/query", status="500").inc()
        logger.exception("query_failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        REQUEST_LATENCY.labels(endpoint="/query").observe(time.perf_counter() - start)
