# docqa

Production-grade RAG system for answering questions over large, unstructured documents with:
- High factual accuracy via grounded prompting
- Traceability to sources with inline citations and source metadata
- Measurable quality metrics (EM, F1, source recall)
- Predictable latency/cost via token accounting and metrics

## Architecture

1. Ingest documents (PDF / markdown / text)
2. Smart chunking with metadata
3. Embeddings + vector search (pgvector)
4. RAG with grounded prompting and citations
5. API interface (FastAPI)
6. Automatic evaluation (JSONL test set)
7. Logging + Prometheus metrics

## Quickstart

### 1) Start Postgres + pgvector

```bash
docker compose up -d
```

Note: `db/init.sql` uses `VECTOR(384)`. If your embedding model uses a different dimension, update that file before starting the container.

### 2) Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 3) Configure environment

```bash
cp .env.example .env
```

Set at minimum:
- `LLM_BASE_URL`
- `LLM_MODEL`
- `LLM_API_KEY` (if required)

If you want API-based embeddings:
- `EMBEDDING_PROVIDER=api`
- `EMBEDDING_BASE_URL`
- `EMBEDDING_MODEL`
- `EMBEDDING_API_KEY` (if required)

### 4) Ingest documents

```bash
python scripts/ingest.py /path/to/docs
```

### 5) Run the API

```bash
uvicorn docqa.api.app:app --host 0.0.0.0 --port 8000
```

### 6) Query

```bash
curl -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the refund policy?"}'
```

Response includes inline citations like `[S1]` and a `sources` list with metadata.

## Evaluation

Create a JSONL file:

```json
{"question":"What is the refund policy?","answer":"Refunds are available within 30 days...","sources":["/path/to/doc.pdf"]}
```

Run evaluation:

```bash
python scripts/eval.py data/eval_sample.jsonl --output eval_results.json
```

Metrics:
- Exact Match (EM)
- F1 score
- Source recall (coverage of expected sources)
- Latency + token usage

## Observability

- Structured logs via `structlog`
- Prometheus metrics at `/metrics`
  - `docqa_request_latency_sec`
  - `docqa_request_count`
  - `docqa_tokens_in`
  - `docqa_tokens_out`

## Configuration highlights

- `CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS`
- `TOP_K`, `MAX_CONTEXT_TOKENS`
- `ANSWER_MAX_TOKENS`, `REQUEST_TIMEOUT_SEC`
- `EMBEDDING_PROVIDER`, `LLM_PROVIDER`
- `COST_PER_1K_INPUT`, `COST_PER_1K_OUTPUT` for cost estimates in responses

## Notes

- The system is intentionally API-first and CLI-friendly.
- No fine-tuning or custom model training included.
- Use the provided metrics to track accuracy, latency, and cost.
