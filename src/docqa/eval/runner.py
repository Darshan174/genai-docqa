from __future__ import annotations

import json
import re
import time
from pathlib import Path

from docqa.eval.metrics import exact_match, f1_score, source_recall
from docqa.logging_config import logger
from docqa.rag.generator import get_generator
from docqa.retrieval.retriever import Retriever


_CITATION_RE = re.compile(r"\[(S\d+)\]")


def _extract_citation_ids(text: str) -> set[str]:
    return set(_CITATION_RE.findall(text or ""))


def run_eval(dataset_path: str, output_path: str | None = None) -> dict:
    retriever = Retriever()
    generator = get_generator()

    dataset = []
    with Path(dataset_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            dataset.append(json.loads(line))

    results = []
    start = time.perf_counter()

    for row in dataset:
        question = row["question"]
        gold_answer = row.get("answer", "")
        gold_sources = set(row.get("sources", []))

        contexts = retriever.retrieve(question)
        response = generator.generate(question, contexts)
        answer = response["answer"]

        citation_ids = _extract_citation_ids(answer)
        id_to_path = {ctx["source_id"]: ctx["source_path"] for ctx in contexts}
        pred_sources = {id_to_path[cid] for cid in citation_ids if cid in id_to_path}

        result = {
            "question": question,
            "answer": answer,
            "exact_match": exact_match(answer, gold_answer),
            "f1": f1_score(answer, gold_answer),
            "source_recall": source_recall(pred_sources, gold_sources),
            "latency_sec": response.get("latency_sec", 0.0),
            "tokens_in": response.get("tokens_in", 0),
            "tokens_out": response.get("tokens_out", 0),
            "pred_sources": sorted(pred_sources),
        }
        results.append(result)

    elapsed = time.perf_counter() - start
    summary = {
        "count": len(results),
        "exact_match": sum(r["exact_match"] for r in results) / max(len(results), 1),
        "f1": sum(r["f1"] for r in results) / max(len(results), 1),
        "source_recall": sum(r["source_recall"] for r in results) / max(len(results), 1),
        "avg_latency_sec": sum(r["latency_sec"] for r in results) / max(len(results), 1),
        "avg_tokens_in": sum(r["tokens_in"] for r in results) / max(len(results), 1),
        "avg_tokens_out": sum(r["tokens_out"] for r in results) / max(len(results), 1),
        "total_runtime_sec": elapsed,
    }

    payload = {"summary": summary, "results": results}
    if output_path:
        Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info("eval_complete", summary=summary)
    return payload
