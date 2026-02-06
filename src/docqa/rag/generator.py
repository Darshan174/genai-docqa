from __future__ import annotations

import time

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential_jitter

from docqa.config import settings
from docqa.logging_config import logger
from docqa.rag.prompt import build_prompt
from docqa.utils.tokens import count_tokens


class ChatGenerator:
    def __init__(self) -> None:
        if not settings.llm_base_url:
            raise ValueError("LLM_BASE_URL is required for api generation")
        if not settings.llm_model:
            raise ValueError("LLM_MODEL is required for api generation")
        self._client = httpx.Client(timeout=settings.request_timeout_sec)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(initial=1, max=8))
    def generate(self, question: str, contexts: list[dict]) -> dict:
        messages = build_prompt(question, contexts)
        payload = {
            "model": settings.llm_model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": settings.answer_max_tokens,
        }
        headers = {}
        if settings.llm_api_key:
            headers["Authorization"] = f"Bearer {settings.llm_api_key}"
        url = settings.llm_base_url.rstrip("/") + "/chat/completions"

        start = time.perf_counter()
        response = self._client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        elapsed = time.perf_counter() - start

        data = response.json()
        content = data["choices"][0]["message"]["content"]
        tokens_in = sum(count_tokens(m["content"], settings.llm_model) for m in messages)
        tokens_out = count_tokens(content, settings.llm_model)
        cost_estimate = None
        if settings.cost_per_1k_input is not None or settings.cost_per_1k_output is not None:
            cost_in = (tokens_in / 1000) * (settings.cost_per_1k_input or 0.0)
            cost_out = (tokens_out / 1000) * (settings.cost_per_1k_output or 0.0)
            cost_estimate = cost_in + cost_out

        logger.info(
            "generation_complete",
            latency_sec=elapsed,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_estimate=cost_estimate,
        )

        return {
            "answer": content,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_sec": elapsed,
            "cost_estimate": cost_estimate,
        }


def get_generator() -> ChatGenerator:
    return ChatGenerator()
