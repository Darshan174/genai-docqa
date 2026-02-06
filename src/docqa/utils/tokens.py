from __future__ import annotations

import math

try:
    import tiktoken  # type: ignore
except Exception:  # pragma: no cover
    tiktoken = None


def count_tokens(text: str, model_hint: str | None = None) -> int:
    if not text:
        return 0
    if tiktoken is None:
        words = text.split()
        return max(1, math.ceil(len(words) * 1.3))
    try:
        encoder = tiktoken.encoding_for_model(model_hint or "gpt-4o-mini")
    except Exception:
        encoder = tiktoken.get_encoding("cl100k_base")
    return len(encoder.encode(text))
