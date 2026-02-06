from __future__ import annotations

from dataclasses import dataclass
import re

from docqa.config import settings
from docqa.utils.text import normalize_whitespace
from docqa.utils.tokens import count_tokens


_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")


@dataclass
class Chunk:
    text: str
    metadata: dict
    token_count: int
    char_start: int
    char_end: int


def split_sentences_with_spans(text: str) -> list[tuple[str, int, int]]:
    normalized = normalize_whitespace(text)
    spans: list[tuple[str, int, int]] = []
    for match in _SENTENCE_RE.finditer(normalized):
        sentence = match.group().strip()
        if not sentence:
            continue
        spans.append((sentence, match.start(), match.end()))
    return spans


def chunk_text(text: str, base_metadata: dict) -> list[Chunk]:
    spans = split_sentences_with_spans(text)
    if not spans:
        return []

    chunks: list[Chunk] = []
    i = 0
    while i < len(spans):
        token_total = 0
        start_idx = i
        end_idx = i

        while end_idx < len(spans):
            sentence, _, _ = spans[end_idx]
            sentence_tokens = count_tokens(sentence, settings.embedding_model)
            if token_total + sentence_tokens > settings.chunk_size_tokens:
                if token_total >= settings.min_chunk_size_tokens:
                    break
            token_total += sentence_tokens
            end_idx += 1

        if end_idx == start_idx:
            end_idx = min(start_idx + 1, len(spans))
            sentence = spans[start_idx][0]
            token_total = count_tokens(sentence, settings.embedding_model)

        chunk_sentences = [s for s, _, _ in spans[start_idx:end_idx]]
        char_start = spans[start_idx][1]
        char_end = spans[end_idx - 1][2]
        chunk_text_value = " ".join(chunk_sentences).strip()

        chunks.append(
            Chunk(
                text=chunk_text_value,
                metadata=dict(base_metadata),
                token_count=token_total,
                char_start=char_start,
                char_end=char_end,
            )
        )

        if end_idx >= len(spans):
            break

        overlap_tokens = settings.chunk_overlap_tokens
        back_tokens = 0
        overlap_idx = end_idx
        while overlap_idx > start_idx and back_tokens < overlap_tokens:
            overlap_idx -= 1
            back_tokens += count_tokens(spans[overlap_idx][0], settings.embedding_model)
        i = max(overlap_idx, start_idx + 1)

    return chunks
