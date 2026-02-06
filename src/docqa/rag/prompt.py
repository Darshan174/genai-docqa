from __future__ import annotations

SYSTEM_PROMPT = """
You are a precise assistant. Answer only using the provided sources.
If the sources do not contain the answer, say you do not have enough information.
Cite sources inline using [S#] for every claim.
Keep answers concise, factual, and grounded.
""".strip()


def format_contexts(contexts: list[dict]) -> str:
    lines = []
    for ctx in contexts:
        source_id = ctx["source_id"]
        text = ctx["text"].strip()
        lines.append(f"[{source_id}] {text}")
    return "\n\n".join(lines)


def build_prompt(question: str, contexts: list[dict]) -> list[dict]:
    context_block = format_contexts(contexts)
    user_prompt = (
        "Sources:\n"
        f"{context_block}\n\n"
        "Question:\n"
        f"{question}\n\n"
        "Answer with citations like [S1], [S2]."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
