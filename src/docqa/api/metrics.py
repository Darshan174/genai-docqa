from __future__ import annotations

from prometheus_client import Counter, Histogram


REQUEST_LATENCY = Histogram(
    "docqa_request_latency_sec",
    "Request latency in seconds",
    ["endpoint"],
)
REQUEST_COUNT = Counter(
    "docqa_request_count",
    "Request count",
    ["endpoint", "status"],
)
TOKENS_IN = Counter(
    "docqa_tokens_in",
    "Input tokens",
)
TOKENS_OUT = Counter(
    "docqa_tokens_out",
    "Output tokens",
)
