"""LLM reranker: score retrieved passages against the question, keep the best.

One call per query. On failure it degrades gracefully to the pre-rerank order.
"""
from __future__ import annotations

from ..generation import generate_json
from ..prompts import rerank_prompt


def rerank(
    question: str, passages: list[dict], *, provider: str, api_key: str,
    model: str | None = None, keep: int = 8,
) -> list[dict]:
    """Score the passages with one LLM call and keep the best `keep`.

    Used on the naive path only. Fan-out skips it (it's capped without a model
    call) to stay inside the latency budget. Degrades to retrieval order on error.
    """
    if len(passages) <= keep:
        return passages
    try:
        raw = generate_json(
            rerank_prompt(question, passages), provider=provider, api_key=api_key,
            model=model, max_tokens=1200,
        )
        scores = raw.get("scores", [])
    except Exception:
        return passages[:keep]
    if len(scores) != len(passages):
        return passages[:keep]
    ranked = sorted(zip(passages, scores), key=lambda x: x[1], reverse=True)
    return [p for p, _ in ranked[:keep]]
