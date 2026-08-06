"""LLM reranker — score retrieved passages against the question, keep the best.

One call per query. On failure it degrades gracefully to the pre-rerank order.
"""
from __future__ import annotations

from ..generation import generate_json
from ..prompts import rerank_prompt


def rerank(
    question: str, passages: list[dict], *, provider: str, api_key: str,
    model: str | None = None, keep: int = 8,
) -> list[dict]:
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
