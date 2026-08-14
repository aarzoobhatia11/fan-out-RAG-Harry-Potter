"""LLM reranker: score retrieved passages against the question, keep the best.

One call per query. On failure it degrades gracefully to the pre-rerank order.
"""
from __future__ import annotations

from ..generation import generate_json
from ..prompts import rerank_prompt


def rerank(
    question: str, passages: list[dict], *, provider: str, api_key: str,
    model: str | None = None, keep: int = 8, floor_per_book: int = 0,
) -> list[dict]:
    """Score the passages with one LLM call and keep the best `keep`.

    floor_per_book: if > 0, guarantee at least that many of each book's
    top-scored passages survive before the remaining budget is filled by score.
    Fan-out uses this to shrink a wide candidate pool to a sane context size
    while keeping per-book coverage. Any failure degrades to the retrieval order.
    """
    if len(passages) <= keep and not floor_per_book:
        return passages
    try:
        raw = generate_json(
            rerank_prompt(question, passages), provider=provider, api_key=api_key,
            model=model, max_tokens=1200,
        )
        scores = raw.get("scores", [])
    except Exception:
        scores = []
    if len(scores) == len(passages):
        ranked = [p for p, _ in sorted(zip(passages, scores), key=lambda x: x[1], reverse=True)]
    else:
        ranked = passages  # graceful fallback: keep retrieval order

    if not floor_per_book:
        return ranked[:keep]

    # Coverage-preserving cap: take each book's best passage(s) up to the floor,
    # then fill the rest of the budget by score.
    out: list[dict] = []
    per: dict[int, int] = {}
    seen: set[int] = set()
    for p in ranked:
        if len(out) >= keep:
            break
        if per.get(p["book"], 0) < floor_per_book:
            out.append(p)
            per[p["book"]] = per.get(p["book"], 0) + 1
            seen.add(id(p))
    for p in ranked:
        if len(out) >= keep:
            break
        if id(p) not in seen:
            out.append(p)
    return out[:keep]
