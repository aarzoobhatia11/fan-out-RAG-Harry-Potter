"""Query router — one LLM call that classifies the question and how to search it.

Returns {in_scope, type, search_mode, books}. On any failure it falls back to a
safe default (in-scope, hybrid search across all books) so a bad classification
never breaks the pipeline.
"""
from __future__ import annotations

from ..generation import generate_json
from ..prompts import router_prompt

VALID_STRATEGIES = {"naive", "fanout"}
VALID_MODES = {"dense", "keyword", "hybrid"}

_FALLBACK = {"in_scope": True, "ambiguous": False, "clarify": "", "strategy": "naive",
             "search_mode": "hybrid", "books": [], "position": None}


def route(question: str, *, provider: str, api_key: str, model: str | None = None) -> dict:
    try:
        raw = generate_json(
            router_prompt(question), provider=provider, api_key=api_key,
            model=model, max_tokens=600,
        )
    except Exception:
        return dict(_FALLBACK)

    books = [b for b in (raw.get("books") or []) if isinstance(b, int) and 1 <= b <= 7]
    pos = raw.get("position")
    ambiguous = bool(raw.get("ambiguous", False))
    return {
        "in_scope": bool(raw.get("in_scope", True)),
        "ambiguous": ambiguous,
        "clarify": (raw.get("clarify") or "").strip() if ambiguous else "",
        "strategy": raw.get("strategy") if raw.get("strategy") in VALID_STRATEGIES else "naive",
        "search_mode": raw.get("search_mode") if raw.get("search_mode") in VALID_MODES else "hybrid",
        "books": books,
        "position": pos if pos in ("start", "end") else None,
    }
