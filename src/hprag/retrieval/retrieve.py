"""Dispatch retrieval by the router's query type.

- cross_book        → fan out one search per book, in parallel (one embedding reused)
- chapter/positional → metadata fetch (page order) when it's about a book's end/opening
- whole_book        → book-filtered search, wider net
- lookup / character → single-pass search
Everything respects the spoiler ceiling `max_chapter`.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

from ..ingestion.enrich import characters_in_query
from ..llm import embed_query
from .search import fetch_by_position, search

_POSITION = re.compile(r"\b(end|ending|finale|last|conclusion|opening|beginning|start|first)\b", re.I)
ALL_BOOKS = list(range(1, 8))


def _dedupe(passages: list[dict]) -> list[dict]:
    seen, out = set(), []
    for p in passages:
        if p["chunk_id"] not in seen:
            seen.add(p["chunk_id"])
            out.append(p)
    return out


def _fanout(question: str, books: list[int], max_chapter: int, mode: str, k: int = 3) -> list[dict]:
    """Search each book in parallel and merge — guarantees per-book coverage."""
    vec = embed_query(question) if mode != "keyword" else None
    def one(book: int) -> list[dict]:
        return search(question, max_chapter=max_chapter, book_filter=book,
                      k=k, query_vec=vec, mode=mode)
    with ThreadPoolExecutor(max_workers=min(7, len(books))) as ex:
        batches = list(ex.map(one, books))
    return _dedupe([p for batch in batches for p in batch])


def _dispatch(question: str, route: dict, max_chapter: int) -> list[dict]:
    mode = route.get("search_mode", "hybrid")
    books = route["books"] or ALL_BOOKS

    # Positional ("the end/opening of book N") → metadata fetch by page order.
    if route.get("position") and len(books) == 1:
        return fetch_by_position(books[0], where=route["position"], max_chapter=max_chapter)

    if route["strategy"] == "fanout":
        return _fanout(question, books, max_chapter, mode)

    # Naive: one search (optionally filtered to a single named book).
    book = books[0] if len(books) == 1 else None
    return search(question, max_chapter=max_chapter, book_filter=book, k=10, mode=mode)


def retrieve(question: str, route: dict, max_chapter: int = 999) -> list[dict]:
    passages = _dispatch(question, route, max_chapter)

    # If the question names a character, keep only passages that actually feature
    # them — this drops the semantic noise ("snape good" was pulling in Hermione
    # scenes). Only apply it if enough focused passages remain.
    named = characters_in_query(question)
    if named and passages:
        focus = named[0]
        focused = [p for p in passages if focus in (p.get("characters_present") or [])]
        if len(focused) >= 3:
            passages = focused

    # Graceful fallback: if the routed strategy found nothing, retry with the
    # MOST robust retrieval — a hybrid fan-out across every book. Fan-out (not a
    # global top-k) so coverage isn't lost to clustering, and hybrid so both the
    # meaning and keyword halves are in play.
    if not passages:
        passages = _fanout(question, ALL_BOOKS, max_chapter, "hybrid")
    return passages
