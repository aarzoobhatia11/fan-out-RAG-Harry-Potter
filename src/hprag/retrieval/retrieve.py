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
from .search import _attach_parents, fetch_by_position, search

_POSITION = re.compile(r"\b(end|ending|finale|last|conclusion|opening|beginning|start|first)\b", re.I)
ALL_BOOKS = list(range(1, 8))


def _dedupe(passages: list[dict]) -> list[dict]:
    seen, out = set(), []
    for p in passages:
        if p["chunk_id"] not in seen:
            seen.add(p["chunk_id"])
            out.append(p)
    return out


# Persistent pool: reused across requests so each worker thread's Supabase
# connection stays warm (a fresh client + TLS/HTTP2 handshake per query was a
# big chunk of retrieval latency).
_POOL = ThreadPoolExecutor(max_workers=7)


def _fanout(question: str, books: list[int], max_chapter: int, mode: str,
            k: int = 3, query_vec: list[float] | None = None) -> list[dict]:
    """Search each book in parallel and merge — guarantees per-book coverage.
    Reuses a warm thread pool and an optional precomputed query embedding."""
    if mode == "keyword":
        vec = None
    elif query_vec is not None:
        vec = query_vec
    else:
        vec = embed_query(question)

    def one(book: int) -> list[dict]:
        # Skip the per-book parent fetch; the caller attaches parents once.
        return search(question, max_chapter=max_chapter, book_filter=book,
                      k=k, query_vec=vec, mode=mode, attach_parents=False)
    batches = list(_POOL.map(one, books))
    return _dedupe([p for batch in batches for p in batch])


def _cap(passages: list[dict], keep: int = 10) -> list[dict]:
    """Trim a fan-out pool to `keep`, round-robin by book (each book's best first),
    so every book stays represented. No LLM call — keeps latency to two model calls."""
    by_book: dict[int, list[dict]] = {}
    for p in passages:
        by_book.setdefault(p["book"], []).append(p)
    out, depth = [], 0
    while len(out) < keep and any(depth < len(v) for v in by_book.values()):
        for v in by_book.values():
            if depth < len(v):
                out.append(v[depth])
                if len(out) >= keep:
                    break
        depth += 1
    return out


def _dispatch(question: str, route: dict, max_chapter: int,
              query_vec: list[float] | None = None) -> list[dict]:
    mode = route.get("search_mode", "hybrid")
    books = route["books"] or ALL_BOOKS

    # Positional ("the end/opening of book N") → metadata fetch by page order.
    if route.get("position") and len(books) == 1:
        return fetch_by_position(books[0], where=route["position"], max_chapter=max_chapter)

    if route["strategy"] == "fanout":
        return _attach_parents(_cap(_fanout(question, books, max_chapter, mode, query_vec=query_vec)))

    # Naive: one search (optionally filtered to a single named book).
    book = books[0] if len(books) == 1 else None
    return search(question, max_chapter=max_chapter, book_filter=book, k=10,
                  mode=mode, query_vec=query_vec)


def retrieve(question: str, route: dict, max_chapter: int = 999,
             query_vec: list[float] | None = None) -> list[dict]:
    passages = _dispatch(question, route, max_chapter, query_vec=query_vec)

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
        passages = _attach_parents(_cap(_fanout(question, ALL_BOOKS, max_chapter, "hybrid", query_vec=query_vec)))
    return passages
