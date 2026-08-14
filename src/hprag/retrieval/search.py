"""The one shared search tool, used identically by naive and agentic retrieval.

Hybrid: dense (vector) + lexical (keyword) results fused with Reciprocal Rank
Fusion, so exact names and semantic themes both surface. Every search respects
the spoiler ceiling and an optional per-book filter, and returns each child
match with its parent's fuller text attached for generation.
"""
from __future__ import annotations

import re
import threading

from ..config import settings
from ..llm import embed_query

from supabase import create_client

# Words to drop from the keyword query so distinctive terms (names, "erised")
# aren't AND'd away by common ones.
_STOP = {
    "how", "many", "times", "which", "does", "did", "the", "and", "for", "was",
    "were", "with", "what", "who", "why", "when", "where", "are", "that", "this",
    "his", "her", "him", "she", "they", "them", "book", "books", "series",
}


def _keyword_query(q: str) -> str:
    """Turn a natural-language question into an OR of its content words, so a
    keyword match on any distinctive term (a name, a spell, 'Erised') counts —
    instead of requiring every word to appear in one chunk."""
    terms = [w for w in re.findall(r"[a-z0-9']+", q.lower()) if len(w) > 2 and w not in _STOP]
    return " OR ".join(dict.fromkeys(terms)) or q

# One Supabase client per thread — the client's HTTP/2 connection is not
# thread-safe, and fan-out searches run in parallel threads.
_local = threading.local()


def _sb():
    if not hasattr(_local, "client"):
        _local.client = create_client(settings.supabase_url, settings.supabase_key)
    return _local.client


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def _rrf(rankings: list[list[dict]], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion — merge multiple result lists by rank, not score."""
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            cid = item["chunk_id"]
            items[cid] = item
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return [items[cid] for cid in sorted(scores, key=scores.get, reverse=True)]


def _attach_parents(results: list[dict]) -> list[dict]:
    parent_ids = list({r["parent_id"] for r in results})
    if not parent_ids:
        return results
    rows = (
        _sb().table("chunks").select("chunk_id,text").in_("chunk_id", parent_ids)
        .execute().data
    )
    ptext = {p["chunk_id"]: p["text"] for p in rows}
    for r in results:
        r["parent_text"] = ptext.get(r["parent_id"], r["text"])
    return results


def search(
    query: str, max_chapter: int = 999, book_filter: int | None = None,
    k: int = 8, candidates: int = 30, query_vec: list[float] | None = None,
    mode: str = "hybrid", attach_parents: bool = True,
) -> list[dict]:
    """Search with the spoiler ceiling `max_chapter`.

    mode: "dense" (vectors only), "keyword" (keywords only), or "hybrid" (both,
    fused with RRF). Pass `query_vec` to reuse one embedding across a fan-out.
    attach_parents=False skips the parent-text fetch so a fan-out can do it once
    after merging instead of once per book.
    """
    rankings = []
    if mode in ("dense", "hybrid"):
        vec = query_vec if query_vec is not None else embed_query(query)
        rankings.append(_sb().rpc("match_chunks", {
            "query_embedding": _vec_literal(vec), "match_count": candidates,
            "max_chapter": max_chapter, "book_filter": book_filter,
        }).execute().data)
    if mode in ("keyword", "hybrid"):
        rankings.append(_sb().rpc("keyword_chunks", {
            "query_text": _keyword_query(query), "match_count": candidates,
            "max_chapter": max_chapter, "book_filter": book_filter,
        }).execute().data)
    fused = _rrf(rankings)[:k]
    return _attach_parents(fused) if attach_parents else fused


def chapter_ceiling(book: int, chapter_in_book: int) -> int:
    """Global chapter index for a (book, chapter) — the spoiler ceiling."""
    rows = (
        _sb().table("chunks").select("global_chapter_idx")
        .eq("book", book).eq("chapter_in_book", chapter_in_book)
        .limit(1).execute().data
    )
    return rows[0]["global_chapter_idx"] if rows else 999


def fetch_by_position(
    book: int, where: str = "end", max_chapter: int = 999, limit: int = 6
) -> list[dict]:
    """Positional fetch — the opening or closing passages of a book.

    Vector search is blind to position, so 'the end of book 4' is answered from
    metadata: order the book's child chunks by page and take the head or tail.
    """
    rows = (
        _sb().table("chunks")
        .select("chunk_id,parent_id,book,chapter_in_book,global_chapter_idx,"
                "chapter_title,start_page,text,characters_present")
        .eq("book", book).eq("is_parent", False)
        .lte("global_chapter_idx", max_chapter)
        .order("start_page", desc=(where == "end"))
        .limit(limit).execute().data
    )
    if where == "end":
        rows = rows[::-1]  # restore reading order
    return _attach_parents(rows)


if __name__ == "__main__":
    for q in ["the prophecy about Harry and Voldemort", "Marauder's Map"]:
        hits = search(q, k=4)
        print(f"\nQ: {q}")
        for h in hits:
            print(f"  Bk{h['book']}·Ch{h['chapter_in_book']} {h['chapter_title']} p{h['start_page']}")
