"""Embed child chunks and load everything into Supabase.

Children are embedded with a contextual header prepended (Book · Chapter · Title)
so a locally-vague passage is still findable — the header is embedded but the
stored `text` stays clean. Parents are stored without embeddings; they're
fetched by id to give the model fuller context at answer time.
"""
from __future__ import annotations

import time

from supabase import create_client

from ..config import settings
from ..llm import embed_texts
from .chunk import Chunk, chunk_book
from .enrich import enrich_chunks

EMBED_BATCH = 100         # paid-tier quota handles large batches fast
UPSERT_BATCH = 500
MAX_BACKOFF = 64


def contextual_text(c: Chunk) -> str:
    """The header-prefixed text that gets embedded (not what we store)."""
    return f"Book {c.book}: {c.chapter_title.title()} | {c.text}"


def _vec_literal(vec: list[float]) -> str:
    """pgvector accepts a bracketed string literal."""
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def _row(c: Chunk, embedding: list[float] | None) -> dict:
    return {
        "chunk_id": c.chunk_id,
        "parent_id": c.parent_id,
        "is_parent": c.is_parent,
        "book": c.book,
        "chapter_in_book": c.chapter_in_book,
        "global_chapter_idx": c.global_chapter_idx,
        "chapter_title": c.chapter_title.title(),
        "start_page": c.start_page,
        "text": c.text,
        "n_tokens": c.n_tokens,
        "characters_present": c.characters_present,
        "embedding": _vec_literal(embedding) if embedding else None,
    }


def load(pdf_path: str | None = None) -> None:
    pdf_path = str(pdf_path or settings.pdf_path)
    chunks = enrich_chunks(chunk_book(pdf_path))
    children = [c for c in chunks if not c.is_parent]
    print(f"Embedding {len(children)} child chunks in batches of {EMBED_BATCH}...")

    embeddings: dict[str, list[float]] = {}
    for i in range(0, len(children), EMBED_BATCH):
        batch = children[i : i + EMBED_BATCH]
        texts = [contextual_text(c) for c in batch]
        backoff = 2
        while True:
            try:
                vecs = embed_texts(texts)
                break
            except Exception as e:
                if "429" not in str(e) or backoff > MAX_BACKOFF:
                    raise
                print(f"  rate limited, backing off {backoff}s...")
                time.sleep(backoff)
                backoff *= 2
        embeddings.update({c.chunk_id: v for c, v in zip(batch, vecs)})
        print(f"  embedded {min(i + EMBED_BATCH, len(children))}/{len(children)}", flush=True)
        time.sleep(0.2)

    rows = [_row(c, embeddings.get(c.chunk_id)) for c in chunks]
    sb = create_client(settings.supabase_url, settings.supabase_key)
    print(f"Upserting {len(rows)} rows into Supabase...")
    for i in range(0, len(rows), UPSERT_BATCH):
        sb.table("chunks").upsert(rows[i : i + UPSERT_BATCH]).execute()
        print(f"  upserted {min(i + UPSERT_BATCH, len(rows))}/{len(rows)}")
    print("Done.")


if __name__ == "__main__":
    load()
