"""LLM + embedding access.

Embeddings are Gemini-only. Generation is provider-swappable so the app can
take a user's own key at runtime (bring-your-own-key) — see `generate`.
"""
from __future__ import annotations

from google import genai
from google.genai import types

from .config import settings

_gemini = genai.Client(api_key=settings.gemini_api_key)


def embed_texts(
    texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT"
) -> list[list[float]]:
    """Embed a batch of texts with Gemini at the configured dimensionality.

    task_type is RETRIEVAL_DOCUMENT when embedding chunks for storage and
    RETRIEVAL_QUERY when embedding a user's question — Gemini tunes the vector
    space differently for each side of the search.
    """
    resp = _gemini.models.embed_content(
        model=settings.embedding_model,
        contents=texts,
        config=types.EmbedContentConfig(
            output_dimensionality=settings.embedding_dim, task_type=task_type
        ),
    )
    return [e.values for e in resp.embeddings]


def embed_query(text: str) -> list[float]:
    return embed_texts([text], task_type="RETRIEVAL_QUERY")[0]
