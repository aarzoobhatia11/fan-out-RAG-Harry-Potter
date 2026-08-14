"""The Ask pipeline: guardrails → router → retrieve → rerank → generate.

All generation (router, rerank, answer) runs on the user's key (BYOK). Query
embedding runs on the owner's Gemini key server-side. Returns an Answer with the
text, the passages used, and which books the evidence came from.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .generation import generate
from .guardrails import validate_question
from .llm import embed_query
from .prompts import ANSWER_SYSTEM, answer_user_prompt
from .retrieval.rerank import rerank
from .retrieval.retrieve import retrieve
from .retrieval.router import route

_EMBED_POOL = ThreadPoolExecutor(max_workers=2)

REFUSAL = ("I can only answer questions about the Harry Potter books. Ask me about a "
           "character, event, spell, or theme from the series.")
NO_EVIDENCE = "I couldn't find anything about that in the parts of the books you've read."


@dataclass
class Answer:
    text: str
    books_covered: list[int] = field(default_factory=list)
    passages: list[dict] = field(default_factory=list)
    route: dict = field(default_factory=dict)
    refused: bool = False


def answer_question(
    question: str, *, provider: str, api_key: str, model: str | None = None,
    max_chapter: int = 999, spoiler_label: str = "the whole series",
) -> Answer:
    q = validate_question(question, has_key=bool(api_key))  # raises GuardrailError

    # Embed the query in parallel with the router call (they're independent), so
    # retrieval doesn't pay for the embedding round-trip on its own.
    vec_future = _EMBED_POOL.submit(embed_query, q)
    r = route(q, provider=provider, api_key=api_key, model=model)

    if not r["in_scope"] or r.get("ambiguous"):
        vec_future.cancel()
        if not r["in_scope"]:
            return Answer(text=REFUSAL, route=r, refused=True)
        # Ambiguous / incomplete question: ask the user to clarify BEFORE spending
        # a search or a generation call on it.
        clarify = r.get("clarify") or (
            "Your question is a little unclear. Could you name the character, spell, "
            "place, or event you mean?"
        )
        return Answer(text=clarify, route=r, refused=True)

    try:
        query_vec = vec_future.result()
    except Exception:
        query_vec = None
    passages = retrieve(q, r, max_chapter=max_chapter, query_vec=query_vec)
    if not passages:
        return Answer(text=NO_EVIDENCE, route=r)

    if r["strategy"] == "fanout" or r.get("position"):
        # Fan-out is already capped to ~10 (round-robin by book, no extra model
        # call), and positional fetch is page-ordered; reranking either would add a
        # hop and blow the latency budget, so keep those passages as-is.
        top = passages
    else:
        # Naive is a single-source search: rerank the top 10 down to the best 5.
        top = rerank(q, passages, provider=provider, api_key=api_key, model=model, keep=5)
    text = generate(
        answer_user_prompt(q, top, spoiler_label),
        provider=provider, api_key=api_key, model=model,
        system=ANSWER_SYSTEM, max_tokens=2500,
    )
    return Answer(
        text=text.strip(),
        books_covered=sorted({p["book"] for p in top}),
        passages=top,
        route=r,
    )
