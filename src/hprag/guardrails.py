"""Input guardrails for the Ask pipeline.

These run before any model call. Scope (Harry-Potter-only) is additionally
enforced by the router and the answer prompt; this is the cheap first gate.
"""
from __future__ import annotations

import re
import time

MAX_QUESTION_CHARS = 300
RATE_LIMIT_N = 8          # questions
RATE_LIMIT_WINDOW = 60    # seconds

# Attempts to extract the copyrighted text verbatim.
_EXTRACTION = re.compile(
    r"\b(verbatim|word[- ]for[- ]word|full text|entire (chapter|book|text|series)|"
    r"reproduce|quote the (whole|entire)|print the (whole|entire|full))\b",
    re.IGNORECASE,
)


class GuardrailError(Exception):
    """Raised with a user-facing message when a check fails."""


def validate_question(question: str, *, has_key: bool) -> str:
    """Check a question before it enters the pipeline. Returns the cleaned text."""
    if not has_key:
        raise GuardrailError("Add your API key to ask.")
    q = (question or "").strip()
    if not q:
        raise GuardrailError("Type a question first.")
    if len(q) > MAX_QUESTION_CHARS:
        raise GuardrailError(
            f"That question is a bit long. Please keep it under {MAX_QUESTION_CHARS} characters."
        )
    if q.count("?") > 1 or "\n" in q.strip():
        raise GuardrailError("Please ask one question at a time.")
    if _EXTRACTION.search(q):
        raise GuardrailError(
            "I can't reproduce the book's text. Try asking what happens or what it means instead."
        )
    return q


def check_rate_limit(timestamps: list[float]) -> None:
    """Mutates `timestamps` (a per-session list). Raises if over the limit."""
    now = time.time()
    timestamps[:] = [t for t in timestamps if now - t < RATE_LIMIT_WINDOW]
    if len(timestamps) >= RATE_LIMIT_N:
        raise GuardrailError(
            f"That's a lot of questions in a row. Please wait a moment "
            f"(up to {RATE_LIMIT_N} per minute)."
        )
    timestamps.append(now)
