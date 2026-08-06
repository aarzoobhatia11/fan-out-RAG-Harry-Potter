"""Provider-agnostic text generation for bring-your-own-key.

The retrieval and prompt code never imports an SDK directly — it calls
`generate()` with whatever provider + key the user supplied in the app. Keys
are passed per-call and never stored here.
"""
from __future__ import annotations

import json
import re
import time

_TRANSIENT = ("503", "500", "502", "429", "UNAVAILABLE", "overloaded", "high demand")

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5",
    "gemini": "gemini-flash-lite-latest",  # fast, no thinking; good with the analytical prompt
    "openai": "gpt-4o-mini",
}


def generate(
    prompt: str,
    *,
    provider: str,
    api_key: str,
    model: str | None = None,
    system: str | None = None,
    max_tokens: int = 1500,
) -> str:
    """Return the model's text response. Routes to the chosen provider's SDK.

    Retries transient provider errors (overload / rate-limit) with backoff.
    """
    model = model or DEFAULT_MODELS[provider]
    fn = {"anthropic": _anthropic, "gemini": _gemini, "openai": _openai}.get(provider)
    if fn is None:
        raise ValueError(f"Unknown provider: {provider}")
    backoff = 2
    for attempt in range(4):
        try:
            return fn(prompt, api_key, model, system, max_tokens)
        except Exception as e:
            transient = any(t in str(e) for t in _TRANSIENT)
            if not transient or attempt == 3:
                raise
            time.sleep(backoff)
            backoff *= 2


def generate_json(prompt: str, **kw):
    """Generate and parse a JSON object/array, tolerating markdown fences."""
    raw = generate(prompt, **kw)
    m = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    if m:
        raw = m.group(1)
    raw = raw.strip()
    start = min((i for i in (raw.find("{"), raw.find("[")) if i != -1), default=0)
    return json.loads(raw[start:])


def _anthropic(prompt, api_key, model, system, max_tokens):
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=model, max_tokens=max_tokens,
        system=system or "", messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in resp.content if b.type == "text")


def _gemini(prompt, api_key, model, system, max_tokens):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=model, contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system, max_output_tokens=max_tokens
        ),
    )
    return resp.text or ""


def _openai(prompt, api_key, model, system, max_tokens):
    import openai

    client = openai.OpenAI(api_key=api_key)
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    resp = client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens
    )
    return resp.choices[0].message.content or ""
