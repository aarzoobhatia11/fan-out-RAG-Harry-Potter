# The Marauder's Index - RAG over the Harry Potter series

Ask analytical, cross-book questions about the Harry Potter series and get
**paraphrased, cited, spoiler-safe** answers. Built to show *retrieval judgment*:
the system routes each question to the right strategy instead of forcing one
pipeline on every query.

> **Bring your own copy of the text.** The books are copyrighted, so the source
> PDF is **not** included and is gitignored. Clone the repo, drop your own copy
> at `data/raw/harrypotter.pdf`, and ingest it. The app returns paraphrased,
> cited answers, never long verbatim passages.

## What it does

- **Ask** - a question in, a cited answer out, spoiler-safe up to wherever you've read.
- **How this works** - an in-app walkthrough of the pipeline (the prompts themselves live in [src/hprag/prompts.py](src/hprag/prompts.py)).

Every step in the two stages below was a deliberate design choice, weighed on three parameters: **latency, cost, and accuracy**. The metric that drove each step is tagged in italics.

## Indexing

*Offline, runs once.* The flow is: PDF (3,623 pages) -> Parse with PyMuPDF (7 books, 198 chapters) -> Parent-child chunks + metadata -> Embed with Gemini (768-dim) + context header -> Supabase (vectors + keywords).

**Parent-child chunking with metadata.** Small *child* passages are used for precise search, and larger *parent* scenes give the model context, and neither is ever cut across a chapter. Every chunk also carries **metadata** (its book, chapter, page, and which characters appear in it) that powers filtering, spoiler-safety, and citations. Each is embedded with a *Book / Chapter / Title* header so even a vague line stays findable.

## Retrieval

*Online.* Every question runs through these five steps before you see an answer.

1. **Router** *(latency, cost)* - A single LLM call routes each query: it picks the **retrieval strategy** (naive vs fan-out) **and** the **search type** (keyword / semantic / hybrid), scopes it to the right books, and rejects anything off-topic. One call keeps routing cheap and fast.
2. **Naive vs fan-out** *(accuracy, latency)* - **Naive** is a single top-k search when the answer lives in one place. **Fan-out** fires one search per book in parallel, so an answer spread across the series isn't drowned out by the loudest book.
3. **Hybrid search** *(accuracy)* - A **keyword** pass (exact names and spells) and a **semantic** pass (themes and ideas) run together, fused by rank with Reciprocal Rank Fusion. Hybrid is the default when the router is unsure and the **graceful fallback** when a search returns empty, so recall never drops to zero.
4. **Rerank, LLM-based** *(accuracy, latency)* - An LLM re-scores the candidates and keeps the strongest few, trading a little latency for precision. This runs for naive searches only; fan-out is left intact so per-book coverage survives.
5. **Generate** *(accuracy)* - The answer is grounded in those passages only, with a **[Book name]** citation per claim. Your reading position caps the context, so zero spoilers.

## Stack

- **Parsing/chunking:** PyMuPDF, structure-aware parent/child chunks (chapter-bounded)
- **Embeddings:** Gemini `gemini-embedding-001` (768-dim)
- **Store:** Supabase (pgvector for vectors + Postgres full-text for keywords)
- **Generation:** bring-your-own-key, across Gemini, Claude, or OpenAI
- **App:** Streamlit

## What you need to run it

This repo is **code only** - the book text and all secrets are gitignored, so a clone won't run until you supply four things:

| # | You provide | Why | Where it goes |
|---|---|---|---|
| 1 | **Python 3.9+** | Runs the app and ingestion | - |
| 2 | **Your own `harrypotter.pdf`** | The books are copyrighted, so the source PDF is not in the repo | `data/raw/harrypotter.pdf` (create the folder) |
| 3 | **A Supabase project** | Stores the embedded chunks (pgvector) + keyword index; free tier is fine | `SUPABASE_URL`, `SUPABASE_KEY` in `.env`; run [db/schema.sql](db/schema.sql) once in its SQL editor |
| 4 | **A Gemini API key** | Embeds the book at ingest time and embeds your queries at run time | `GEMINI_API_KEY` in `.env` |

For **answer generation** you don't need a key in `.env` - the app is bring-your-own-key. Paste a **Gemini, Claude, or OpenAI** key into the app when it loads; it stays in your session and is never stored.

## Setup

```bash
make install                       # venv + dependencies

cp .env.example .env               # then fill in:
#   GEMINI_API_KEY   (for embeddings)
#   SUPABASE_URL, SUPABASE_KEY

# Apply the database schema (db/schema.sql) in the Supabase SQL editor.

cp /path/to/your/harrypotter.pdf data/raw/harrypotter.pdf
make ingest                        # one-time: chunk, embed, load (~a few minutes)

make run                           # http://localhost:8501
```

Q&A generation uses **your own** LLM key, entered in the app; it stays in your
session and is never stored.

## Guardrails

Every question passes a cheap input gate before any model runs, and the retrieval
and generation stages add their own limits. In full:

**Input gate** (in [src/hprag/guardrails.py](src/hprag/guardrails.py), runs before any model call)

- **API key required** - no key in the session, no query.
- **Non-empty** - blank questions are rejected.
- **Length cap** - a question must be under 300 characters.
- **One question at a time** - at most one `?` and no line breaks, so multi-part prompts can't smuggle in extra instructions.
- **Extraction block** - phrases like *verbatim*, *word for word*, *full text*, *reproduce*, or *print the whole chapter/book* are refused, so the app can't be turned into a way to dump the copyrighted text.
- **Rate limit** - 8 questions per minute per session.

**Retrieval and generation**

- **Scope** - the router flags anything outside the Harry Potter universe, and it is refused before any retrieval happens.
- **Spoiler ceiling** - retrieval is filtered in the database to chunks at or before the reader's current position, so nothing from a later book can surface in an answer.
- **Grounding** - answers use only the retrieved passages; when they don't contain the answer, the model says what the subject *is* shown doing rather than inventing facts.
- **No verbatim** - answers are paraphrased and never reproduce more than a short phrase (about 10 words).
- **Citations** - exactly one `[Book name]` per claim, taken from the passage's real source book, never invented.

**Reliability**

- **Transient-error retries** - generation retries automatically on transient API errors instead of failing the request.

## Project layout

```
src/hprag/
  ingestion/                offline pipeline, run once by `make ingest`
    parse.py                PDF -> page text (PyMuPDF, drop-cap detection)
    structure.py            detect the 7 books and 198 chapters
    chunk.py                parent/child chunking, never crossing a chapter
    enrich.py               tag each chunk with the characters it mentions
    embed_and_load.py       embed chunks (Gemini) and load them into Supabase
  retrieval/                online, runs per question
    router.py               the one-call LLM router (strategy + search type + books)
    search.py               hybrid dense+keyword search with RRF and the spoiler ceiling
    retrieve.py             dispatch: naive / fan-out / positional
    rerank.py               LLM reranker (naive only)
  llm.py                    Gemini embedding client
  generation.py             bring-your-own-key generation across Gemini/Claude/OpenAI
  prompts.py                the three prompts: router, answer, rerank
  guardrails.py             input validation + per-session rate limit
  pipeline.py               ties it together: guardrails -> route -> retrieve -> rerank -> generate
  config.py                 settings (API keys, model names) via pydantic-settings
app/streamlit_app.py        the two-tab UI: Ask and How this works
db/schema.sql               pgvector tables + match_chunks / keyword_chunks functions
requirements.txt            pinned Python dependencies
```
