# The Marauder's Index — RAG over the Harry Potter series

Ask analytical, cross-book questions about the Harry Potter series and get
**paraphrased, cited, spoiler-safe** answers. Built to show *retrieval judgment*:
the system routes each question to the right strategy instead of forcing one
pipeline on every query.

> **Bring your own copy of the text.** The books are copyrighted, so the source
> PDF is **not** included and is gitignored. Clone the repo, drop your own copy
> at `data/raw/harrypotter.pdf`, and ingest it. The app returns paraphrased,
> cited answers — never long verbatim passages.

## What it does

- **Ask** — a question in, a cited answer out, spoiler-safe up to wherever you've read.
- **How this works** — an in-app walkthrough of the indexing and retrieval pipeline (the prompts themselves live in [src/hprag/prompts.py](src/hprag/prompts.py)).

## How retrieval works

A lightweight **router** (one LLM call) reads each question and picks two things: the **retrieval strategy** and the **search type**.

| Question shape | Strategy |
|---|---|
| A fact that lives in one place ("what are Horcruxes") | **naive** — a single top-k search |
| Spread across the series ("how does Snape change 1→7", "which books mention the Mirror of Erised") | **fan-out** — one search per book, in parallel, so no single book drowns out the rest |
| The end or opening of one specific book | **positional** — metadata fetch in page order (vector search is blind to position) |

The **search type** is `keyword` (exact names and spells), `semantic` (themes and ideas), or `hybrid` — vector + keyword fused with Reciprocal Rank Fusion. Hybrid is the default when the router is unsure and the graceful fallback when a search returns empty, so recall never drops to zero. An **LLM reranker** then keeps the strongest passages (naive only), and generation is **grounded, cited, and paraphrase-only**.

## Stack

- **Parsing/chunking:** PyMuPDF, structure-aware parent/child chunks (chapter-bounded)
- **Embeddings:** Gemini `gemini-embedding-001` (768-dim)
- **Store:** Supabase (pgvector + Postgres full-text)
- **Generation:** bring-your-own-key — Gemini, Claude, or OpenAI

## What you need to run it

This repo is **code only** — the book text and all secrets are gitignored, so a clone won't run until you supply four things:

| # | You provide | Why | Where it goes |
|---|---|---|---|
| 1 | **Python 3.9+** | Runs the app and ingestion | — |
| 2 | **Your own `harrypotter.pdf`** | The books are copyrighted, so the source PDF is not in the repo | `data/raw/harrypotter.pdf` (create the folder) |
| 3 | **A Supabase project** | Stores the embedded chunks (pgvector) + keyword index; free tier is fine | `SUPABASE_URL`, `SUPABASE_KEY` in `.env`; run [db/schema.sql](db/schema.sql) once in its SQL editor |
| 4 | **A Gemini API key** | Embeds the book at ingest time and embeds your queries at run time | `GEMINI_API_KEY` in `.env` |

For **answer generation** you don't need a key in `.env` — the app is bring-your-own-key. Paste a **Gemini, Claude, or OpenAI** key into the app when it loads; it stays in your session and is never stored.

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

Q&A generation uses **your own** LLM key, entered in the app — it stays in your
session and is never stored.

## Guardrails

Harry-Potter-scope only (injection-resistant) · answers grounded in retrieved
passages (refuses when unsupported) · ≤10-word verbatim cap · database-enforced
spoiler ceiling · one question at a time · input length cap · per-session rate
limit · transient-error retries.

## Project layout

```
src/hprag/
  ingestion/   parse · structure · chunk · enrich · embed_and_load
  retrieval/   search (hybrid+RRF) · router · retrieve (dispatch) · rerank
  generation.py · pipeline.py · prompts.py · guardrails.py · config.py
app/streamlit_app.py     the two-tab UI
db/schema.sql            pgvector + tables + search functions
```
