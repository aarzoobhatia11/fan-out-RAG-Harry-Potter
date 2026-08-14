"""The Marauder's Index - Streamlit UI.

Two views: Ask (cited answers over the books) and How this works. Generation is
bring-your-own-key; the key lives only in this session and is never stored.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor, TimeoutError as _Timeout
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hprag.guardrails import GuardrailError, check_rate_limit, validate_question  # noqa: E402
from hprag.pipeline import answer_question  # noqa: E402
from hprag.config import settings  # noqa: E402
from supabase import create_client  # noqa: E402

_fb = create_client(settings.supabase_url, settings.supabase_key)


def log_feedback(question, answer, rating, route_type, books, comment=None, label=None):
    """Store a thumbs up/down (+ optional label & comment). Never break the app."""
    try:
        _fb.table("feedback").insert({
            "question": question, "answer": answer, "rating": rating,
            "route_type": route_type, "books": books,
            "comment": comment, "label": label,
        }).execute()
    except Exception:
        pass

PROVIDERS = {"Gemini": "gemini", "Claude": "anthropic", "OpenAI": "openai"}
BOOKS = [
    "Sorcerer's Stone", "Chamber of Secrets", "Prisoner of Azkaban",
    "Goblet of Fire", "Order of the Phoenix", "Half-Blood Prince", "Deathly Hallows",
]
# Global chapter index at the end of each book (cumulative), for spoiler-safety.
BOOK_END_IDX = [17, 35, 57, 94, 132, 162, 198]
# Wall-clock budget for a whole answer (router + retrieval + rerank + generation).
# Generous enough for a slow fan-out answer during API congestion; still catches hangs.
ANSWER_TIMEOUT = 90

st.set_page_config(page_title="The Marauder's Index", page_icon="🪄", layout="centered",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
  :root { --gold:#b0842f; }
  .stApp { background:#f4efe3; }
  /* Remove Streamlit's top chrome entirely (no white bar, no reserved top gap). */
  header[data-testid="stHeader"] { display:none; }
  #MainMenu, footer { visibility:hidden; }
  /* Left nav is a permanent, always-visible menu. Force it open so a stored
     "collapsed" state from a previous session can never hide it. */
  section[data-testid="stSidebar"] { transform:none !important; visibility:visible !important;
        margin-left:0 !important; min-width:15.5rem !important; width:15.5rem !important; }
  [data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapsedControl"],
  [data-testid="collapsedControl"] { display:none !important; }
  .block-container { max-width: 760px; padding-top: 0.6rem; padding-bottom: 4rem; }
  h1, h2, h3 { font-family: 'Iowan Old Style', Palatino, Georgia, serif !important; }
  h1 { font-size: 2rem !important; letter-spacing: -0.01em; margin-bottom: 0.2rem; }
  .g { color: var(--gold); }
  /* Top brand bar (main area) */
  .topbar { display:flex; justify-content:space-between; align-items:baseline; gap:16px;
            padding-bottom:8px; margin-bottom:18px; border-bottom:1px solid #e2d8c0; }
  .topbar .brand { font-family:'Iowan Old Style', Palatino, Georgia, serif; font-size:1.3rem;
                   color:#3d3a2f; letter-spacing:.2px; }
  .topbar .brand b { color:var(--gold); font-weight:600; }
  .topbar .tag { font-size:0.68rem; letter-spacing:2.5px; text-transform:uppercase;
                 color:#a58f60; white-space:nowrap; }
  /* Sidebar: warm parchment instead of the default grey */
  section[data-testid="stSidebar"] { background:#ece2cc; }
  section[data-testid="stSidebar"] > div { background:#ece2cc; border-right:1px solid #ddd0b2; }
  section[data-testid="stSidebar"] .block-container { padding-top:2.6rem; }
  .side-h { font-size:0.68rem; letter-spacing:2.5px; text-transform:uppercase;
            color:#a58f60; margin:0 0 10px 4px; }
  .side-foot { margin-top:10px; padding-top:12px; border-top:1px solid #ddd0b2;
               font-family:'Iowan Old Style', Palatino, Georgia, serif; font-style:italic;
               font-size:0.82rem; color:#9a8552; line-height:1.45; text-wrap:balance; }
  /* Sidebar nav: full-width items so both shaded pills are the same length */
  section[data-testid="stSidebar"] [role="radiogroup"] { gap:3px; }
  section[data-testid="stSidebar"] [role="radiogroup"] > label { display:flex; align-items:center;
        width:100%; padding:9px 13px; border-radius:9px;
        font-size:1rem; color:#57544a; transition:background .12s; cursor:pointer; }
  section[data-testid="stSidebar"] [role="radiogroup"] > label:hover { background:#e3d8be; }
  section[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
        background:#f3ead2; border:1px solid #dcc99a; color:#3d3a2f; font-weight:600; }
  /* Themed key-status pill (replaces the jarring green/yellow default alerts) */
  .key-pill { font-size:0.85rem; font-weight:600; padding:7px 12px; border-radius:9px; margin:2px 0 9px; }
  .key-pill.on { background:#dce9e2; color:#2f6d5f; border:1px solid #c2d8cc; }
  .key-pill.off { background:#f3e6cf; color:#9a7526; border:1px solid #e4d1a6; }
  /* Themed callout (replaces the blue info box) */
  .callout { background:#f6efdc; border:1px solid #e4d6b4; border-left:3px solid #b0842f;
             border-radius:10px; padding:12px 15px; font-size:0.93rem; color:#5b563f;
             line-height:1.55; margin:8px 0; }
  .callout b { color:#8a6620; }
  .callout a { color:#8a6620; }
  .cite { font-family: ui-monospace, monospace; font-size: 0.8em; color:#8a6620;
          background:#f0e6cd; padding:1px 5px; border-radius:4px; }
  .bchip { display:inline-block; font-size:0.85em; padding:4px 10px; border-radius:999px;
           border:1px solid #ddd3bd; color:#8f8b78; margin:2px; }
  .bchip.hit { background:#dcece7; color:#2f7d73; border-color:transparent; font-weight:600; }
  .src { border:1px solid #ddd3bd; border-radius:10px; padding:11px 14px; margin-bottom:9px; background:#fbf8f1; }
  .src-h { font-family:ui-monospace,monospace; font-size:0.78em; color:#8a6620; letter-spacing:.3px; margin-bottom:5px; }
  .src-t { font-size:0.9em; color:#57564a; line-height:1.5; }
  .stButton>button { background:#b0842f; color:#fff; border:none; border-radius:9px; font-weight:600; }
  .stButton>button:hover { background:#8a6620; color:#fff; }
  /* How-it-works page */
  .how-sec { display:flex; align-items:center; gap:11px; margin:34px 0 14px; }
  .how-sec .n { flex:none; width:30px; height:30px; border-radius:50%; background:#b0842f;
                color:#fff; font-weight:700; font-size:0.95rem; display:flex;
                align-items:center; justify-content:center; }
  .how-sec .t { font-family:'Iowan Old Style', Palatino, Georgia, serif; font-size:1.35rem;
                font-weight:600; color:#3d3a2f; line-height:1.25; }
  .how-sec .t small { display:block; font-family:inherit; font-size:0.8rem; font-weight:400;
                      color:#9a9583; letter-spacing:.2px; }
  .how-lead { font-size:0.96rem; color:#57564a; line-height:1.65; margin:2px 0 6px; }
  .how-lead b { color:#8a6620; }
  .how-step { display:flex; gap:15px; align-items:flex-start; padding:15px 17px; margin-bottom:11px;
              background:#fbf8f1; border:1px solid #ddd3bd; border-radius:13px; }
  .how-step .k { flex:none; width:27px; height:27px; border-radius:50%; background:#f0e6cd;
                 color:#8a6620; font-weight:700; font-size:0.85rem; display:flex;
                 align-items:center; justify-content:center; margin-top:1px; }
  .how-step .h { font-weight:700; color:#3d3a2f; font-size:1.02rem; margin-bottom:5px; }
  .how-step .d { font-size:0.93rem; color:#615f52; line-height:1.6; }
  .how-step .d b { color:#8a6620; font-weight:600; }
</style>
""", unsafe_allow_html=True)

ss = st.session_state
# Local-testing convenience: HPRAG_PREFILL=true in .env pre-loads the owner's
# Gemini key so you don't paste it every run. Never set it in the deployed app.
_prefill = settings.gemini_api_key if settings.hprag_prefill else ""
ss.setdefault("api_key", _prefill)
ss.setdefault("provider", "Gemini")
ss.setdefault("model", "")
ss.setdefault("rate_ts", [])
ss.setdefault("view", "Ask")


@st.dialog("Add your API key")
def key_dialog():
    st.write("Answers run on your own LLM key. It stays in this session and is "
             "never stored or logged. Pick a provider and paste a key to start.")
    provider = st.selectbox("Provider", list(PROVIDERS), index=list(PROVIDERS).index(ss.provider))
    key = st.text_input("API key", type="password", value=ss.api_key)
    model = st.text_input("Model (optional)", value=ss.model,
                          placeholder="blank = provider default (e.g. gemini-2.5-pro, claude-opus-4-8, gpt-4o)")
    st.caption("A stronger model gives noticeably better answers; the retrieval is the same.")
    if st.button("Save key"):
        ss.provider, ss.api_key, ss.model = provider, key.strip(), model.strip()
        st.rerun()


# ---- Sidebar: nav + key + flourish ----
with st.sidebar:
    st.markdown('<div class="side-h">Explore</div>', unsafe_allow_html=True)
    ss.view = st.radio("Menu", ["Ask", "How this works"], label_visibility="collapsed")
    st.write("")
    if ss.api_key:
        st.markdown(f'<div class="key-pill on">🔑 Key set · {ss.provider}</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="key-pill off">🔑 No key added yet</div>',
                    unsafe_allow_html=True)
    if st.button("Add / change key"):
        key_dialog()
    st.markdown('<div class="side-foot">"I solemnly swear that I am up to no good."</div>',
                unsafe_allow_html=True)


# ============ ASK ============
def render_ask():
    st.markdown('<h1>Ask across the <span class="g">Harry Potter</span> series</h1>',
                unsafe_allow_html=True)
    st.caption("Analytical, cross-book questions, answered only up to where you've read, "
               "with the source passages viewable behind every answer.")

    question = st.text_input("Your question", value="How does Snape's portrayal change "
                             "from book 1 to book 7?", max_chars=300, label_visibility="collapsed")
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    with c1:
        pos = st.selectbox("I've read up to", ["Finished all 7 books"] +
                           [f"End of {b}" for b in BOOKS[:-1]])
    with c2:
        ask = st.button("Ask", use_container_width=True)

    max_chapter = 999 if pos.startswith("Finished") else BOOK_END_IDX[BOOKS.index(pos[7:])]
    spoiler_label = "the whole series" if pos.startswith("Finished") else pos.lower()

    if ask:
        if not ss.api_key:
            st.error("Add your API key to ask - opening the key box.")
            key_dialog()
            return
        try:
            validate_question(question, has_key=bool(ss.api_key))
            check_rate_limit(ss.rate_ts)
        except GuardrailError as e:
            st.warning(str(e))
            return
        with st.spinner("Searching the books…"):
            try:
                with ThreadPoolExecutor(max_workers=1) as _ex:
                    ans = _ex.submit(
                        answer_question, question, provider=PROVIDERS[ss.provider],
                        api_key=ss.api_key, model=ss.model or None,
                        max_chapter=max_chapter, spoiler_label=spoiler_label,
                    ).result(timeout=ANSWER_TIMEOUT)
            except _Timeout:
                st.error("This is taking longer than usual. Please try again, or pick a faster model.")
                return
            except Exception as e:
                msg = str(e)
                if "API key" in msg or "authentication" in msg.lower() or "401" in msg:
                    st.error("That API key was rejected. Check the key and provider and try again.")
                else:
                    st.error("Something went wrong reaching the model. Please try again in a moment.")
                return
        # Persist so a thumbs-click (which reruns the app) doesn't wipe the answer.
        ss.last = {
            "q": question, "text": ans.text, "books": ans.books_covered,
            "refused": ans.refused, "route": ans.route.get("strategy"),
            "sources": [
                {"book": p["book"], "chapter_in_book": p["chapter_in_book"],
                 "chapter_title": p["chapter_title"], "start_page": p["start_page"],
                 "text": p.get("text", "")}
                for p in ans.passages
            ],
        }
        ss.pop("fb", None)

    last = ss.get("last")
    if not last:
        return

    st.markdown("### Answer")
    st.write(last["text"])
    if last["books"] and not last["refused"]:
        chips = "".join(
            f'<span class="bchip{" hit" if (i + 1) in last["books"] else ""}">'
            f'{"✓ " if (i + 1) in last["books"] else ""}{b}</span>'
            for i, b in enumerate(BOOKS)
        )
        st.markdown("**Books the evidence came from**",
                    help="Which books the cited passages used to generate the answer came from.")
        st.markdown(chips, unsafe_allow_html=True)

    sources = last.get("sources") or []
    if sources and not last["refused"]:
        with st.expander(f"📄 View sources ({len(sources)} passages)"):
            st.caption("The exact passages this answer was grounded in. Verify any claim against the text.")
            cards = ""
            for s in sources:
                head = (f"{BOOKS[s['book'] - 1]} · Ch {s['chapter_in_book']}: "
                        f"{s['chapter_title'].title()} · p.{s['start_page']}")
                snippet = " ".join((s.get("text") or "").split())[:340]
                snippet += "…" if len(snippet) == 340 else ""
                cards += f'<div class="src"><div class="src-h">{head}</div><div class="src-t">{snippet}</div></div>'
            st.markdown(cards, unsafe_allow_html=True)

    st.write("")
    if ss.get("fb"):
        st.caption("Thanks for the feedback 🙌")
    else:
        st.caption("Was this answer helpful?")
        fb = st.feedback("thumbs", key="fb_widget")
        if fb == 1:
            # thumbs up → log immediately
            log_feedback(last["q"], last["text"], 1, last["route"], last["books"])
            ss.fb = 1
            st.rerun()
        elif fb == 0:
            # thumbs down → collect a label + optional note before saving
            with st.form("fb_down", border=False):
                label = st.selectbox("What was wrong?", [
                    "Wrong answer", "Incomplete / missing books",
                    "Wrong citation", "Off-topic or refused wrongly", "Other",
                ])
                comment = st.text_area("Tell us more (optional)", placeholder="What did you expect?")
                if st.form_submit_button("Submit feedback"):
                    log_feedback(last["q"], last["text"], -1, last["route"],
                                 last["books"], comment=comment or None, label=label)
                    ss.fb = -1
                    st.rerun()


# ============ HOW IT WORKS ============
_INDEX_DOT = '''digraph { rankdir=LR; bgcolor="transparent";
  node [shape=box style="rounded,filled" fillcolor="#fbf8f1" color="#ddd3bd" fontname="Helvetica" fontsize=11 margin=0.18];
  edge [color="#b0842f" arrowsize=0.7];
  a [label="PDF\\n3,623 pages"]; b [label="Parse (PyMuPDF)\\n7 books, 198 chapters"];
  c [label="Parent-child chunks\\n+ metadata"]; d [label="Embed (Gemini 768-d)\\n+ context header"];
  e [label="Supabase\\nvectors + keywords"];
  a -> b -> c -> d -> e; }'''

_STEPS = [
    ("Router",
     "A single LLM call routes each query: it picks the <b>retrieval strategy</b> (naive vs fan-out) "
     "<b>and</b> the <b>search type</b> (keyword / semantic / hybrid), scopes it to the right books, "
     "and rejects anything off-topic. One call keeps routing cheap and fast."),
    ("Retrieval",
     "Following the router's plan, the system searches Supabase and pulls the top candidate chunks. "
     "<b>Naive</b> runs one search and keeps the top 10; <b>fan-out</b> runs one search per book and "
     "keeps 3 from each, so an answer spread across the series isn't drowned out by the loudest book. "
     "Each search is <b>keyword</b> (exact names and spells), <b>semantic</b> (themes and ideas), or "
     "<b>hybrid</b> (both, fused by rank). Hybrid is the default when the router is unsure and the "
     "<b>graceful fallback</b> when a search returns empty, so recall never drops to zero."),
    ("Rerank (LLM-based)",
     "For a naive search, an LLM re-scores the candidates and keeps the strongest <b>5</b>. Fan-out "
     "skips this step to stay fast (two model calls total): it's capped to about <b>10</b> "
     "round-robin across books, so every book stays represented without an extra call."),
    ("Generate",
     "The answer is grounded in those passages only, with a <b>[Book name]</b> citation per claim. "
     "Your reading position caps the context, so zero spoilers."),
]


def _sec(num, title, sub):
    st.markdown(
        f'<div class="how-sec"><div class="n">{num}</div>'
        f'<div class="t">{title}<small>{sub}</small></div></div>',
        unsafe_allow_html=True,
    )


def render_how():
    st.markdown("# How it works")
    st.caption("What happens once, offline, when the books are indexed, and what happens every time you ask.")
    st.markdown(
        '<div class="callout">Every step below is a deliberate design call by the '
        "<b>site's owner</b>, weighed on the same three parameters throughout: "
        "<b>latency, cost, and accuracy</b>.</div>",
        unsafe_allow_html=True,
    )

    _sec("1", "Indexing", "Offline, runs once")
    st.graphviz_chart(_INDEX_DOT, use_container_width=True)
    st.markdown(
        '<p class="how-lead"><b>Parent-child chunking with metadata.</b> Small <i>child</i> passages '
        'are used for precise search, and larger <i>parent</i> scenes give the model context, and '
        'neither is ever cut across a chapter. Every chunk also carries <b>metadata</b> (its book, '
        'chapter, page, and which characters appear in it) that powers filtering, spoiler-safety, and '
        'citations. Each is embedded with a <i>Book / Chapter / Title</i> header so even a vague line '
        'stays findable.</p>',
        unsafe_allow_html=True,
    )

    _sec("2", "Retrieval and generation", "Online, per question")
    st.markdown(
        '<p class="how-lead">Every question runs through these four steps before you see an answer.</p>',
        unsafe_allow_html=True,
    )
    for i, (head, desc) in enumerate(_STEPS, 1):
        st.markdown(
            f'<div class="how-step"><div class="k">{i}</div>'
            f'<div style="flex:1"><div class="h">{head}</div><div class="d">{desc}</div></div></div>',
            unsafe_allow_html=True,
        )

    st.caption("Refer to the [project's GitHub repo](https://github.com/aarzoobhatia11/fan-out-RAG-Harry-Potter) "
               "for the exact prompts used.")
    st.markdown(
        '<div class="callout">👍 / 👎 on every answer: your feedback is stored, and it\'s exactly '
        "how the Q&A improves over time. Please use it.</div>",
        unsafe_allow_html=True,
    )


st.markdown(
    '<div class="topbar">'
    '<span class="brand">🪄 The <b>Marauder\'s</b> Index</span>'
    '<span class="tag">RAG over the Harry Potter series</span>'
    '</div>',
    unsafe_allow_html=True,
)

if ss.view == "Ask":
    render_ask()
else:
    render_how()
