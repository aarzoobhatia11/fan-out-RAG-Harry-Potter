"""Chunk the parsed book into parent/child chunks, bounded by chapter.

Design (see README): paragraphs are the atoms — PyMuPDF's "blocks" mode
returns clean paragraphs. We group consecutive paragraphs into ~1400-token
PARENT windows, then slice each parent into ~700-token CHILD chunks with a
one-sentence overlap. Retrieval matches on the precise child; generation is
given the fuller parent. Nothing ever crosses a chapter boundary, so the
citation and spoiler metadata on a chunk is always unambiguous.

Note: the source PDF exposes no scene-break markers (they're whitespace the
extractor drops), so a "scene" here is a coherent multi-paragraph window, not
a detected scene. Paragraph boundaries are real; scene boundaries are not.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import fitz

from .structure import Chapter, detect_structure

CHILD_TOKENS = 700
PARENT_TOKENS = 1400
OVERLAP_SENTENCES = 1
MIN_PARAGRAPH_CHARS = 20
DROPCAP_MIN_SIZE = 40.0  # the oversized first letter that opens each chapter

_CHAPTER_LABEL_RE = re.compile(r"^\s*CHAPTER\b", re.IGNORECASE)
_SENTENCE_RE = re.compile(r"(?<=[.!?”\"'])\s+(?=[A-Z“\"'])")


@dataclass
class Chunk:
    chunk_id: str          # e.g. "b1c1-p0" (parent) or "b1c1-p0-0" (child)
    parent_id: str
    is_parent: bool
    book: int
    chapter_in_book: int
    global_chapter_idx: int
    chapter_title: str
    start_page: int
    text: str
    n_tokens: int
    characters_present: list[str] = field(default_factory=list)  # filled by enrich.py


def est_tokens(text: str) -> int:
    """Cheap token estimate — good enough for sizing (avoids a tokenizer dep)."""
    return int(len(text.split()) * 1.3)


def _clean(text: str) -> str:
    """Join hard-wrapped lines into flowing prose and normalize whitespace."""
    text = re.sub(r"\s*\n\s*", " ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _dropcap_letter(page: fitz.Page) -> str:
    """The chapter's drop-cap letter — the one span rendered at >= 40pt."""
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                t = span["text"].strip()
                if span["size"] >= DROPCAP_MIN_SIZE and t and t[0].isalpha():
                    return t[0]
    return ""


def _strip_heading_lines(raw: str, title_upper: str) -> str:
    """Drop the 'CHAPTER N' label, the title line, and a lone drop-cap letter."""
    kept: list[str] = []
    for ln in (l.strip() for l in raw.split("\n")):
        if not ln:
            continue
        if _CHAPTER_LABEL_RE.match(ln):
            continue
        if ln.upper() == title_upper or (ln.isupper() and len(ln) > 3):
            continue  # the title line, wherever it lands
        if len(ln) == 1 and ln.isalpha():
            continue  # the lone drop-cap letter (captured separately via spans)
        kept.append(ln)
    return " ".join(kept)


def _paragraphs_for_chapter(doc: fitz.Document, ch: Chapter) -> list[tuple[int, str]]:
    """Return (page_number, paragraph_text) for a chapter, cleaning the heading.

    The drop-cap letter is read from the font spans (reliable) and prepended to
    the first prose paragraph; heading lines are stripped at the line level on
    the start page, independent of how blocks happen to be ordered.
    """
    dropcap = _dropcap_letter(doc[ch.start_page])
    title_upper = ch.chapter_title.upper()
    paras: list[tuple[int, str]] = []
    for pno in range(ch.start_page, ch.end_page):
        for b in sorted(doc[pno].get_text("blocks"), key=lambda x: x[1]):  # by y
            raw = b[4]
            para = _clean(_strip_heading_lines(raw, title_upper)
                          if pno == ch.start_page else raw)
            if len(para) >= MIN_PARAGRAPH_CHARS:
                paras.append((pno, para))
    if dropcap and paras:
        pno, first = paras[0]
        paras[0] = (pno, dropcap + first)
    return paras


def _split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_RE.split(text) if s.strip()]


def _pack(paras: list[tuple[int, str]], limit: int) -> list[list[tuple[int, str]]]:
    """Greedily group paragraphs into windows under `limit` tokens."""
    windows, cur, cur_tok = [], [], 0
    for pno, para in paras:
        ptok = est_tokens(para)
        if cur and cur_tok + ptok > limit:
            windows.append(cur)
            cur, cur_tok = [], 0
        cur.append((pno, para))
        cur_tok += ptok
    if cur:
        windows.append(cur)
    return windows


def chunk_chapter(doc: fitz.Document, ch: Chapter) -> list[Chunk]:
    paras = _paragraphs_for_chapter(doc, ch)
    if not paras:
        return []
    out: list[Chunk] = []
    base = f"b{ch.book}c{ch.chapter_in_book}"
    for pi, parent_paras in enumerate(_pack(paras, PARENT_TOKENS)):
        parent_id = f"{base}-p{pi}"
        parent_text = " ".join(p for _, p in parent_paras)
        parent_page = parent_paras[0][0]
        out.append(Chunk(parent_id, parent_id, True, ch.book, ch.chapter_in_book,
                         ch.global_chapter_idx, ch.chapter_title, parent_page,
                         parent_text, est_tokens(parent_text)))
        # children within this parent, with one-sentence overlap
        prev_tail = ""
        for ci, child_paras in enumerate(_pack(parent_paras, CHILD_TOKENS)):
            child_text = " ".join(p for _, p in child_paras)
            if prev_tail:
                child_text = prev_tail + " " + child_text
            child_page = child_paras[0][0]
            out.append(Chunk(f"{parent_id}-{ci}", parent_id, False, ch.book,
                             ch.chapter_in_book, ch.global_chapter_idx,
                             ch.chapter_title, child_page, child_text,
                             est_tokens(child_text)))
            sents = _split_sentences(child_text)
            prev_tail = " ".join(sents[-OVERLAP_SENTENCES:]) if sents else ""
    return out


def chunk_book(pdf_path: str) -> list[Chunk]:
    doc = fitz.open(pdf_path)
    chapters = detect_structure(pdf_path)
    chunks: list[Chunk] = []
    for ch in chapters:
        chunks.extend(chunk_chapter(doc, ch))
    doc.close()
    return chunks


if __name__ == "__main__":
    from pathlib import Path

    src = str(Path(__file__).resolve().parents[3] / "data" / "raw" / "harrypotter.pdf")
    chunks = chunk_book(src)
    parents = [c for c in chunks if c.is_parent]
    children = [c for c in chunks if not c.is_parent]
    tok = [c.n_tokens for c in children]
    print(f"{len(parents)} parents, {len(children)} children")
    print(f"child tokens — min {min(tok)}, median {sorted(tok)[len(tok)//2]}, max {max(tok)}")
    print("\n--- sample child chunk (Book 1, Ch 1) ---")
    first = next(c for c in children if c.book == 1 and c.chapter_in_book == 1)
    print(f"id={first.chunk_id}  parent={first.parent_id}  page={first.start_page}  ~{first.n_tokens} tok")
    print(first.text[:400], "...")
