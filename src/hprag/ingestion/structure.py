"""Detect book and chapter boundaries in the combined PDF.

The seven books are concatenated into one file. Each book begins with a
CONTENTS page; each chapter begins with a page carrying a large drop-cap
letter, a small "CHAPTER N" label, and a mid-size title. We key on the
drop-cap + the word CHAPTER together, which is unambiguous, and read the
title from the mid-size span.

Every chapter gets a `global_chapter_idx` (1..N across the whole series) so
spoiler-safety is a single integer comparison downstream.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import fitz

DROPCAP_MIN_SIZE = 40.0     # the oversized first letter of a chapter's body
TITLE_MIN, TITLE_MAX = 18.0, 30.0
LABEL_MAX_SIZE = 12.0       # "CHAPTER N" heading label (~10.8pt); body prose is ~14.4pt
CONTENTS_MIN_SIZE = 18.0
_CHAPTER_LABEL_RE = re.compile(r"\bCHAPTER\b", re.IGNORECASE)
_CONTENTS_RE = re.compile(r"^\s*CONTENTS\b", re.IGNORECASE)


@dataclass
class Chapter:
    global_chapter_idx: int
    book: int
    chapter_in_book: int
    chapter_title: str
    start_page: int
    end_page: int  # exclusive; filled in a second pass


def _page_spans(page: fitz.Page):
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if span["text"].strip():
                    yield span


def _classify_page(page: fitz.Page) -> tuple[str, str]:
    """Return (kind, title). kind is 'chapter', 'contents', or 'body'."""
    has_dropcap = False
    has_chapter_label = False
    title_parts: list[str] = []
    is_contents = False
    for span in _page_spans(page):
        size, text = span["size"], span["text"].strip()
        if size >= CONTENTS_MIN_SIZE and _CONTENTS_RE.match(text):
            is_contents = True
        if size >= DROPCAP_MIN_SIZE:
            has_dropcap = True
        # The "CHAPTER N" label is a small heading, distinct from body prose
        # (~14.4pt) that happens to contain the word "chapter".
        if _CHAPTER_LABEL_RE.search(text) and size <= LABEL_MAX_SIZE:
            has_chapter_label = True
        if TITLE_MIN <= size <= TITLE_MAX:
            title_parts.append(text)
    if is_contents:
        return "contents", ""
    # The label + a title is the reliable signal; the drop-cap is decorative
    # and absent on a few chapters, so it only reinforces, never gates.
    if has_chapter_label and title_parts:
        title = " ".join(title_parts).strip()
        return "chapter", title
    return "body", ""


def detect_structure(pdf_path: str) -> list[Chapter]:
    doc = fitz.open(pdf_path)
    chapters: list[Chapter] = []
    book = 0
    chapter_in_book = 0
    seen_first_contents = False

    for i, page in enumerate(doc):
        kind, title = _classify_page(page)
        if kind == "contents":
            # The first CONTENTS is the master table listing all books, so it
            # doesn't open a book. Every CONTENTS after it starts a new book.
            if not seen_first_contents:
                seen_first_contents = True
                continue
            book += 1
            chapter_in_book = 0
        elif kind == "chapter":
            chapter_in_book += 1
            chapters.append(
                Chapter(
                    global_chapter_idx=len(chapters) + 1,
                    book=max(book, 1),
                    chapter_in_book=chapter_in_book,
                    chapter_title=title,
                    start_page=i,
                    end_page=-1,
                )
            )
    doc.close()

    # Fill end_page: a chapter runs until the next chapter's start page.
    for a, b in zip(chapters, chapters[1:]):
        a.end_page = b.start_page
    if chapters:
        chapters[-1].end_page = fitz.open(pdf_path).page_count
    return chapters


if __name__ == "__main__":
    from pathlib import Path

    src = str(Path(__file__).resolve().parents[3] / "data" / "raw" / "harrypotter.pdf")
    chapters = detect_structure(src)
    by_book: dict[int, list[Chapter]] = {}
    for c in chapters:
        by_book.setdefault(c.book, []).append(c)
    print(f"Detected {len(chapters)} chapters across {len(by_book)} books.\n")
    for book, chs in sorted(by_book.items()):
        print(f"── Book {book}: {len(chs)} chapters")
        for c in chs:
            print(f"   {c.global_chapter_idx:>3}  ch{c.chapter_in_book:>2}  p{c.start_page:<5} {c.chapter_title.title()}")
