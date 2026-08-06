"""Parse the combined Harry Potter PDF into clean, per-page text.

PyMuPDF gives reliable page-level text and page numbers, which the citations
depend on. We drop the blank separator pages and the table-of-contents pages
here so nothing downstream has to know about them.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import fitz  # PyMuPDF

# A page with fewer than this many characters is a blank separator page.
MIN_PAGE_CHARS = 20
# A page whose heading is CONTENTS is a table-of-contents page, not prose.
_CONTENTS_RE = re.compile(r"^\s*CONTENTS\b", re.IGNORECASE)


@dataclass
class Page:
    page_number: int  # 0-indexed position in the source PDF (stable for citations)
    text: str
    is_contents: bool


def _is_contents_page(page: fitz.Page) -> bool:
    """True if the page's largest heading text says CONTENTS."""
    data = page.get_text("dict")
    for block in data["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if span["size"] >= 18 and _CONTENTS_RE.match(span["text"]):
                    return True
    return False


def parse_pdf(pdf_path: str | Path) -> list[Page]:
    """Return the prose pages of the PDF, dropping blanks and contents pages."""
    doc = fitz.open(str(pdf_path))
    pages: list[Page] = []
    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        if len(text) < MIN_PAGE_CHARS:
            continue  # blank separator page
        if _is_contents_page(page):
            continue  # table of contents
        pages.append(Page(page_number=i, text=text, is_contents=False))
    doc.close()
    return pages


def cache_pages(pages: list[Page], out_path: str | Path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([asdict(p) for p in pages], ensure_ascii=False))


if __name__ == "__main__":
    src = Path(__file__).resolve().parents[3] / "data" / "raw" / "harrypotter.pdf"
    pages = parse_pdf(src)
    print(f"Kept {len(pages)} prose pages (dropped blanks + contents).")
