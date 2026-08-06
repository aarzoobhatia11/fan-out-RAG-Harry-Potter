"""Populate `characters_present` on each chunk via gazetteer matching.

The cast of the series is closed and known, so we detect characters by matching
a curated list of canonical names and their aliases rather than running a
statistical NER model (noisy on invented names) or an LLM pass (costs money on
every re-ingest). This is deterministic, free, and re-runnable.

Aliases are chosen to be distinctive. We deliberately avoid ambiguous tokens:
shared surnames like "Weasley" or "Malfoy" (many characters), and common words
like "Black" or "Potter" that collide with ordinary prose or family members.
When in doubt we under-match — a missed mention is cheaper than a wrong one.
"""
from __future__ import annotations

import difflib
import re

# canonical name -> list of alias strings (matched case-insensitively, whole-word)
GAZETTEER: dict[str, list[str]] = {
    "Harry Potter": ["Harry"],
    "Ron Weasley": ["Ron", "Ronald"],
    "Hermione Granger": ["Hermione", "Granger"],
    "Albus Dumbledore": ["Dumbledore", "Albus"],
    "Severus Snape": ["Snape", "Severus", "Half-Blood Prince"],
    "Lord Voldemort": ["Voldemort", "You-Know-Who", "He-Who-Must-Not-Be-Named",
                        "the Dark Lord", "Tom Riddle", "Tom Marvolo Riddle"],
    "Rubeus Hagrid": ["Hagrid"],
    "Minerva McGonagall": ["McGonagall", "Minerva"],
    "Sirius Black": ["Sirius", "Padfoot"],
    "Remus Lupin": ["Lupin", "Remus", "Moony"],
    "Draco Malfoy": ["Draco"],
    "Neville Longbottom": ["Neville", "Longbottom"],
    "Ginny Weasley": ["Ginny", "Ginevra"],
    "Fred Weasley": ["Fred"],
    "George Weasley": ["George Weasley", "George"],
    "Molly Weasley": ["Mrs. Weasley", "Molly"],
    "Arthur Weasley": ["Mr. Weasley", "Arthur Weasley"],
    "Percy Weasley": ["Percy"],
    "Dobby": ["Dobby"],
    "Dolores Umbridge": ["Umbridge"],
    "Alastor Moody": ["Mad-Eye", "Alastor", "Moody"],
    "Bellatrix Lestrange": ["Bellatrix", "Lestrange"],
    "Lucius Malfoy": ["Lucius"],
    "Cedric Diggory": ["Cedric", "Diggory"],
    "Cho Chang": ["Cho"],
    "Luna Lovegood": ["Luna", "Lovegood"],
    "Peter Pettigrew": ["Pettigrew", "Wormtail", "Scabbers"],
    "James Potter": ["James Potter", "Prongs"],
    "Lily Potter": ["Lily"],
    "Fleur Delacour": ["Fleur", "Delacour"],
    "Viktor Krum": ["Krum", "Viktor"],
    "Gilderoy Lockhart": ["Lockhart", "Gilderoy"],
    "Sybill Trelawney": ["Trelawney"],
    "Argus Filch": ["Filch"],
    "Cornelius Fudge": ["Fudge"],
    "Kingsley Shacklebolt": ["Kingsley", "Shacklebolt"],
    "Nymphadora Tonks": ["Tonks", "Nymphadora"],
    "Horace Slughorn": ["Slughorn"],
    "Vernon Dursley": ["Uncle Vernon", "Mr. Dursley", "Vernon"],
    "Petunia Dursley": ["Aunt Petunia", "Mrs. Dursley", "Petunia"],
    "Dudley Dursley": ["Dudley"],
    "Quirinus Quirrell": ["Quirrell"],
    "Firenze": ["Firenze"],
    "Grawp": ["Grawp"],
    "Kreacher": ["Kreacher"],
    "Aragog": ["Aragog"],
    "Bathilda Bagshot": ["Bathilda"],
    "Gellert Grindelwald": ["Grindelwald"],
    "Nagini": ["Nagini"],
    "Oliver Wood": ["Oliver Wood"],
    "Seamus Finnigan": ["Seamus", "Finnigan"],
    "Dean Thomas": ["Dean Thomas"],
    "Lavender Brown": ["Lavender"],
    "Vincent Crabbe": ["Crabbe"],
    "Gregory Goyle": ["Goyle"],
    "Pomona Sprout": ["Sprout"],
    "Filius Flitwick": ["Flitwick"],
    "Poppy Pomfrey": ["Madam Pomfrey", "Pomfrey"],
    "Regulus Black": ["Regulus"],
    "Xenophilius Lovegood": ["Xenophilius"],
    "Griphook": ["Griphook"],
    "Ollivander": ["Ollivander"],
}


def _compile(gazetteer: dict[str, list[str]]) -> list[tuple[str, re.Pattern]]:
    """One whole-word, case-insensitive pattern per character (all aliases OR'd)."""
    compiled = []
    for canon, aliases in gazetteer.items():
        alts = sorted((re.escape(a) for a in aliases), key=len, reverse=True)
        pattern = re.compile(r"\b(?:" + "|".join(alts) + r")\b", re.IGNORECASE)
        compiled.append((canon, pattern))
    return compiled


_PATTERNS = _compile(GAZETTEER)


def characters_in_text(text: str) -> list[str]:
    """Canonical names of characters mentioned in the text, in canon order.

    Exact matching — used at ingestion time on the book's (correctly-spelled) text.
    """
    return [canon for canon, pat in _PATTERNS if pat.search(text)]


def characters_in_query(question: str, cutoff: float = 0.82) -> list[str]:
    """Like characters_in_text but typo-tolerant, for user queries.

    Tries exact alias matching first; if nothing matches, falls back to fuzzy
    matching each query word against single-word aliases, so "harrooy" still
    resolves to Harry without rewriting the user's question.
    """
    exact = characters_in_text(question)
    if exact:
        return exact
    words = re.findall(r"[a-z']{4,}", question.lower())
    found = []
    for canon, aliases in GAZETTEER.items():
        singles = [a.lower() for a in aliases if " " not in a]
        if any(difflib.get_close_matches(a, words, n=1, cutoff=cutoff) for a in singles):
            found.append(canon)
    return found


def enrich_chunks(chunks: list) -> list:
    """Attach `characters_present` to each chunk (mutates and returns it)."""
    for c in chunks:
        c.characters_present = characters_in_text(c.text)
    return chunks


if __name__ == "__main__":
    from collections import Counter
    from pathlib import Path

    from .chunk import chunk_book

    src = str(Path(__file__).resolve().parents[3] / "data" / "raw" / "harrypotter.pdf")
    chunks = enrich_chunks(chunk_book(src))
    children = [c for c in chunks if not c.is_parent]

    counts = Counter(name for c in children for name in c.characters_present)
    empty = sum(1 for c in children if not c.characters_present)
    print(f"{len(children)} child chunks; {empty} have no known character "
          f"({100*empty/len(children):.0f}%).\n")
    print("Most-mentioned characters (by chunk count):")
    for name, n in counts.most_common(12):
        print(f"  {n:>4}  {name}")

    sample = next(c for c in children if c.book == 1 and c.chapter_in_book == 7)
    print(f"\nBook 1 · Ch 7 sample chunk → characters_present:")
    print(f"  {sample.characters_present}")
