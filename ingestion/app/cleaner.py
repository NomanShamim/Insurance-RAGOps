"""Text cleaning: repeated headers/footers, page numbers, hyphenation and whitespace."""
import re
from collections import Counter

from common.text import normalize_text

_PAGE_NUM = re.compile(r"^(page\s*)?\d{1,3}(\s*(of|/)\s*\d{1,3})?$", re.I)
_DIGITS = re.compile(r"\d+")
_JUNK = re.compile(r"^[\W_]{1,4}$")          # stray OCR symbols such as "|", "—", "'"


def _key(line: str) -> str:
    return _DIGITS.sub("#", line.lower()).strip()


def clean_pages(page_texts: list[str]) -> list[str]:
    """Clean every page of one document; returns the same number of pages."""
    pages = [normalize_text(t) for t in page_texts]
    # Lines in the header/footer zone (first/last EDGE lines) that repeat on at least half of
    # the pages (letterheads, addresses, "Page 3 of 9") are boilerplate.
    edge = 3
    repeated: set[str] = set()
    if len(pages) >= 3:
        def edge_keys(p: str) -> set[str]:
            lines = [l for l in p.split("\n") if l.strip()]
            return {_key(l) for l in lines[:edge] + lines[-edge:]}
        counts = Counter(k for p in pages for k in edge_keys(p))
        repeated = {k for k, c in counts.items() if c >= max(2, len(pages) // 2) and len(k) < 150}

    cleaned = []
    for text in pages:
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
        raw_lines = [l.strip() for l in text.split("\n")]
        nonempty = [i for i, l in enumerate(raw_lines) if l]
        edge_idx = set(nonempty[:edge] + nonempty[-edge:])
        lines = []
        for i, s in enumerate(raw_lines):
            if s and ((i in edge_idx and _key(s) in repeated) or _PAGE_NUM.match(s) or _JUNK.match(s)):
                continue
            lines.append(s)
        cleaned.append(re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip())
    return cleaned
