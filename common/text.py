"""Text normalisation shared by the ingestion (indexing) and retrieval (query) paths.

Using exactly the same function on both sides guarantees "compatible preprocessing"
for document chunks and user queries before they are embedded.
"""
import re
import unicodedata

_WS = re.compile(r"[ \t ]+")
_MANY_NL = re.compile(r"\n{3,}")

# Typographic characters that OCR and PDF extraction commonly produce.
_REPLACEMENTS = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "•": "-", "": "-", "●": "-",
    "ﬁ": "fi", "ﬂ": "fl",
}


def normalize_text(text: str) -> str:
    """Unicode-normalise, replace typographic characters and collapse whitespace."""
    text = unicodedata.normalize("NFKC", text or "")
    for src, dst in _REPLACEMENTS.items():
        text = text.replace(src, dst)
    # Remove control characters except newlines.
    text = "".join(ch for ch in text if ch == "\n" or unicodedata.category(ch)[0] != "C")
    lines = [_WS.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return _MANY_NL.sub("\n\n", text).strip()


def normalize_for_embedding(text: str) -> str:
    """Single-line form used right before embedding (documents and queries alike)."""
    return re.sub(r"\s+", " ", normalize_text(text)).strip()
