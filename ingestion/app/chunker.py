"""Token-based chunking that keeps page numbers and section headings.

Chunk size and overlap are measured in tokens of the *embedding model's own tokenizer*,
so a "512-token chunk" really is 512 tokens for the model that embeds it.
Text is packed sentence by sentence; overlap re-uses trailing sentences of the
previous chunk (so overlap is approximate, never larger than the requested budget).
"""
import re
from dataclasses import dataclass
from functools import lru_cache

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from common.settings import env_str

TOKENIZER_NAME = env_str("EMBEDDING_MODEL", "jinaai/jina-embeddings-v2-small-en")

_SECTION_KEYWORDS = re.compile(
    r"^(section|part|schedule|definitions?|general (exceptions|exclusions|conditions)|exclusions?|"
    r"exceptions?|conditions?|coverage|cover|benefits?|claims?( procedure)?|table of benefits|"
    r"limits? of liability|memorandum|avoidance|liability|operative clause|special conditions)\b", re.I)
_LIST_ITEM = re.compile(r"^(\(?[a-zA-Z0-9]{1,4}[\).]|[-*]|\d+\.)\s")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[\"(A-Z0-9])")


@dataclass
class Unit:
    text: str
    page: int
    section: str | None
    tokens: int


@dataclass
class Chunk:
    index: int
    text: str
    page_start: int
    page_end: int
    section: str | None
    tokens: int


@lru_cache(maxsize=2)
def get_tokenizer(name: str = TOKENIZER_NAME) -> Tokenizer:
    # The Docker image downloads tokenizer.json at build time (HF cache), so this works offline.
    return Tokenizer.from_file(hf_hub_download(repo_id=name, filename="tokenizer.json"))


def count_tokens(texts: list[str]) -> list[int]:
    tok = get_tokenizer()
    return [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)]


def is_heading(line: str) -> bool:
    s = line.strip().rstrip(":").strip()
    if not s or len(s) > 80 or len(s.split()) > 10 or s.endswith((".", ",", ";")):
        return False
    letters = [c for c in s if c.isalpha()]
    if len(letters) < 4:
        return False
    upper_ratio = sum(c.isupper() for c in letters) / len(letters)
    return upper_ratio > 0.8 or bool(_SECTION_KEYWORDS.match(s))


def _paragraphs(page_text: str):
    """Yield (paragraph_text, heading_or_None) pairs for one cleaned page."""
    buf: list[str] = []
    for line in page_text.split("\n"):
        s = line.strip()
        if not s:
            if buf:
                yield " ".join(buf), None
                buf = []
            continue
        if is_heading(s):
            if buf:
                yield " ".join(buf), None
                buf = []
            yield s, s.rstrip(":").strip()
            continue
        if _LIST_ITEM.match(s) and buf:
            yield " ".join(buf), None
            buf = []
        buf.append(s)
    if buf:
        yield " ".join(buf), None


def build_units(pages: list[str]) -> list[Unit]:
    raw: list[tuple[str, int, str | None]] = []
    section: str | None = None
    for page_no, text in enumerate(pages, start=1):
        for para, heading in _paragraphs(text):
            if heading:
                section = heading[:120]
            for sent in _SENTENCE_SPLIT.split(para):
                if sent.strip():
                    raw.append((sent.strip(), page_no, section))
    counts = count_tokens([r[0] for r in raw]) if raw else []
    return [Unit(t, p, s, n) for (t, p, s), n in zip(raw, counts)]


def _split_long(unit: Unit, max_tokens: int) -> list[Unit]:
    """Hard-split a single sentence longer than the chunk size on token boundaries."""
    enc = get_tokenizer().encode(unit.text, add_special_tokens=False)
    parts = []
    for i in range(0, len(enc.ids), max_tokens):
        offs = enc.offsets[i:i + max_tokens]
        parts.append(Unit(unit.text[offs[0][0]:offs[-1][1]], unit.page, unit.section, len(offs)))
    return parts


def chunk_pages(pages: list[str], chunk_size: int, overlap_pct: float) -> list[Chunk]:
    if chunk_size < 32:
        raise ValueError("chunk_size must be >= 32 tokens")
    if not 0 <= overlap_pct < 0.5:
        raise ValueError("overlap must be in [0, 0.5)")
    overlap_budget = int(chunk_size * overlap_pct)

    units: list[Unit] = []
    for u in build_units(pages):
        units.extend(_split_long(u, chunk_size) if u.tokens > chunk_size else [u])

    chunks: list[Chunk] = []
    current: list[Unit] = []
    size = 0
    new_units = 0  # units added since the last emitted chunk (excludes carried-over overlap)

    def emit():
        text = " ".join(u.text for u in current)
        section = current[0].section or current[-1].section
        chunks.append(Chunk(index=len(chunks), text=text, page_start=current[0].page,
                            page_end=current[-1].page, section=section, tokens=size))

    for u in units:
        if current and new_units and size + u.tokens > chunk_size:
            emit()
            carry: list[Unit] = []  # trailing sentences re-used as overlap
            carried = 0
            for prev in reversed(current):
                if carried + prev.tokens > overlap_budget or carried + prev.tokens + u.tokens > chunk_size:
                    break
                carry.insert(0, prev)
                carried += prev.tokens
            current, size, new_units = carry, carried, 0
        current.append(u)
        size += u.tokens
        new_units += 1
    if current and new_units:
        emit()
    return chunks
