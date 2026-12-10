"""Unit tests for cleaning, chunking and shared text normalisation.

Run from the project root:  .venv\\Scripts\\python -m pytest tests -q
"""
import sys
from pathlib import Path

import fitz
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ingestion"))

from app.chunker import chunk_pages, count_tokens, is_heading  # noqa: E402
from app.cleaner import clean_pages  # noqa: E402
from common.logging_setup import _scrub  # noqa: E402
from common.text import normalize_for_embedding, normalize_text  # noqa: E402

INTL = ROOT / "data" / "policies" / "Policy-Wording-ScheduleEx.-Countries.pdf"


def _pages(path: Path) -> list[str]:
    with fitz.open(path) as doc:
        return [p.get_text() for p in doc]


def test_normalisation_is_identical_for_documents_and_queries():
    raw = "  Motor car “flood”\n\n\n cover—limits "
    assert normalize_text(raw) == 'Motor car "flood"\n\ncover-limits'
    assert normalize_for_embedding(raw) == 'Motor car "flood" cover-limits'


def test_cleaner_removes_repeated_headers_and_page_numbers():
    bodies = ["The Company will indemnify the insured.", "Exclusions apply to war risks.",
              "Claims must be notified within 30 days.", "Flood damage is covered under Section 1."]
    pages = [f"UBL INSURERS LIMITED\nHead Office: Karachi\n{b}\nAdditional clause {i}.\n"
             f"Further wording for page {i}.\nMore text.\n{i}" for i, b in enumerate(bodies, 1)]
    cleaned = clean_pages(pages)
    assert all("UBL INSURERS" not in p and "Head Office" not in p for p in cleaned)
    assert cleaned[0].startswith("The Company will indemnify the insured.")
    assert "Additional clause 1." in cleaned[0]          # body lines differing by digits are kept
    assert not cleaned[0].rstrip().endswith("\n1")     # bare page number removed


def test_heading_detection():
    assert is_heading("SECTION 1 - LOSS OR DAMAGE")
    assert is_heading("General Exclusions:")
    assert not is_heading("The Company will indemnify the insured against loss.")


@pytest.mark.parametrize("size,overlap", [(256, 0.0), (512, 0.1), (1024, 0.2)])
def test_chunks_respect_token_budget_and_keep_pages(size, overlap):
    pages = clean_pages(_pages(INTL))
    chunks = chunk_pages(pages, size, overlap)
    assert chunks, "expected at least one chunk"
    real = count_tokens([c.text for c in chunks])
    # joining sentences with spaces can shift tokenisation by a few tokens
    assert max(real) <= size * 1.05
    assert all(1 <= c.page_start <= c.page_end <= len(pages) for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_more_overlap_produces_more_chunks():
    pages = clean_pages(_pages(INTL))
    n0 = len(chunk_pages(pages, 512, 0.0))
    n20 = len(chunk_pages(pages, 512, 0.2))
    assert n20 > n0


def test_secrets_are_scrubbed_from_logs():
    assert "AIza" not in _scrub("key AIzaSyA1234567890abcdefghijklmnop used")
    assert _scrub("url?api_key=abc123&x=1") == "url?api_key=***&x=1"


def test_configured_secret_value_is_redacted(monkeypatch):
    import common.logging_setup as ls
    monkeypatch.setattr(ls, "_SECRET_VALUES", ["AQ.exotic-format-secret-123456"])
    assert ls._scrub("calling with AQ.exotic-format-secret-123456 now") == "calling with *** now"
