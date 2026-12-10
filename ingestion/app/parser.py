"""PDF parsing with an OCR fallback for scanned pages.

Three of the five UBL policy wordings (Home, Motor, Personal Accident) are scanned images
with no text layer, so pages with (almost) no extractable text are OCR'd with Tesseract.
Parsed pages are cached by file hash, so re-indexing with other chunk settings is fast.
"""
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF

from common.settings import env_int, env_str

log = logging.getLogger("ingestion")

OCR_DPI = env_int("OCR_DPI", 300)
MIN_TEXT_CHARS = 40
CACHE_DIR = Path(env_str("PARSE_CACHE_DIR", "/cache"))
TESSDATA = env_str("TESSDATA_PREFIX", "")


class InvalidDocumentError(Exception):
    """The file is not a readable PDF or contains no extractable text."""


@dataclass
class ParsedPage:
    number: int       # 1-based page number
    text: str
    method: str       # "text" or "ocr"


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_pdf(data: bytes, filename: str) -> list[ParsedPage]:
    if not data.startswith(b"%PDF-"):
        raise InvalidDocumentError("file is not a PDF (missing %PDF- header)")
    sha = file_sha256(data)
    cache_file = CACHE_DIR / f"{sha}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        return [ParsedPage(**p) for p in cached]

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise InvalidDocumentError(f"corrupt or unreadable PDF: {type(exc).__name__}") from exc
    if doc.needs_pass:
        raise InvalidDocumentError("PDF is password protected")
    if doc.page_count == 0:
        raise InvalidDocumentError("PDF has no pages")

    pages: list[ParsedPage] = []
    try:
        for page in doc:
            text = page.get_text("text")
            method = "text"
            if len(text.strip()) < MIN_TEXT_CHARS and page.get_images():
                kwargs = {"language": "eng", "dpi": OCR_DPI, "full": True}
                if TESSDATA:
                    kwargs["tessdata"] = TESSDATA
                tp = page.get_textpage_ocr(**kwargs)
                text = page.get_text("text", textpage=tp)
                method = "ocr"
            pages.append(ParsedPage(number=page.number + 1, text=text, method=method))
    except Exception as exc:
        raise InvalidDocumentError(f"failed while reading pages: {type(exc).__name__}: {exc}") from exc
    finally:
        doc.close()

    if sum(len(p.text.strip()) for p in pages) < MIN_TEXT_CHARS:
        raise InvalidDocumentError("no extractable text (even after OCR)")

    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps([p.__dict__ for p in pages]), encoding="utf-8")
        os.replace(tmp, cache_file)
    except OSError as exc:  # cache is an optimisation only
        log.warning("could not write parse cache", extra={"error": str(exc)})
    return pages
