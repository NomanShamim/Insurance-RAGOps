"""The offline ingestion pipeline: parse -> clean -> chunk -> embed -> index."""
import contextvars
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from prometheus_client import Counter, Gauge, Histogram

from common.settings import env_float, env_int, env_str

from . import indexer
from .chunker import chunk_pages
from .cleaner import clean_pages
from .parser import InvalidDocumentError, file_sha256, parse_pdf

log = logging.getLogger("ingestion")

DATA_DIR = Path(env_str("POLICY_DIR", "/data/policies"))
DEFAULT_COLLECTION = env_str("QDRANT_COLLECTION", "insurance_policies")
DEFAULT_CHUNK_SIZE = env_int("CHUNK_SIZE", 512)
DEFAULT_OVERLAP = env_float("CHUNK_OVERLAP", 0.10)
INGEST_WORKERS = env_int("INGEST_WORKERS", 2)

DOCS = Counter("ingestion_documents_total", "Documents processed by outcome", ["status"])
CHUNKS = Counter("ingestion_chunks_total", "Chunks indexed into Qdrant")
PAGES = Counter("ingestion_pages_total", "Pages parsed", ["method"])
ERRORS = Counter("ingestion_errors_total", "Ingestion failures", ["stage"])
STAGE_LATENCY = Histogram("ingestion_stage_seconds", "Time per ingestion stage", ["stage"],
                          buckets=(0.1, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600))
THROUGHPUT = Gauge("ingestion_last_chunks_per_second", "Chunks/s of the most recently indexed document")


def _manifest() -> dict:
    """Optional human-readable titles from data/policies/metadata.json."""
    path = DATA_DIR / "metadata.json"
    if path.exists():
        return {d["file_name"]: d for d in json.loads(path.read_text(encoding="utf-8")).get("documents", [])}
    return {}


def _title(doc_name: str) -> str:
    meta = _manifest().get(doc_name)
    if meta and meta.get("title"):
        return meta["title"]
    return Path(doc_name).stem.replace("-", " ").replace("_", " ").strip()


def ingest_bytes(data: bytes, doc_name: str, collection: str | None = None,
                 chunk_size: int | None = None, overlap: float | None = None) -> dict:
    """Index one document. Never raises for bad input: returns a result dict with a status."""
    collection = collection or DEFAULT_COLLECTION
    chunk_size = chunk_size or DEFAULT_CHUNK_SIZE
    overlap = DEFAULT_OVERLAP if overlap is None else overlap
    doc_id = file_sha256(data)[:32]
    base = {"doc_name": doc_name, "doc_id": doc_id, "collection": collection}
    t_start = time.perf_counter()

    try:
        indexer.ensure_collection(collection)
        status = indexer.indexed_status(collection, doc_id)
    except Exception as exc:
        ERRORS.labels("qdrant").inc()
        DOCS.labels("failed").inc()
        log.error("ingestion failed: vector database unavailable",
                  extra={**base, "stage": "qdrant", "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
        return {**base, "status": "failed", "stage": "qdrant", "error": "vector database unavailable"}
    if status == "complete":
        DOCS.labels("duplicate").inc()
        log.info("duplicate document skipped", extra={**base, "status": "duplicate"})
        return {**base, "status": "duplicate", "detail": "identical document is already indexed"}

    stage = "parse"
    try:
        t0 = time.perf_counter()
        pages = parse_pdf(data, doc_name)
        STAGE_LATENCY.labels("parse").observe(time.perf_counter() - t0)
        for p in pages:
            PAGES.labels(p.method).inc()

        stage = "chunk"
        t0 = time.perf_counter()
        cleaned = clean_pages([p.text for p in pages])
        chunks = chunk_pages(cleaned, chunk_size, overlap)
        STAGE_LATENCY.labels("chunk").observe(time.perf_counter() - t0)
        if not chunks:
            raise InvalidDocumentError("no text left after cleaning")

        stage = "index"
        title = _title(doc_name)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        payloads, embed_texts = [], []
        for c in chunks:
            payloads.append({
                "doc_id": doc_id, "doc_name": doc_name, "doc_title": title,
                "chunk_id": f"{doc_id[:12]}-{c.index:04d}", "chunk_index": c.index,
                "total_chunks": len(chunks), "page_start": c.page_start, "page_end": c.page_end,
                "section": c.section, "text": c.text, "tokens": c.tokens,
                "chunk_size": chunk_size, "chunk_overlap": overlap, "indexed_at": now,
                "ocr": any(pages[p - 1].method == "ocr" for p in range(c.page_start, c.page_end + 1))})
            # A short contextual header helps queries such as "motor insurance ... flood"
            # match chunks whose body never repeats the product name.
            header = f"{title}" + (f" - {c.section}" if c.section else "")
            embed_texts.append(f"{header}\n{c.text}")
        timing = indexer.upsert_chunks(collection, payloads, embed_texts)
        STAGE_LATENCY.labels("embed").observe(timing["embed_s"])
        STAGE_LATENCY.labels("upsert").observe(timing["upsert_s"])
        replaced = indexer.delete_other_versions(collection, doc_name, doc_id)
    except InvalidDocumentError as exc:
        ERRORS.labels(stage).inc()
        DOCS.labels("invalid").inc()
        log.error("invalid document rejected", extra={**base, "stage": stage, "error": str(exc)})
        return {**base, "status": "invalid", "stage": stage, "error": str(exc)}
    except Exception as exc:
        ERRORS.labels(stage).inc()
        DOCS.labels("failed").inc()
        log.exception("ingestion failed", extra={**base, "stage": stage, "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
        return {**base, "status": "failed", "stage": stage, "error": f"{type(exc).__name__}"}

    total = time.perf_counter() - t_start
    STAGE_LATENCY.labels("total").observe(total)
    CHUNKS.inc(len(chunks))
    DOCS.labels("indexed").inc()
    THROUGHPUT.set(len(chunks) / total if total else 0)
    result = {**base, "status": "indexed", "title": title, "pages": len(pages),
              "ocr_pages": sum(p.method == "ocr" for p in pages), "chunks": len(chunks),
              "replaced_stale_points": replaced, "chunk_size": chunk_size, "chunk_overlap": overlap,
              "duration_s": round(total, 2), "chunks_per_second": round(len(chunks) / total, 2)}
    log.info("document indexed", extra={**result, "duration_ms": round(total * 1000, 1)})
    return result


def _ingest_path(path: Path, collection: str | None, chunk_size: int | None,
                 overlap: float | None) -> dict:
    try:
        data = path.read_bytes()
    except OSError as exc:
        log.error("cannot read file", extra={"doc_name": path.name, "error": str(exc)})
        return {"doc_name": path.name, "status": "failed", "error": "unreadable file"}
    return ingest_bytes(data, path.name, collection, chunk_size, overlap)


def ingest_directory(collection: str | None = None, chunk_size: int | None = None,
                     overlap: float | None = None) -> list[dict]:
    """Incremental indexing: every PDF in the policy folder; unchanged ones are skipped as duplicates.

    Files are processed by INGEST_WORKERS parallel workers (parsing/OCR is the slow, CPU-bound
    stage); each worker runs in a copy of the caller's context so logs keep the request ID.
    """
    paths = sorted(DATA_DIR.glob("*.pdf"))
    workers = max(1, min(INGEST_WORKERS, len(paths) or 1))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ingest") as pool:
        futures = [pool.submit(contextvars.copy_context().run, _ingest_path, p, collection, chunk_size, overlap)
                   for p in paths]
        return [f.result() for f in futures]
