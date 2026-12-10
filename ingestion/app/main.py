"""Ingestion service (offline pipeline) - deployable independently of the query pipeline.

Endpoints
  POST /ingest/upload     upload one PDF
  POST /ingest/directory  (re)scan data/policies and index new/changed PDFs (incremental)
  GET  /documents         list indexed documents in a collection
"""
import os
import re
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from common.logging_setup import setup_logging
from common.observability import instrument
from common.settings import env_int, env_str

SERVICE = "ingestion"
log = setup_logging(SERVICE, env_str("LOG_LEVEL", "INFO"))

from . import indexer, pipeline  # noqa: E402  (logging must be configured first)

MAX_UPLOAD_MB = env_int("MAX_UPLOAD_MB", 25)
UPLOAD_DIR = Path(env_str("UPLOAD_DIR", "/data/uploads"))
HOSTNAME = os.getenv("HOSTNAME", "local")

app = FastAPI(title="Ingestion service", version="1.0.0",
              description="Offline pipeline: parse -> clean -> chunk -> embed -> Qdrant")
instrument(app, SERVICE)

COLLECTION_RE = r"^[A-Za-z0-9_\-]{1,64}$"


class DirectoryRequest(BaseModel):
    collection: str | None = Field(None, pattern=COLLECTION_RE)
    chunk_size: int | None = Field(None, ge=64, le=2048)
    chunk_overlap: float | None = Field(None, ge=0, lt=0.5, description="fraction, e.g. 0.1 = 10%")


def _status_code(result: dict) -> int:
    return {"indexed": 201, "duplicate": 200, "invalid": 422, "failed": 503}.get(result["status"], 500)


@app.get("/health")
def health():
    return {"status": "ok", "service": SERVICE, "replica": HOSTNAME}


@app.post("/ingest/upload")
def upload(file: UploadFile = File(...),
           collection: str | None = Query(None, pattern=COLLECTION_RE),
           chunk_size: int | None = Query(None, ge=64, le=2048),
           chunk_overlap: float | None = Query(None, ge=0, lt=0.5)):
    name = Path(file.filename or "upload.pdf").name
    if not name.lower().endswith(".pdf"):
        pipeline.DOCS.labels("invalid").inc()
        log.error("invalid document rejected", extra={"doc_name": name, "stage": "validate",
                                                      "error": "only .pdf files are accepted"})
        raise HTTPException(415, "only .pdf files are accepted")
    data = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        pipeline.DOCS.labels("invalid").inc()
        log.error("invalid document rejected", extra={"doc_name": name, "stage": "validate", "error": "too large"})
        raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB} MB")
    if not data:
        pipeline.DOCS.labels("invalid").inc()
        log.error("invalid document rejected", extra={"doc_name": name, "stage": "validate", "error": "empty file"})
        raise HTTPException(422, "empty file")
    result = pipeline.ingest_bytes(data, name, collection, chunk_size, chunk_overlap)
    if result["status"] == "indexed":
        try:  # keep a copy of uploaded documents (the canonical corpus lives in data/policies)
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            (UPLOAD_DIR / re.sub(r"[^A-Za-z0-9._\-]", "_", name)).write_bytes(data)
        except OSError:
            log.warning("could not store uploaded file copy", extra={"doc_name": name})
    return JSONResponse(result, status_code=_status_code(result))


@app.post("/ingest/directory")
def ingest_directory(req: DirectoryRequest | None = None):
    req = req or DirectoryRequest()
    results = pipeline.ingest_directory(req.collection, req.chunk_size, req.chunk_overlap)
    summary = {s: sum(r["status"] == s for r in results) for s in ("indexed", "duplicate", "invalid", "failed")}
    return {"collection": req.collection or pipeline.DEFAULT_COLLECTION, "summary": summary, "results": results}


@app.get("/documents")
def documents(collection: str | None = Query(None, pattern=COLLECTION_RE)):
    col = collection or pipeline.DEFAULT_COLLECTION
    if not indexer.qdrant.collection_exists(col):
        raise HTTPException(404, f"collection '{col}' does not exist")
    docs = indexer.list_documents(col)
    total = indexer.qdrant.count(col, exact=True).count
    return {"collection": col, "documents": docs, "total_points": total}
