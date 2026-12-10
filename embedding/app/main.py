"""Embedding service: one open-source model, used for BOTH document chunks and queries.

Stateless -> scale horizontally with `docker compose up -d --scale embedding=N`.
The model runs on CPU through ONNX Runtime (fastembed), which needs far less RAM than PyTorch.
"""
import logging
import contextlib
import os
import threading
import time

from fastapi import FastAPI, HTTPException
from fastembed import TextEmbedding
from prometheus_client import Counter, Histogram
from pydantic import BaseModel, Field

from common.logging_setup import setup_logging
from common.observability import LATENCY_BUCKETS, instrument
from common.settings import env_int, env_str
from common.text import normalize_for_embedding

SERVICE = "embedding"
log = setup_logging(SERVICE, env_str("LOG_LEVEL", "INFO"))

MODEL_NAME = env_str("EMBEDDING_MODEL", "jinaai/jina-embeddings-v2-small-en")
MAX_BATCH = env_int("EMBEDDING_MAX_BATCH", 64)
THREADS = env_int("EMBEDDING_THREADS", 2)
# Memory bounds. Transformer attention memory grows with batch x sequence length^2, so long
# document chunks (1024 tokens) need a small inner batch; EMBED_MAX_CONCURRENCY caps parallel
# inference calls per replica (0 = unlimited). Defaults keep the online query path unchanged.
INNER_BATCH = env_int("EMBED_INNER_BATCH", 32)
MAX_CONCURRENCY = env_int("EMBED_MAX_CONCURRENCY", 0)
_slots = threading.BoundedSemaphore(MAX_CONCURRENCY) if MAX_CONCURRENCY > 0 else contextlib.nullcontext()
HOSTNAME = os.getenv("HOSTNAME", "local")

EMBED_LATENCY = Histogram("embedding_latency_seconds", "Time to embed one request batch",
                          ["kind"], buckets=LATENCY_BUCKETS)
EMBED_TEXTS = Counter("embedding_texts_total", "Number of texts embedded", ["kind"])
EMBED_ERRORS = Counter("embedding_errors_total", "Embedding failures")

app = FastAPI(title="Embedding service", version="1.0.0")
instrument(app, SERVICE)

log.info("loading embedding model", extra={"model": MODEL_NAME, "threads": THREADS})
_t = time.perf_counter()
model = TextEmbedding(model_name=MODEL_NAME, threads=THREADS,
                      cache_dir=env_str("FASTEMBED_CACHE", "/models"))
DIM = len(next(iter(model.embed(["warm-up"]))))
log.info("embedding model ready", extra={"model": MODEL_NAME, "dim": DIM,
                                         "load_ms": round((time.perf_counter() - _t) * 1000)})


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1)
    kind: str = Field("query", pattern="^(query|document)$")


class EmbedResponse(BaseModel):
    model: str
    dim: int
    vectors: list[list[float]]
    replica: str


@app.get("/health")
def health():
    return {"status": "ok", "service": SERVICE, "model": MODEL_NAME, "dim": DIM, "replica": HOSTNAME}


@app.get("/info")
def info():
    return {"model": MODEL_NAME, "dim": DIM}


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    # Plain `def` -> FastAPI runs it in a worker thread, keeping the event loop free.
    if len(req.texts) > MAX_BATCH:
        raise HTTPException(413, f"batch too large (max {MAX_BATCH})")
    texts = [normalize_for_embedding(t) for t in req.texts]
    if any(not t for t in texts):
        raise HTTPException(422, "empty text after normalisation")
    start = time.perf_counter()
    try:
        with _slots:
            vectors = [v.tolist() for v in model.embed(texts, batch_size=min(len(texts), INNER_BATCH))]
    except Exception as exc:  # pragma: no cover - defensive
        EMBED_ERRORS.inc()
        log.exception("embedding failed")
        raise HTTPException(500, f"embedding failed: {type(exc).__name__}") from exc
    elapsed = time.perf_counter() - start
    EMBED_LATENCY.labels(req.kind).observe(elapsed)
    EMBED_TEXTS.labels(req.kind).inc(len(texts))
    log.info("embedded texts", extra={"kind": req.kind, "count": len(texts),
                                      "duration_ms": round(elapsed * 1000, 1)})
    return EmbedResponse(model=MODEL_NAME, dim=DIM, vectors=vectors, replica=HOSTNAME)
