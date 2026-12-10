"""Retrieval service: embed the query (via the embedding service) and search Qdrant.

Stateless -> scale with `docker compose up -d --scale retrieval=N`.
Also exports Qdrant statistics (vector count, storage) as Prometheus gauges.
"""
import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Gauge, Histogram
from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from common.http_client import UpstreamError, post_json
from common.logging_setup import setup_logging
from common.observability import LATENCY_BUCKETS, instrument
from common.settings import env_float, env_int, env_str

SERVICE = "retrieval"
log = setup_logging(SERVICE, env_str("LOG_LEVEL", "INFO"))

EMBEDDING_URL = env_str("EMBEDDING_URL", "http://loadbalancer:8001")
QDRANT_URL = env_str("QDRANT_URL", "http://loadbalancer:6333")
DEFAULT_COLLECTION = env_str("QDRANT_COLLECTION", "insurance_policies")
DEFAULT_TOP_K = env_int("TOP_K", 5)
EMBED_TIMEOUT = env_float("EMBEDDING_TIMEOUT_S", 10)
QDRANT_TIMEOUT = env_int("QDRANT_TIMEOUT_S", 10)
STATS_INTERVAL = env_int("QDRANT_STATS_INTERVAL_S", 30)
HOSTNAME = os.getenv("HOSTNAME", "local")

RETRIEVAL_LATENCY = Histogram("retrieval_latency_seconds", "End-to-end retrieval time (embed + search)",
                              buckets=LATENCY_BUCKETS)
QUERY_EMBED_LATENCY = Histogram("retrieval_query_embedding_latency_seconds",
                                "Time spent obtaining the query embedding", buckets=LATENCY_BUCKETS)
QDRANT_LATENCY = Histogram("qdrant_query_latency_seconds", "Qdrant search latency", buckets=LATENCY_BUCKETS)
TOP_SCORE = Histogram("retrieval_top_score", "Similarity score of the best chunk",
                      buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0))
RESULTS = Histogram("retrieval_results_count", "Chunks returned per query", buckets=(0, 1, 2, 3, 5, 8, 10, 20))
ERRORS = Counter("retrieval_errors_total", "Retrieval failures", ["stage"])
VECTORS = Gauge("qdrant_collection_vectors", "Points (vectors) stored in a collection", ["collection"])
STORAGE = Gauge("qdrant_collection_storage_bytes",
                "Vector + payload bytes reported by Qdrant telemetry (sum over all shard replicas)", ["collection"])

state: dict = {}


async def _collect_stats() -> None:
    """Periodically read Qdrant collection statistics for Prometheus."""
    while True:
        try:
            client: AsyncQdrantClient = state["qdrant"]
            for col in (await client.get_collections()).collections:
                info = await client.get_collection(col.name)
                VECTORS.labels(col.name).set(info.points_count or 0)
            # Storage per collection: vectors + payload bytes of every local shard replica,
            # read from the telemetry API of each node (so replicas are counted).
            http: httpx.AsyncClient = state["http"]
            sizes: dict[str, int] = {}
            for node in env_str("QDRANT_NODES", "http://qdrant1:6333").split(","):
                try:
                    r = await http.get(f"{node}/telemetry", params={"details_level": 3}, timeout=5)
                except httpx.HTTPError:
                    continue  # node down: its replicas are simply not counted
                for c in r.json().get("result", {}).get("collections", {}).get("collections", []) or []:
                    total = 0
                    for shard in c.get("shards", []) or []:
                        local = shard.get("local") or {}
                        total += (local.get("vectors_size_bytes") or 0) + (local.get("payloads_size_bytes") or 0)
                    sizes[c["id"]] = sizes.get(c["id"], 0) + total
            for name, size in sizes.items():
                STORAGE.labels(name).set(size)
        except Exception as exc:
            log.warning("could not collect qdrant stats", extra={"error": str(exc)[:200]})
        await asyncio.sleep(STATS_INTERVAL)


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["http"] = httpx.AsyncClient()
    state["qdrant"] = AsyncQdrantClient(url=QDRANT_URL, timeout=QDRANT_TIMEOUT, prefer_grpc=False)
    task = asyncio.create_task(_collect_stats())
    yield
    task.cancel()
    await state["http"].aclose()
    await state["qdrant"].close()


app = FastAPI(title="Retrieval service", version="1.0.0", lifespan=lifespan)
instrument(app, SERVICE)


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=20)
    collection: str | None = Field(None, pattern=r"^[A-Za-z0-9_\-]{1,64}$")


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_name: str
    page_start: int
    page_end: int
    section: str | None
    chunk_index: int
    score: float
    text: str


class RetrieveResponse(BaseModel):
    collection: str
    chunks: list[Chunk]
    embedding_ms: float
    qdrant_ms: float
    replica: str
    embedding_replica: str


@app.get("/health")
async def health():
    return {"status": "ok", "service": SERVICE, "replica": HOSTNAME}


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(req: RetrieveRequest):
    collection = req.collection or DEFAULT_COLLECTION
    t0 = time.perf_counter()
    try:
        emb = await post_json(state["http"], "embedding", f"{EMBEDDING_URL}/embed",
                              {"texts": [req.query], "kind": "query"}, timeout=EMBED_TIMEOUT)
    except UpstreamError as exc:
        ERRORS.labels("embedding").inc()
        log.error("query embedding failed", extra={"error": exc.detail, "upstream_status": exc.status})
        raise HTTPException(503, f"embedding service unavailable: {exc.detail}") from exc
    t1 = time.perf_counter()
    QUERY_EMBED_LATENCY.observe(t1 - t0)

    try:
        result = await state["qdrant"].query_points(
            collection_name=collection, query=emb["vectors"][0], limit=req.top_k, with_payload=True)
    except UnexpectedResponse as exc:
        ERRORS.labels("qdrant").inc()
        if exc.status_code == 404:
            raise HTTPException(404, f"collection '{collection}' does not exist - run ingestion first") from exc
        log.error("qdrant search failed", extra={"error": str(exc)[:300]})
        raise HTTPException(503, "vector database unavailable") from exc
    except Exception as exc:
        ERRORS.labels("qdrant").inc()
        log.error("qdrant search failed", extra={"error": f"{type(exc).__name__}: {str(exc)[:300]}"})
        raise HTTPException(503, "vector database unavailable") from exc
    t2 = time.perf_counter()
    QDRANT_LATENCY.observe(t2 - t1)
    RETRIEVAL_LATENCY.observe(t2 - t0)

    chunks = []
    for p in result.points:
        pl = p.payload or {}
        chunks.append(Chunk(chunk_id=str(p.id), doc_id=pl.get("doc_id", ""), doc_name=pl.get("doc_name", ""),
                            page_start=pl.get("page_start", 0), page_end=pl.get("page_end", 0),
                            section=pl.get("section"), chunk_index=pl.get("chunk_index", 0),
                            score=round(p.score, 4), text=pl.get("text", "")))
    RESULTS.observe(len(chunks))
    if chunks:
        TOP_SCORE.observe(chunks[0].score)
    log.info("retrieved chunks", extra={
        "collection": collection, "top_k": req.top_k, "count": len(chunks),
        "top_score": chunks[0].score if chunks else None,
        "retrieved_doc_ids": sorted({c.doc_id for c in chunks}),
        "retrieved_chunk_ids": [c.chunk_id for c in chunks],
        "embedding_ms": round((t1 - t0) * 1000, 1), "qdrant_ms": round((t2 - t1) * 1000, 1),
        "duration_ms": round((t2 - t0) * 1000, 1)})
    return RetrieveResponse(collection=collection, chunks=chunks, embedding_ms=round((t1 - t0) * 1000, 1),
                            qdrant_ms=round((t2 - t1) * 1000, 1), replica=HOSTNAME,
                            embedding_replica=emb.get("replica", "?"))
