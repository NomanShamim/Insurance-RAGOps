"""API gateway for the online query pipeline.

    POST /ask -> retrieval service -> (abstain?) -> generation service -> answer + citations

Stateless; Nginx load-balances across replicas (`docker compose up -d --scale api=N`).
"""
import asyncio
import os
import re
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge, Histogram
from pydantic import BaseModel, Field

from common.http_client import UpstreamError, post_json
from common.logging_setup import request_id_var, setup_logging
from common.observability import LATENCY_BUCKETS, instrument
from common.settings import env_float, env_int, env_str

SERVICE = "api"
log = setup_logging(SERVICE, env_str("LOG_LEVEL", "INFO"))

RETRIEVAL_URL = env_str("RETRIEVAL_URL", "http://loadbalancer:8002")
GENERATION_URL = env_str("GENERATION_URL", "http://loadbalancer:8003")
TOP_K = env_int("TOP_K", 5)
MIN_SCORE = env_float("MIN_RELEVANCE_SCORE", 0.0)
RETRIEVAL_TIMEOUT = env_float("RETRIEVAL_TIMEOUT_S", 15)
GENERATION_TIMEOUT = env_float("GENERATION_TIMEOUT_S", 120)
MAX_INFLIGHT = env_int("MAX_INFLIGHT_REQUESTS", 64)
QUEUE_TIMEOUT = env_float("QUEUE_TIMEOUT_S", 10)
HOSTNAME = os.getenv("HOSTNAME", "local")

ABSTAIN_MESSAGE = ("I cannot answer this question from the available insurance policy documents. "
                   "Please consult the full policy or contact UBL Insurers.")

E2E_LATENCY = Histogram("rag_query_latency_seconds", "End-to-end /ask latency", ["outcome"],
                        buckets=LATENCY_BUCKETS)
QUERIES = Counter("rag_queries_total", "Queries by outcome", ["outcome"])
ABSTENTIONS = Counter("rag_abstentions_total", "Abstentions by reason", ["reason"])
INFLIGHT = Gauge("rag_inflight_requests", "Requests currently being processed")
REJECTED = Counter("rag_backpressure_rejections_total", "Requests rejected because the replica was saturated")

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    limits = httpx.Limits(max_connections=200, max_keepalive_connections=50)
    state["http"] = httpx.AsyncClient(limits=limits)
    state["sem"] = asyncio.Semaphore(MAX_INFLIGHT)
    yield
    await state["http"].aclose()


app = FastAPI(
    title="Insurance Policy RAG - API gateway",
    description="Ask questions about UBL Insurers policy wordings. Answers cite source documents and pages.",
    version="1.0.0", lifespan=lifespan)
instrument(app, SERVICE)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000,
                          examples=["What risks are covered under the motor insurance policy?"])
    top_k: int | None = Field(None, ge=1, le=20, description="Override the number of retrieved chunks")
    collection: str | None = Field(None, pattern=r"^[A-Za-z0-9_\-]{1,64}$",
                                   description="Override the Qdrant collection (used by experiments)")
    include_contexts: bool = Field(False, description="Return retrieved chunk texts (used by evaluation)")


class Citation(BaseModel):
    ref: int
    doc_id: str
    doc_name: str
    page_start: int
    page_end: int
    section: str | None
    chunk_id: str
    score: float
    cited_in_answer: bool


class AskResponse(BaseModel):
    request_id: str
    question: str
    answer: str
    abstained: bool
    abstention_reason: str | None
    citations: list[Citation]
    contexts: list[dict] | None = None
    retrieval: dict
    generation: dict | None
    timings_ms: dict
    served_by: dict = {}


@app.get("/health")
async def health():
    return {"status": "ok", "service": SERVICE, "replica": HOSTNAME}


@app.get("/health/deep")
async def deep_health():
    """Checks downstream services through the load balancer."""
    http: httpx.AsyncClient = state["http"]
    out = {}
    for name, url in (("retrieval", RETRIEVAL_URL), ("generation", GENERATION_URL)):
        try:
            r = await http.get(f"{url}/health", timeout=3)
            out[name] = r.json() if r.status_code == 200 else {"status": f"http {r.status_code}"}
        except Exception as exc:
            out[name] = {"status": "down", "error": type(exc).__name__}
    ok = all(v.get("status") == "ok" for v in out.values())
    return JSONResponse({"status": "ok" if ok else "degraded", "dependencies": out},
                        status_code=200 if ok else 503)


def _abstain(reason: str, retrieval: dict, chunks: list, timings: dict, req: AskRequest,
             generation: dict | None = None, served_by: dict | None = None) -> AskResponse:
    ABSTENTIONS.labels(reason).inc()
    return AskResponse(request_id=request_id_var.get(), question=req.question, answer=ABSTAIN_MESSAGE,
                       abstained=True, abstention_reason=reason, citations=_citations(chunks, ""),
                       contexts=chunks if req.include_contexts else None, retrieval=retrieval,
                       generation=generation, timings_ms=timings, served_by=served_by or {})


def _citations(chunks: list[dict], answer: str) -> list[Citation]:
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return [Citation(ref=i, doc_id=c["doc_id"], doc_name=c["doc_name"], page_start=c["page_start"],
                     page_end=c["page_end"], section=c.get("section"), chunk_id=c["chunk_id"],
                     score=c["score"], cited_in_answer=i in cited)
            for i, c in enumerate(chunks, start=1)]


@app.post("/ask", response_model=AskResponse, responses={
    503: {"description": "Dependency unavailable or replica saturated (retry later)"}})
async def ask(req: AskRequest, request: Request):
    sem: asyncio.Semaphore = state["sem"]
    try:  # controlled backpressure: wait briefly for a slot, otherwise reject with 503
        await asyncio.wait_for(sem.acquire(), timeout=QUEUE_TIMEOUT)
    except asyncio.TimeoutError:
        REJECTED.inc()
        QUERIES.labels("rejected").inc()
        return JSONResponse({"detail": "server busy, retry later"}, status_code=503,
                            headers={"Retry-After": "2"})
    INFLIGHT.inc()
    start = time.perf_counter()
    outcome = "error"
    try:
        result = await _answer(req)
        outcome = "abstained" if result.abstained else "answered"
        return result
    finally:
        INFLIGHT.dec()
        sem.release()
        E2E_LATENCY.labels(outcome).observe(time.perf_counter() - start)
        QUERIES.labels(outcome).inc()


async def _answer(req: AskRequest) -> AskResponse:
    http: httpx.AsyncClient = state["http"]
    t0 = time.perf_counter()
    top_k = req.top_k or TOP_K
    try:
        ret = await post_json(http, "retrieval", f"{RETRIEVAL_URL}/retrieve",
                              {"query": req.question, "top_k": top_k, "collection": req.collection},
                              timeout=RETRIEVAL_TIMEOUT)
    except UpstreamError as exc:
        log.error("retrieval failed", extra={"error": exc.detail, "upstream_status": exc.status})
        code = exc.status if exc.status in (404, 422) else 503
        raise HTTPException(code, f"retrieval failed: {exc.detail}") from exc
    t1 = time.perf_counter()

    chunks = ret["chunks"]
    top_score = chunks[0]["score"] if chunks else 0.0
    retrieval_info = {"collection": ret["collection"], "top_k": top_k, "num_chunks": len(chunks),
                      "top_score": top_score, "embedding_ms": ret["embedding_ms"], "qdrant_ms": ret["qdrant_ms"],
                      "min_relevance_score": MIN_SCORE}
    timings = {"retrieval": round((t1 - t0) * 1000, 1)}
    served_by = {"api": HOSTNAME, "retrieval": ret.get("replica"), "embedding": ret.get("embedding_replica")}

    if not chunks or top_score < MIN_SCORE:
        timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
        log.info("abstained: low retrieval score", extra={"top_score": top_score, "threshold": MIN_SCORE})
        return _abstain("low_retrieval_score", retrieval_info, chunks, timings, req, served_by=served_by)

    contexts = [{k: c[k] for k in ("text", "doc_name", "page_start", "page_end", "section")} for c in chunks]
    try:
        gen = await post_json(http, "generation", f"{GENERATION_URL}/generate",
                              {"question": req.question, "contexts": contexts},
                              timeout=GENERATION_TIMEOUT, attempts=1)  # LLM retries happen inside generation
    except UpstreamError as exc:
        log.error("generation failed", extra={"error": exc.detail, "upstream_status": exc.status,
                                              "llm_failure": True})
        raise HTTPException(503 if exc.status in (None, 502, 503, 504) else 502,
                            f"answer generation failed: {exc.detail}") from exc
    t2 = time.perf_counter()
    timings.update(generation=round((t2 - t1) * 1000, 1), total=round((t2 - t0) * 1000, 1))
    served_by["generation"] = gen.get("replica")
    gen_info = {k: gen[k] for k in ("model", "mode", "input_tokens", "output_tokens", "thinking_tokens",
                                    "cost_usd", "attempts", "latency_ms")}

    if gen["abstained"]:
        log.info("abstained: llm found insufficient context")
        return _abstain("insufficient_context", retrieval_info, chunks, timings, req, gen_info, served_by)

    citations = _citations(chunks, gen["answer"])
    log.info("answered question", extra={
        "duration_ms": timings["total"], "top_score": top_score,
        "retrieved_doc_ids": sorted({c["doc_id"] for c in chunks}),
        "cited_refs": [c.ref for c in citations if c.cited_in_answer]})
    return AskResponse(request_id=request_id_var.get(), question=req.question, answer=gen["answer"],
                       abstained=False, abstention_reason=None, citations=citations,
                       contexts=chunks if req.include_contexts else None, retrieval=retrieval_info,
                       generation=gen_info, timings_ms=timings, served_by=served_by)
