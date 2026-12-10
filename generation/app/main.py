"""Generation service: build a grounded prompt and call Gemini.

Stateless -> scale with `docker compose up -d --scale generation=N`.
"""
import asyncio
import os

from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram
from pydantic import BaseModel, Field

from common.logging_setup import setup_logging
from common.observability import LATENCY_BUCKETS, instrument
from common.settings import env_float, env_int, env_str

from .llm import LLMClient, LLMConfigError, LLMUnavailableError
from .prompts import ABSTAIN_TOKEN, SYSTEM_INSTRUCTION, build_prompt

SERVICE = "generation"
log = setup_logging(SERVICE, env_str("LOG_LEVEL", "INFO"))

# Estimated USD price per 1M tokens (configurable; see README "Cost estimation").
PRICE_IN = env_float("LLM_PRICE_INPUT_PER_1M", 0.30)
PRICE_OUT = env_float("LLM_PRICE_OUTPUT_PER_1M", 2.50)
MAX_CONCURRENCY = env_int("LLM_MAX_CONCURRENCY", 8)
HOSTNAME = os.getenv("HOSTNAME", "local")

LLM_LATENCY = Histogram("llm_generation_latency_seconds", "LLM call latency incl. retries",
                        ["model", "mode"], buckets=LATENCY_BUCKETS)
LLM_REQUESTS = Counter("llm_requests_total", "LLM calls by outcome", ["model", "mode", "outcome"])
LLM_RETRIES = Counter("llm_retries_total", "Extra LLM attempts caused by transient failures", ["model"])
LLM_TOKENS = Counter("llm_tokens_total", "Tokens consumed", ["model", "mode", "type"])
LLM_COST = Counter("llm_cost_usd_total", "Estimated LLM API cost in USD", ["model"])

llm = LLMClient()
semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

app = FastAPI(title="Generation service", version="1.0.0")
instrument(app, SERVICE)


class Context(BaseModel):
    text: str
    doc_name: str
    page_start: int
    page_end: int
    section: str | None = None


class GenerateRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    contexts: list[Context] = Field(..., min_length=1, max_length=20)


class GenerateResponse(BaseModel):
    answer: str
    abstained: bool
    model: str
    mode: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    cost_usd: float
    attempts: int
    latency_ms: float
    replica: str


@app.get("/health")
def health():
    configured = llm.mode == "simulated" or llm.client is not None
    return {"status": "ok" if configured else "degraded", "service": SERVICE, "mode": llm.mode,
            "model": llm.model_label, "llm_configured": configured, "replica": HOSTNAME}


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    prompt = build_prompt(req.question, [c.model_dump() for c in req.contexts])
    model = llm.model_label
    async with semaphore:  # bounds concurrent calls per replica (protects the API rate limit)
        try:
            res = await llm.generate(SYSTEM_INSTRUCTION, prompt)
        except LLMConfigError as exc:
            LLM_REQUESTS.labels(model, llm.mode, "config_error").inc()
            log.error("llm configuration error", extra={"error": str(exc)[:300], "llm_failure": True})
            raise HTTPException(500, str(exc)) from exc
        except LLMUnavailableError as exc:
            LLM_REQUESTS.labels(model, llm.mode, "unavailable").inc()
            LLM_RETRIES.labels(model).inc(exc.attempts - 1)
            log.error("llm unavailable after retries", extra={
                "error": str(exc), "attempts": exc.attempts, "llm_error_code": exc.last_code,
                "llm_failure": True})
            raise HTTPException(503, f"LLM API unavailable after {exc.attempts} attempts; please retry later") from exc

    cost = 0.0 if llm.mode == "simulated" else (
        res.input_tokens * PRICE_IN + (res.output_tokens + res.thinking_tokens) * PRICE_OUT) / 1e6
    LLM_REQUESTS.labels(model, llm.mode, "success").inc()
    LLM_RETRIES.labels(model).inc(res.attempts - 1)
    LLM_LATENCY.labels(model, llm.mode).observe(res.latency_s)
    LLM_TOKENS.labels(model, llm.mode, "input").inc(res.input_tokens)
    LLM_TOKENS.labels(model, llm.mode, "output").inc(res.output_tokens)
    LLM_TOKENS.labels(model, llm.mode, "thinking").inc(res.thinking_tokens)
    LLM_COST.labels(model).inc(cost)

    abstained = res.text.strip().upper().startswith(ABSTAIN_TOKEN) or not res.text.strip()
    log.info("generated answer", extra={
        "model": model, "mode": llm.mode, "abstained": abstained, "attempts": res.attempts,
        "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
        "thinking_tokens": res.thinking_tokens, "cost_usd": round(cost, 6),
        "duration_ms": round(res.latency_s * 1000, 1)})
    return GenerateResponse(answer=res.text, abstained=abstained, model=model, mode=llm.mode,
                            input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                            thinking_tokens=res.thinking_tokens, cost_usd=round(cost, 8),
                            attempts=res.attempts, latency_ms=round(res.latency_s * 1000, 1),
                            replica=HOSTNAME)
