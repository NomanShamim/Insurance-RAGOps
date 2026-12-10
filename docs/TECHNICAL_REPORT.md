# Technical report — Scalable RAG system with RAGOps (Insurance Policy QA)

MLOps Assignment 03. Every number in this report was measured on the deployed system. Result
files are linked next to each number. Where something was **not** run, the report says so.

**Test environment:** one Windows 11 laptop (8 logical CPUs, 8 GB RAM; Docker Desktop VM about
4 GB). Docker 29.4.1, Compose v5.1.3. Everything runs locally; there is **no public deployment**.

## 1. Architecture

Two independently deployable pipelines share one Qdrant cluster. The architecture diagram is in
`README.md` §1 (Mermaid; GitHub renders it).

* **Offline pipeline (ingestion).**
  `ingestion` → `doc-embedding` → Qdrant.
  * Parsing uses PyMuPDF; Tesseract OCR handles scanned pages (3 of the 5 PDFs are scanned).
  * Cleaning removes repeated headers/footers and page numbers, and rejoins hyphenated words.
  * Chunking is token-based and uses the embedding model's own tokenizer. It packs whole
    sentences, overlaps chunks by trailing sentences, and records page and section.
  * Each chunk is embedded with a contextual header: document title + section.
  * Duplicates are prevented by SHA-256 document IDs, deterministic point IDs and a
    completeness check. Stale versions of a re-uploaded file are replaced.
  * Files are processed by `INGEST_WORKERS` (2) parallel workers, and the service can be
    scaled with `--scale`.
* **Online pipeline (query).**
  `api` (gateway) → `retrieval` → `embedding` → Qdrant, then → `generation` → Gemini.
  * The online `embedding` service is a separate deployment from `doc-embedding`, built from
    the same image and model, so indexing cannot starve query embedding.
* **Embedding model:** `jinaai/jina-embeddings-v2-small-en` (open source, 512 dimensions), run
  through fastembed/ONNX. The same model and the same text normalisation
  (`common/text.py`) are used for indexing and querying.
* **LLM:** Gemini `gemini-2.5-flash` via `google-genai`, with thinking budget 0.
  * Per-attempt timeout 30 s; at most 3 attempts on 408/429/5xx/network errors.
  * A key or permission error returns HTTP 500 at once (no retry); an unreachable LLM after
    retries returns HTTP 503.
  * `LLM_MODE=simulated` is used only for infrastructure load tests.
* **Abstention** has two layers:
  1. a retrieval-score gate (`MIN_RELEVANCE_SCORE=0.75`, calibrated with retrieval-only probes);
  2. the LLM returns `INSUFFICIENT_CONTEXT` when the supplied excerpts do not answer the question.
* **Qdrant:** 3-node Raft cluster (v1.20.0). The collection has 3 shards × replication factor 2.
  Shard placement was verified, and point counts per node add up to 2 × the collection size.
  Storage is on persistent named volumes.
* **Load balancing:** nginx resolves the service name through Docker DNS every 5 s, so replicas
  added with `docker compose up --scale` join the round-robin automatically. Failed upstreams are
  retried on another replica (`proxy_next_upstream`).
* **Backpressure:** the gateway allows at most `MAX_INFLIGHT_REQUESTS` concurrent requests,
  with a queue timeout. Beyond that it returns HTTP 503 with `Retry-After`.
* **Observability.**
  * Every service exposes Prometheus metrics. Prometheus discovers all replicas through DNS
    service discovery.
  * Grafana has a provisioned dashboard with 37 panels.
  * Logs are structured JSON with a request ID propagated across services. Grafana Alloy ships
    them to Loki.
  * 4 alert rules are configured.
  * Secrets are scrubbed from logs, both by pattern and by exact configured value.

## 2. Dataset

* 5 UBL Insurers policy-wording PDFs, downloaded from the candidate URL on 2026-12-10, with
  SHA-256 hashes recorded in `data/policies/metadata.json`.
* **This is not confirmed to be the instructor-approved snapshot.** That confirmation is still
  outstanding.
* `evaluation/questions.json` holds 55 questions:

  | Category | Questions | Required minimum |
  |---|---|---|
  | Simple factual | 16 | 15 |
  | Complex and conditional | 11 | 10 |
  | Cross-document | 10 | 10 |
  | Exclusions and limitations | 6 | 5 |
  | Unanswerable | 6 | 5 |
  | Irrelevant | 6 | 5 |

  All 10 sample questions from the assignment are included.
* **The reference answers were drafted with an AI assistant from the extracted policy text. They
  have NOT yet been manually verified by a group member** (`verified_by: null`).

## 3. RAG evaluation — real Gemini, end to end (baseline)

Configuration: chunk 512 tokens, 10 % overlap, top-k 5, score gate 0.75. Generation model
`gemini-2.5-flash` (API version 001); judge model `gemini-3.5-flash-lite`. Files:
`evaluation/results/baseline/` (`per_question.jsonl`, `summary.json`, `summary.md`).

* 55 of 55 questions completed: 0 failed, 0 pending, 0 request errors, 0 judge errors.
* Metrics follow Ragas definitions, implemented in our own evaluator (`evaluation/metrics.py`):
  * faithfulness, answer relevancy and answer correctness are scored by one structured LLM-judge
    call per answered question;
  * context precision and recall are computed deterministically, against the reference source
    pages.

| Metric (43 answerable questions) | Value |
|---|---|
| Faithfulness | **1.00** |
| Answer relevancy | **0.709** |
| Context precision | **0.667** |
| Context recall | **0.746** |
| Answer correctness | **0.664** |
| Incorrect abstentions | **9 / 43 (20.9 %)** |
| Correct abstention — unanswerable | 6 / 6 |
| Correct abstention — irrelevant | 6 / 6 |
| Latency, client side | avg **3.44 s**, P50 2.42 s, P95 **9.49 s** |

| Category | Precision | Recall | Correctness |
|---|---|---|---|
| Simple factual (16) | 0.632 | 0.891 | 0.729 |
| Complex and conditional (11) | 0.589 | 0.750 | 0.612 |
| Cross-document (10) | 0.692 | 0.464 | 0.452 |
| Exclusions and limitations (6) | 0.858 | 0.822 | 0.939 |

**API usage**

* Generation: 50 calls, 135,214 input tokens and 6,810 output tokens. That is about $0.058 at
  paid-tier prices; the free tier used here is not billed.
* Judge: 34 calls, 96,474 input tokens and 21,808 output tokens.
* No HTTP 429 (rate-limit) responses were observed.

**Analysis**

* **The 9 incorrect abstentions are almost all retrieval misses.** In each case the model replied
  exactly `INSUFFICIENT_CONTEXT`, and all 9 had top retrieval scores of 0.83–0.89, so the score
  gate did not cause them.
  * In SF07 and SF08 the chunk that holds the answer was not retrieved. For SF08 the system
    retrieved the claim-documents list for a lost CNIC, not the benefit amount.
  * Declining in these cases is the faithful behaviour. We deliberately did **not** tune the
    prompt on the test set.
* **Context recall is measured per page**, so it overstates coverage when a page is split across
  chunks.
* **Faithfulness of 1.00 on every question is suspicious.** The judge, a small LLM, is probably
  lenient. Treat it as an upper bound.
* **Cross-document questions are the weak spot** (recall 0.46). Five chunks cannot cover two or
  three policies at once (see §4, top-k 10).

## 4. Parameter experiments (retrieval-only, measured; no LLM calls)

Three parameters were studied, in 7 configurations: chunk size, overlap and top-k. A sweep that
also scores generation would need about 300 additional Gemini calls; **it was not run** because
of free-tier quota and time. Files: `experiments/results/retrieval_comparison.md` / `.csv`,
`retrieval_sweeps.png`, `retrieval/*.json`, `monitoring/`.

| Config | Chunk | Overlap | k | Chunks | Precision | Recall | Cross-doc recall | Retrieval avg / P95 ms | Index wall s | Peak doc-embedding MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 256 | 10 % | 5 | 150 | 0.730 | 0.785 | 0.375 | 112 / 213 | 49.4 | 365 |
| **B (baseline)** | 512 | 10 % | 5 | 73 | 0.667 | 0.746 | 0.464 | 93 / 177 | reused* | – |
| C | 1024 | 10 % | 5 | 37 | 0.714 | 0.832 | 0.620 | 294 / 1571 | 90.8 | **794** |
| D | 512 | 0 % | 5 | 71 | 0.681 | 0.769 | 0.507 | 120 / 184 | 52.1 | 759† |
| E | 512 | 20 % | 5 | 81 | **0.791** | **0.852** | 0.654 | 94 / 150 | 67.3 | 789† |
| F | 512 | 10 % | 3 | 73 | 0.678 | 0.640 | 0.404 | 88 / 139 | reused* | – |
| G | 512 | 10 % | 10 | 73 | 0.646 | **0.912** | **0.693** | 114 / 208 | reused* | – |

\* The production collection was indexed earlier: 221 s wall time, sequentially, including OCR
of 20 scanned pages.
† The doc-embedding process keeps memory it has already allocated. Peaks measured after config
C therefore partly reflect C's high-water mark. Index times exclude OCR, because parsed text is
cached.

**Trade-offs**

* **Chunk size.**
  * 1024-token chunks give the best recall and cross-document recall, because each chunk carries
    more context.
  * They cost about 2× more embedding memory (794 MiB vs 365 MiB), the slowest indexing, and
    higher retrieval latency (the P95 includes slow outliers).
  * They also send about 2× more prompt tokens per LLM call, which means higher cost and
    latency (estimated, not measured).
  * 256-token chunks give better precision but the worst cross-document recall.
* **Overlap.** 20 % overlap was the best single change, with precision 0.79 and recall 0.85, for
  11 % more chunks. 0 % overlap was slightly better than 10 % on this corpus, so the overlap
  effect is not monotonic. With only 43 questions, small differences are within noise.
* **Top-k.** Recall rises steeply from 0.64 to 0.75 to 0.91 as k goes 3 → 5 → 10. Precision falls
  slightly, and the prompt grows about 2× at k=10.
  * The k=10 configuration should fix most incorrect abstentions and cross-document failures.
    This is a prediction from retrieval metrics only; it was not verified with the LLM.
* **Recommendation, to confirm with an LLM evaluation:** 512 tokens / 20 % overlap / k=10.
* **The relevance gate does not fully separate irrelevant questions.** In every configuration, at
  least one irrelevant question (IR05, about the weather) scores ≥ 0.763, just above the 0.75
  gate. For those, the LLM's `INSUFFICIENT_CONTEXT` is the second safety net; in the baseline
  it abstained correctly.

**Online availability during indexing (measured).**
* A probe sent `/ask` requests once per second throughout the sweep, using gate-rejected
  questions, so the full online path was exercised without LLM calls: **420 requests, 0 errors**.
* Latency was 123 ms on average when idle (P95 289 ms) and 190 ms during indexing (P95 374 ms),
  with one 6.1 s outlier. Indexing therefore did not interrupt the online pipeline; it added
  CPU contention on the shared laptop.
* The LLM call counter did not change during the sweep (54 before and after), which proves no
  Gemini calls were made.

**Failure found and fixed: 1024-token embedding memory**
(evidence: `experiments/results/failed_attempts/`)
1. **Attempt 1.** Indexing 1024-token chunks crashed `doc-embedding`, which restarted. All 5
   documents got HTTP 502 at stage `index`. Ingestion logged each failure and **did not crash**.
   * Cause: 2 parallel workers each sent batches of 16 long texts, and attention memory grows
     with the square of sequence length.
   * Fix: `doc-embedding` now uses `EMBED_INNER_BATCH=4` and `EMBED_MAX_CONCURRENCY=1`. The
     online embedding service is unchanged. After the fix, the 1024-token collection indexed
     5 of 5 documents with a peak of 794 MiB (limit 1 GiB).
2. **Attempt 2.** A Qdrant Raft consensus timeout (10 s) hit collection setup while two workers
   ran in parallel.
   * Fix: collection setup is serialised with a lock, the consensus timeout is 60 s, and setup
     gets up to 4 attempts with backoff.
3. **Attempt 3** completed all 7 configurations. The failed attempts are stored separately and
   are not used as results.

## 5. Load testing — SIMULATED LLM (infrastructure only)

The LLM was replaced by `LLM_MODE=simulated`, with about 1 s of fixed latency. Everything else
was real: gateway, nginx, embedding, retrieval and Qdrant. **These are NOT real Gemini
end-to-end results.**

* Tool: Locust, 60 s per workload; 1/2/4 replicas of api, retrieval, embedding and generation.
* Files: `load_testing/results/simulated/` (`summary.md`, `results.json`, `raw/` Locust CSVs,
  `scaling_comparison.png`, `resources.png`).

| Replicas | Users | Throughput (req/s) | Avg latency (ms) | P95 (ms) | Errors | CPU % (online services) | Memory MiB |
|---|---|---|---|---|---|---|---|
| 1 | 1 / 10 / 25 / 50 / 100 | 0.48 / 4.35 / 7.82 / 7.80 / 7.62 | 1114 / 1268 / 2148 / 5119 / 10711 | 1284 / 2400 / 2600 / 5600 / 12000 | 0 % | 50–123 | ~450–470 |
| 2 | 1 / 10 / 25 / 50 / 100 | 0.46 / 4.22 / 10.52 / 14.01 / 14.61 | 1234 / 1354 / 1353 / 2472 / 5185 | 1500 / 3900 / 2500 / 4700 / 8400 | 0 % | 25–201 | ~1010–1045 |
| 4 | 1 / 10 / 25 / 50 / 100 | 0.45 / 4.31 / 8.05 / 8.80 / 14.97 | 1297 / 1351 / 2075 / 3730 / 5326 | 2300 / 3500 / 6100 / 14000 / 12000 | 0 % | 116–363 | ~1490–1540 |

**Bottlenecks and scaling**

* **1 replica** saturates at about 7.8 req/s. Each generation replica allows 8 concurrent LLM
  calls, and with ~1 s simulated latency that caps throughput at about 8 req/s. Latency then
  grows linearly with queueing.
* **2 replicas** roughly double throughput (14–14.6 req/s), and halve average and P95 latency
  at 50–100 users.
* **4 replicas did not improve on 2.** They were worse at 25 and 50 users (P95 14 s at 50 users)
  and only matched 2 replicas at 100 users (~15 req/s).
  * Cause: CPU contention on one 8-CPU laptop. 16 online containers, 3 Qdrant nodes, the
    monitoring stack and Locust itself compete for the same cores. Embedding CPU rose to
    129 % (the busiest service).
  * Horizontal scaling only helps while host resources are free. On a real cluster the
    replicas would run on separate nodes.
* Each configuration was run once for 60 s, so run-to-run variance is not quantified.
* **No failures and no backpressure 503s** occurred up to 100 users.

**Real Gemini load test: NOT run.** It was not approved, because of free-tier quota.
* External LLM limits: the Gemini free tier enforces per-model RPM/RPD quotas.
* No 429 responses occurred during the 54 baseline calls; the exact quota was not measured.
* With real Gemini, the LLM's 2–10 s latency and the per-project rate limit become the
  dominant bottleneck, not the infrastructure.

## 6. Reliability and fault tolerance

**The automated suite (`tests/reliability/run_reliability.py`, 7 scenarios) and alert
verification (`tests/reliability/verify_alerts.py`) are implemented but have NOT been run yet.**
Evidence that does exist:

* **ServiceUnavailable alert** fired for real when `ingestion` was stopped
  (`tests/reliability/results/alert_ServiceUnavailable_ingestion_stopped.json`).
* **Invalid input** returns HTTP 422. **Irrelevant queries** are declined (6/6), and
  **unanswerable queries** are declined (6/6) — this is the "relevant context unavailable"
  scenario.
* **Ingestion failure handling.** A doc-embedding crash and a Qdrant consensus timeout were both
  logged with their stage and request ID, without crashing ingestion
  (`experiments/results/failed_attempts/`).
* **Duplicate prevention.** Re-ingesting the same PDFs returned `duplicate` 5/5 and the point
  count stayed at 73 (sweep logs).
* **Missing API key** produces a clear error (HTTP 502 when tested); bounded retries are
  implemented.

## 7. Limitations and improvements

* **Dataset.** The snapshot is not confirmed by the instructor, and the reference answers are
  not manually verified.
* **OCR quality.** OCR text loses table structure; Domestic pages 18–19 contain garbled Urdu.
* **Evaluator.** The judge is a small LLM: faithfulness is likely inflated and self-bias is
  possible. The score gate was calibrated on the evaluation questions themselves, which risks
  optimism. Page-level recall overstates coverage.
* **Missing runs.** No LLM-scored parameter sweep, no real Gemini load test, and the reliability
  suite has not been run.
* **Deployment.** Single laptop, so the scaling results are host-bound. Local only: no Live URL.
* **Improvements.**
  * Adopt k=10 with 20 % overlap, and confirm it with an LLM evaluation.
  * Add hybrid search and reranking for cross-document questions.
  * Add a semantic cache, to reduce cost and rate-limit pressure.
  * Use a stronger judge model, or human spot-checks.
  * Deploy on multiple nodes so scaling is not host-bound.
  * Use a CI regression gate on the evaluation metrics.
