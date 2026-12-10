# Insurance Policy Q&A — a Scalable RAG System with RAGOps

MLOps Assignment 03. This is a retrieval-augmented generation (RAG) system that answers questions about
**UBL Insurers policy wordings** (motor, home, personal accident, and domestic and international travel).
Every answer cites the source document and page. When the policies don't support an answer, the system abstains.

The project is built for operation rather than as a chatbot demo:

* two pipelines (offline ingestion and online querying) that deploy independently and share one Qdrant database
* a 3-node Qdrant cluster with sharding and replication
* stateless services that scale horizontally behind an Nginx load balancer
* Prometheus metrics, Grafana dashboards, centralized logs in Loki, and alert rules
* automated evaluation, parameter experiments, Locust load tests and fault-injection tests

The measured results are in **[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)**. The requirement-by-requirement
status is in **[docs/REQUIREMENTS_CHECKLIST.md](docs/REQUIREMENTS_CHECKLIST.md)**.

### Measured results at a glance (2026-12-10)

| What | Result | Files |
|---|---|---|
| Real Gemini evaluation, 55 questions (gen `gemini-2.5-flash`, judge `gemini-3.5-flash-lite`) | faithfulness 1.00, relevancy 0.709, context precision 0.667, recall 0.746, correctness 0.664; avg 3.44 s, P95 9.49 s; abstention 6/6 unanswerable, 6/6 irrelevant; **9/43 incorrect abstentions** | `evaluation/results/baseline/` |
| Parameter sweep: chunk size, overlap, top-k (7 configs, retrieval-only, no LLM) | best recall: k=10 (0.912); best precision: 20 % overlap (0.791); 1024-token chunks need ~794 MiB embedding memory | `experiments/results/retrieval_comparison.md`, `retrieval_sweeps.png` |
| Load test, **simulated LLM** (1/2/4 replicas × 1–100 users) | 0 errors; ~7.8 → ~14.6 req/s from 1 → 2 replicas; 4 replicas limited by laptop CPU contention | `load_testing/results/simulated/` |
| Online availability during indexing | 420 requests, 0 errors | `experiments/results/online_during_indexing.json` |

**Not yet done:**
* reliability suite and alert verification;
* LLM-scored sweep and real-Gemini load test;
* manual verification of the reference answers;
* instructor confirmation of the dataset snapshot.

**Dataset caveat:** the PDFs were downloaded on 2026-12-10 and are **not confirmed** to be the
instructor-approved snapshot. The reference answers were drafted with AI assistance and **have not
yet been verified by a group member**.

---

## 1. Architecture

```mermaid
flowchart LR
    subgraph OFF["Offline pipeline — ingestion"]
        PDF["Policy PDFs<br/>data/policies"] --> ING["ingestion<br/>parse → OCR → clean → chunk"]
        ING -->|REST /embed| DEMB["doc-embedding<br/>(jina-embeddings-v2-small-en)"]
        ING -->|upsert vectors + metadata| LB
    end

    subgraph ON["Online pipeline — query processing"]
        U["User / client"] -->|POST /ask :8080| LB
        LB --> API["api gateway<br/>(replicas)"]
        API -->|/retrieve| LB
        LB --> RET["retrieval<br/>(replicas)"]
        RET -->|/embed| LB
        LB --> QEMB["embedding<br/>(replicas, same model)"]
        API -->|/generate| LB
        LB --> GEN["generation<br/>(replicas)"]
        GEN -->|HTTPS| GEM["Google Gemini API"]
    end

    LB["Nginx load balancer"] --> Q1[("qdrant1")]
    LB --> Q2[("qdrant2")]
    LB --> Q3[("qdrant3")]
    Q1 <-. raft / p2p .-> Q2
    Q2 <-. raft / p2p .-> Q3

    subgraph MON["Monitoring stack (independent)"]
        PROM["Prometheus<br/>+ alert rules"] --> GRAF["Grafana"]
        ALLOY["Grafana Alloy"] --> LOKI["Loki"] --> GRAF
    end
    PROM -. scrapes /metrics .-> API & RET & QEMB & GEN & ING & DEMB & Q1
    ALLOY -. container stdout (JSON logs) .-> ON & OFF
```

| Service | Role | Scaling strategy | Exposed port |
|---|---|---|---|
| `loadbalancer` (Nginx) | Round-robin across replicas, re-resolves Docker DNS every 5 s, retries a failed connection on another replica | — | 8080 (API), 8090 (ingestion), 127.0.0.1:6333 (Qdrant) |
| `api` | API gateway: orchestrates retrieval → abstention check → generation; backpressure (503 + `Retry-After`) | replicas (`--scale api=N`) | via 8080 |
| `retrieval` | Embeds the query (through `embedding`), searches Qdrant, exports Qdrant statistics | replicas | internal |
| `embedding` | Query embedding service (online) | replicas | internal |
| `generation` | Builds the grounded prompt and calls Gemini with timeouts, bounded retries, token and cost metrics | replicas | internal |
| `ingestion` | Offline pipeline: parse/OCR, clean, chunk, embed, index; dedupe; incremental | replicas ("multiple workers") | via 8090 |
| `doc-embedding` | Document embedding service (offline). Same image and model as `embedding`, so ingestion load doesn't slow queries | replicas | internal |
| `qdrant1-3` | Qdrant cluster: **3 shards × replication factor 2**, persistent named volumes | sharding + replication | — |
| `prometheus`, `grafana`, `loki`, `alloy` | Monitoring stack | independent deployment | 9090, 3000, 3100 |
| `evaluation` (profile `tools`) | Evaluation and experiment runner (parallel workers) | `EVAL_WORKERS` | — |

Services talk to each other only over **REST through the load balancer**. Every request carries an
`X-Request-ID`, so you can follow one question across all services in Loki.

### Design decisions

* **Embedding model:** `jinaai/jina-embeddings-v2-small-en` (open source, Apache-2.0, 512-dim, 8192-token context).
  It runs on CPU through ONNX Runtime ([fastembed](https://github.com/qdrant/fastembed)), which needs about 160–230 MB RAM
  per replica instead of more than 1 GB with PyTorch. The long context means the 1,024-token chunk experiment
  embeds whole chunks without truncation. Chunk sizes are counted with this model's own tokenizer.
* **Same preprocessing for indexing and queries:** both paths call `common/text.py::normalize_for_embedding`
  and use the same model image.
* **OCR:** three of the five PDFs (Home, Motor, Personal Accident) are scanned images with no text layer.
  The ingestion service falls back to **Tesseract OCR** for pages with no extractable text.
* **Abstention** happens in two layers:
  1. If the best retrieved chunk scores below `MIN_RELEVANCE_SCORE` (0.75, calibrated with
     `evaluation/retrieval_probe.py`), the system answers "cannot answer" without calling the LLM.
  2. Otherwise the prompt tells Gemini to answer only from the excerpts and to return `INSUFFICIENT_CONTEXT`
     when they don't support an answer.
* **Duplicate prevention:** the document ID is the SHA-256 of the file content, and point IDs are
  `uuid5(doc_id, chunk_index)`. Re-uploads, even under a different name, are detected and skipped. Upserts are
  idempotent, so concurrent ingestion workers can't create duplicates. A file with the same name and new
  content replaces the old version.

---

## 2. Repository structure

```
api/                 API gateway (FastAPI) + Dockerfile
retrieval/app/       retrieval service
generation/app/      generation service (prompt construction, Gemini client)
embedding/app/       embedding service (used as `embedding` and `doc-embedding`)
ingestion/app/       offline pipeline: parser (PyMuPDF + OCR), cleaner, chunker, indexer, REST API
common/              shared: JSON logging + request IDs, Prometheus middleware, resilient HTTP client, text normalisation
loadbalancer/        nginx.conf
monitoring/          prometheus.yml, alerts.yml, loki-config.yml, alloy-config.alloy, grafana/ (provisioning + dashboard)
data/policies/       the 5 policy PDFs + metadata.json (source, SHA-256)
data/extracted_text/ text the pipeline extracted per page (for checking reference answers)
evaluation/          questions.json (55 Qs), evaluate.py, metrics.py, retrieval_probe.py, results/
experiments/         run_experiments.py, plot_results.py, results/
load_testing/        locustfile.py, run_load_tests.py, plot_results.py, results/
tests/               unit tests + reliability/ (fault injection + alert verification) and their results
docs/                TECHNICAL_REPORT.md, REQUIREMENTS_CHECKLIST.md
docker-compose.yml   the complete system
```

---

## 3. Prerequisites

| Requirement | Notes |
|---|---|
| Docker Desktop (Windows, WSL2 backend) with Docker Compose v2 | Give Docker **at least 4 GB RAM** (Settings → Resources). The full stack uses about 2.2 GB when idle. |
| Google Gemini API key | Create one at <https://aistudio.google.com/apikey>. Only the `generation` and `evaluation` containers receive it. |
| Python 3.11 + virtual environment | Needed only for host-side tools: Locust, reliability tests, plots and unit tests. |
| ~5 GB free disk | For the images (the embedding image includes the model) and volumes. |

## 4. Installation and configuration (PowerShell)

```powershell
git clone <this-repo> Insurance-RAGOps
cd Insurance-RAGOps

# 1. Secrets and settings
Copy-Item .env.example .env
notepad .env          # set GEMINI_API_KEY=... and GRAFANA_ADMIN_PASSWORD=...

# 2. Host-side tools (optional: load tests, reliability tests, plots, unit tests)
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

`.env` is listed in `.gitignore` and is never committed. Logs are scrubbed of anything that looks like an API key.

## 5. Deployment

```powershell
docker compose up --build -d
docker compose ps                      # all services should be "healthy" after about a minute
```

The first time you deploy, index the policy documents. This is incremental: later runs index only new or changed PDFs.

```powershell
Invoke-RestMethod -Method Post http://localhost:8090/ingest/directory -ContentType application/json -Body '{}'
```

The first run took 221 s (measured), most of it OCR on 20 scanned pages. Parsed text is cached in the
`ingestion_cache` volume.

Stop and clean up:

```powershell
docker compose stop                    # stop, keep data
docker compose down                    # remove containers, keep volumes (Qdrant data persists)
docker compose down -v                 # remove everything, including the vector database
```

### Local access

| What | URL |
|---|---|
| API docs (Swagger UI) | <http://localhost:8080/docs> |
| Ingestion API docs | <http://localhost:8090/docs> |
| Grafana dashboard *Insurance RAG – RAGOps overview* | <http://localhost:3000> (user `admin`, password from `.env`) |
| Prometheus (targets, alerts) | <http://localhost:9090/targets>, <http://localhost:9090/alerts> |
| Loki (through Grafana → Explore → Loki) | <http://localhost:3000/explore> |
| Qdrant dashboard | <http://localhost:6333/dashboard> |

> **Live URL:** this deployment runs locally on a laptop, so there is no public URL. The URLs above are for
> the live demonstration. To expose Grafana publicly you would need to deploy the same Compose file to a
> cloud VM or use a tunnel. That hasn't been done.

---

## 6. API

### `POST /ask` (port 8080)

```powershell
$body = @{ question = "Does motor insurance cover damage caused by flooding?" } | ConvertTo-Json
Invoke-RestMethod -Method Post http://localhost:8080/ask -ContentType application/json -Body $body
```

Request fields: `question` (3–1000 chars). Optional: `top_k` (1–20), `collection`, and `include_contexts`
(returns the retrieved chunk texts; used by the evaluation).

Response (abridged):

```json
{
  "request_id": "5f0c...",
  "answer": "Yes. Section I of the Private Car Policy covers loss or damage caused by flood ... [1]",
  "abstained": false,
  "abstention_reason": null,
  "citations": [{"ref": 1, "doc_name": "Motor-Insurance-Policy-Wording.pdf", "page_start": 1, "page_end": 1,
                 "section": "SECTION 1 - LOSS OR DAMAGE", "score": 0.87, "cited_in_answer": true}],
  "retrieval": {"num_chunks": 5, "top_score": 0.87, "embedding_ms": 18.0, "qdrant_ms": 9.1},
  "generation": {"model": "gemini-2.5-flash", "input_tokens": 2400, "output_tokens": 80, "cost_usd": 0.0009},
  "timings_ms": {"retrieval": 35.2, "generation": 1450.3, "total": 1486.0},
  "served_by": {"api": "c1f...", "retrieval": "9ab...", "embedding": "77e...", "generation": "d29..."}
}
```

| Status | Meaning |
|---|---|
| 200 | Answer, or abstention (`abstained: true`, with reason `low_retrieval_score` or `insufficient_context`) |
| 422 | Invalid input |
| 404 | Unknown collection |
| 502 | Configuration error in generation, such as a missing or invalid `GEMINI_API_KEY` (the message says which) |
| 503 | A dependency is unavailable (for example the LLM after bounded retries), or the replica is saturated (`Retry-After: 2`) |

Other endpoints: `GET /health` (liveness), `GET /health/deep` (checks retrieval and generation), `GET /metrics`.

### Ingestion API (port 8090)

| Endpoint | Purpose |
|---|---|
| `POST /ingest/upload` (multipart `file`) | Index one PDF. Returns `201 indexed`, `200 duplicate`, `415/422 invalid` or `503 failed` |
| `POST /ingest/directory` `{collection?, chunk_size?, chunk_overlap?}` | Incremental scan of `data/policies` |
| `GET /documents?collection=` | List indexed documents and the point count |

```powershell
curl.exe -F "file=@data/policies/Motor-Insurance-Policy-Wording.pdf" http://localhost:8090/ingest/upload
```

Each chunk is stored in Qdrant with this metadata: `doc_id` (SHA-256), `doc_name`, `doc_title`, `chunk_id`,
`chunk_index`, `total_chunks`, `page_start`, `page_end`, `section` (detected heading), `ocr`, `tokens`,
`chunk_size`, `chunk_overlap` and `indexed_at`.

---

## 7. Scaling and load balancing

```powershell
# scale the online services independently (Nginx and Prometheus discover new replicas automatically)
docker compose up -d --no-recreate --scale api=2 --scale retrieval=2 --scale embedding=2 --scale generation=2
# more ingestion workers
docker compose up -d --no-recreate --scale ingestion=2 --scale doc-embedding=2
# deploy or update one part without touching the others
docker compose up -d --no-deps --build ingestion
docker compose up -d prometheus grafana loki alloy        # monitoring stack on its own
```

`served_by` in every `/ask` response shows which replica handled each stage.

**Qdrant cluster:** `qdrant1` starts the Raft cluster and `qdrant2`/`qdrant3` join it with `--bootstrap`.
The ingestion service creates collections with `shard_number=3`, `replication_factor=2` and
`write_consistency_factor=1`, so every shard lives on two nodes and any **one** node can fail.

```powershell
Invoke-RestMethod http://localhost:6333/cluster                                  # 3 peers
Invoke-RestMethod http://localhost:6333/collections/insurance_policies/cluster   # shard placement
```

---

## 8. Monitoring, logging and alerts

**Metrics:** every service exposes `/metrics`. Prometheus finds all replicas through DNS service discovery.
The Grafana dashboard (provisioned automatically) shows:

| Requirement | Metric / panel |
|---|---|
| Request throughput | `rate(http_requests_total{service="api",path="/ask"})` |
| End-to-end, P50/P95/P99 latency | `rag_query_latency_seconds` histogram |
| Embedding / retrieval / LLM latency | `embedding_latency_seconds`, `retrieval_latency_seconds`, `qdrant_query_latency_seconds`, `llm_generation_latency_seconds` |
| Error rate | share of 5xx in `http_requests_total` |
| CPU and memory per service | `process_cpu_seconds_total`, `process_resident_memory_bytes` (per replica), Qdrant `memory_resident_bytes` |
| Token consumption | `llm_tokens_total{type=input|output|thinking}` |
| Ingestion throughput | `rate(ingestion_chunks_total)`, `ingestion_last_chunks_per_second`, `ingestion_documents_total{status}` |
| Qdrant vector count, query latency, storage | `qdrant_collection_vectors`, `qdrant_query_latency_seconds`, `qdrant_collection_storage_bytes`, plus native `collection_points`, `collection_active_replicas_min` |
| Estimated LLM cost | `llm_cost_usd_total`, computed from tokens × `LLM_PRICE_*_PER_1M` in `.env` (an estimate; check current Gemini pricing) |
| Retrieval statistics / abstentions | `retrieval_top_score`, `retrieval_results_count`, `rag_abstentions_total{reason}` |

**Logs:** every service writes one JSON object per line, with `timestamp`, `level`, `service`,
`request_id`, `message`, `duration_ms`, errors, `retrieved_doc_ids` / `retrieved_chunk_ids`, and LLM failure
fields (`llm_failure`, `llm_error_code`, `attempts`). Grafana Alloy ships container output to Loki.
Example LogQL queries (Grafana → Explore → Loki):

```logql
{compose_service="api"} | json | request_id="<id from a response>"
{compose_service=~".+"} | json | request_id="<id>"            # one request across all services
{compose_service=~".+"} | json | level="error"
{compose_service="generation"} | json | llm_failure="true"
{compose_service="ingestion"} | json | message="invalid document rejected"
```

**Alerts** (`monitoring/alerts.yml`, visible at <http://localhost:9090/alerts> and in Grafana → Alerting):

| Alert | Condition |
|---|---|
| `HighQueryLatency` | P95 `/ask` latency > 8 s for 1 min |
| `HighErrorRate` | > 5 % of `/ask` requests return 5xx for 1 min |
| `ServiceUnavailable` | any scrape target down, or an online service with no healthy replica, for 30 s |
| `LLMApiFailures` | > 3 failed Gemini calls in 5 min |

To check that the alerts work, run `tests/reliability/verify_alerts.py`. It triggers each alert with a real fault.

---

## 9. Dataset

The data is the five PDFs listed at <https://ublinsurers.com/media/policy-wordings>, downloaded on 2026-12-10
with their original filenames into `data/policies/`. `data/policies/metadata.json` records each file's URL,
SHA-256, page count and whether it has a text layer.

> ⚠️ The assignment asks every group to use the *instructor-approved snapshot*. This snapshot was taken directly
> from the candidate URL. It **has not been confirmed** to be the approved snapshot. Compare the SHA-256 values
> with the instructor's copy.

The source site couldn't be resolved by the local DNS resolver, but it resolved through public DNS
(the download used `curl --resolve`).

## 10. Evaluation

* `evaluation/questions.json` has **55 questions**: 16 simple factual, 11 complex/conditional, 10 cross-document,
  6 exclusions/limitations, 6 unanswerable and 6 irrelevant. It includes all 10 sample questions from the assignment.
  Each answerable question has a reference answer and its source pages. These were drafted from the extracted text
  (`data/extracted_text/`) and **must be checked by a group member** against the PDFs. When that's done, fill in
  `verified_by`.
* `evaluation/evaluate.py` sends each question to `/ask` (2 parallel workers by default), measures latency and
  scores the answers. `evaluation/metrics.py` is a **Ragas-equivalent** implementation:

| Metric | How it is computed |
|---|---|
| Faithfulness | Gemini splits the answer into claims and checks each against the retrieved context. Score = supported / total (Ragas definition) |
| Answer relevancy | Gemini writes 3 questions from the answer; score = mean cosine similarity to the real question (0 if the answer is non-committal) |
| Answer correctness | 0.75 × claim-level F1 against the reference + 0.25 × answer–reference cosine similarity (Ragas weighting) |
| Context precision | Average precision of the ranked chunks. A chunk is relevant if it overlaps a reference (document, page). No LLM involved |
| Context recall | Share of reference (document, page) evidence units covered by retrieved chunks. No LLM involved |
| Latency | Measured client-side and from the server's own `timings_ms` |
| Abstention | Scored **separately** for unanswerable and irrelevant questions. False abstentions on answerable questions are also reported |

This approach was chosen over the Ragas library because Ragas makes about 6–10 judge calls per question, which
would exceed typical Gemini quotas across seven experiment configurations. Here each answered question costs
**one** structured judge call. The trade-off: the judge model is the same model family as the generator, which
can favour its own answers (see the report).

```powershell
docker compose --profile tools run --rm evaluation python evaluation/evaluate.py --label baseline
docker compose --profile tools run --rm evaluation python evaluation/retrieval_probe.py --top-k 5   # no LLM
```

## 11. Experiments

`experiments/run_experiments.py` changes one parameter at a time around a baseline of 512 tokens, 10 % overlap
and top-k 5. It tests **chunk size** (256 / 512 / 1,024), **overlap** (0 / 10 / 20 %) and **top-k** (3 / 5 / 10),
which makes 7 configurations. Each chunking setup is indexed into its own collection through the ingestion API.
`experiments/plot_results.py` writes `comparison.md` and the graphs.

```powershell
docker compose --profile tools run --rm evaluation python experiments/run_experiments.py
docker compose --profile tools run --rm evaluation python experiments/plot_results.py
```

## 12. Load testing

```powershell
# infrastructure test with the SIMULATED LLM (no Gemini cost): 1/2/4 replicas x 1/10/25/50/100 users
.\.venv\Scripts\python load_testing\run_load_tests.py --mode simulated
.\.venv\Scripts\python load_testing\plot_results.py --mode simulated
# small real end-to-end run with Gemini (reported separately)
.\.venv\Scripts\python load_testing\run_load_tests.py --mode gemini --replicas 1 --users 1 10 --duration 60
# interactive Locust UI
.\.venv\Scripts\python -m locust -f load_testing/locustfile.py --host http://localhost:8080
```

Simulated-LLM results are labelled **SIMULATED** and kept in `load_testing/results/simulated/`, separate from real
Gemini results in `load_testing/results/gemini/`.

## 13. Reliability tests

```powershell
.\.venv\Scripts\python tests\reliability\run_reliability.py     # all scenarios -> tests/reliability/results/
.\.venv\Scripts\python tests\reliability\verify_alerts.py
.\.venv\Scripts\python -m pytest tests -q                       # unit tests
```

Scenarios: embedding replica failure, Qdrant node failure (one node, then two), LLM API unavailable, invalid
uploads, duplicate uploads, high load (load balancing and backpressure), queries during ingestion,
persistence across Qdrant restarts, and abstention.
