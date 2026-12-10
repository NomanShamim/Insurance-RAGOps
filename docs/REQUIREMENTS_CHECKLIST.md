# Requirements checklist — MLOps Assignment 03 (RAGOps)

Status rules:

* **PASS** — demonstrated by a run whose output is saved in the repository.
* **PARTIAL** — implemented, but only partly demonstrated, or a caveat applies.
* **PENDING** — implemented, but not executed.
* **BLOCKED** — depends on something outside the project.

Code inspection alone never earns a PASS. Audit date: 2026-12-10.

**The assignment is NOT 100 % complete.** The remaining items are listed at the end.

## 2. Technology

| Requirement | Evidence | Status |
|---|---|---|
| Qdrant | 3-node v1.20.0 cluster; 3 peers; collection green, 73 points | PASS |
| Open-source embedding model | `jinaai/jina-embeddings-v2-small-en` via fastembed; same model for indexing and queries | PASS |
| LLM API | Gemini `gemini-2.5-flash`; 50 real generation calls in the baseline (`evaluation/results/baseline/`) | PASS |
| FastAPI | all services; gateway `/ask`, `/health`, `/health/deep`, `/docs` | PASS |
| Docker / Compose | `docker compose config` valid; all 14 services up and healthy | PASS |
| Prometheus + Grafana | 11/11 targets up, 4 rules loaded, Grafana healthy with 37-panel dashboard | PASS |
| Loki | log query succeeds; 15 compose services indexed | PASS |
| Locust | simulated-LLM matrix run (`load_testing/results/simulated/`) | PASS |
| Ragas-equivalent evaluation | `evaluation/metrics.py`, `evaluate.py`; baseline run 55/55 | PASS |

## 3. Pipelines

| Requirement | Evidence | Status |
|---|---|---|
| Parse, clean, preprocess (with OCR) | 5 PDFs indexed (3 scanned, OCR); 9/9 unit tests pass | PASS |
| Chunk + embed (open-source) | 73 / 150 / 37 / 71 / 81 chunks for the experiment collections | PASS |
| Metadata: document ID, page, section | Qdrant payload; returned as citations | PASS |
| Index without interrupting online pipeline | 420 `/ask` probes during indexing: 0 errors; avg 190 ms vs 123 ms idle (`experiments/results/online_during_indexing.json`) | PASS |
| Prevent duplicate indexing | re-ingest gave `duplicate` 5/5; count stayed 73 (`experiments/results/monitoring/sweep_console.log`) | PASS |
| Handle and log ingestion failures | 502 and consensus-timeout failures logged per document, service stayed up (`experiments/results/failed_attempts/`). The invalid-file scenario has not been run. | PARTIAL |
| Query → embedding → retrieval → prompt → LLM with citations | baseline answers carry `[n]` citations and a `citations[]` list | PASS |
| Abstain when information is unavailable | unanswerable 6/6, irrelevant 6/6; but 9/43 incorrect abstentions | PASS (with incorrect-abstention caveat) |
| Record time, errors, retrieval statistics | Prometheus metrics and JSON logs (request ID, doc IDs) | PASS |

## 4. Dataset

| Requirement | Status |
|---|---|
| UBL policy wordings (5 PDFs, SHA-256 recorded) | PARTIAL |
| Instructor-approved snapshot | **BLOCKED** — awaiting instructor confirmation |

## 5. Scalability and deployment

| Requirement | Evidence | Status |
|---|---|---|
| Independent horizontal scaling + load balancing | 1/2/4 replicas via `--scale`, nginx DNS round-robin; 2 replicas ≈ 1.9× throughput | PASS (simulated LLM) |
| Ingestion: multiple workers | `INGEST_WORKERS=2` used in the sweeps; `--scale ingestion` supported but not load-tested | PARTIAL |
| Evaluation: parallel workers | `EVAL_WORKERS` implemented; baseline ran with 1 (free-tier quota) | PARTIAL |
| Qdrant sharding + replication | 3 shards × RF 2; per-node points 47+49+50 = 2×73 | PASS |
| Persistent Qdrant storage | named volumes; data survived all redeploys. Explicit restart test not run. | PARTIAL |
| Qdrant node failure tolerance | not executed | PENDING |
| REST communication | all inter-service calls REST | PASS |
| Health checks, timeouts, bounded retries | healthchecks active; retries seen working (1 Gemini retry; ingestion retries). LLM-down scenario not run. | PARTIAL |
| Secure key management | `.env` git-ignored; key never printed; redaction unit test passes | PASS |
| `docker compose up --build -d` | executed successfully | PASS |

## 6. Monitoring and logging

| Requirement | Status |
|---|---|
| Throughput; P50/P95/P99 latency; stage latencies; error rate; CPU/memory; tokens; cost; ingestion throughput; Qdrant statistics | PASS — metrics exported and scraped; dashboard provisioned |
| Structured logs (timestamp, service, request ID, durations, errors, doc IDs, LLM failures) | PASS |
| No credentials in logs | PASS |
| ≥ 3 alerts | **PARTIAL**: 4 rules configured. Only ServiceUnavailable was observed firing; HighLatency, HighErrorRate and LLMApiFailures have not been triggered (`verify_alerts.py` not run). |

## 7. Evaluation

| Requirement | Status |
|---|---|
| ≥ 50 questions, 6 categories (55: 16/11/10/6/6/6) | PASS |
| Manually verified reference answers | **PENDING — drafted with AI assistance, NOT manually verified** |
| Faithfulness, relevancy, precision, recall, correctness, latency | PASS: 1.00 / 0.709 / 0.667 / 0.746 / 0.664; average 3.44 s, P95 9.49 s |
| Abstention evaluated separately | PASS (6/6, 6/6; 9/43 incorrect abstentions reported) |
| ≥ 3 parameters investigated | **PARTIAL**: 7 configurations measured on retrieval quality, latency, memory and indexing time; the LLM-scored sweep was not run (quota) |

## 8. Load testing

| Requirement | Status |
|---|---|
| 1/2/4 replicas × 1/10/25/50/100 users; throughput, latency, errors, CPU, memory, graphs | PASS (simulated LLM) |
| Simulated results reported separately | PASS |
| Real Gemini load test / measured rate limits | **PENDING** (not approved, because of quota) |

## 9. Reliability (`tests/reliability/run_reliability.py` not executed)

| Scenario | Status |
|---|---|
| Embedding replica fails | PENDING |
| Qdrant node fails | PENDING |
| LLM API unavailable | PENDING |
| Invalid document | PENDING |
| Duplicate document | PASS (incidental evidence from the sweep) |
| High concurrent load | PASS (100 users, 0 errors, simulated LLM); backpressure 503 not triggered |
| Relevant context unavailable | PASS (unanswerable and irrelevant questions, 12/12 abstained) |

## 10. Submission

| Item | Status |
|---|---|
| Source, Dockerfiles, Compose, architecture diagram (README Mermaid) | PASS |
| README (install, deploy, API, dataset, evaluation) | PASS |
| Load-test and evaluation scripts + results | PASS |
| Technical report (`docs/TECHNICAL_REPORT.md`) | PASS |
| GitHub repository | PENDING — no git repository initialised yet |
| Live URL | **BLOCKED** — local deployment only |
| Live demonstration | PENDING (by the group) |

## Remaining incomplete items

1. Reliability suite: embedding failure, Qdrant node failure, LLM down, invalid document.
2. Alert verification for the other 3 rules.
3. LLM-scored parameter sweep.
4. Real Gemini load test.
5. Manual verification of the reference answers.
6. Instructor dataset confirmation.
7. GitHub push.
8. Live URL.
