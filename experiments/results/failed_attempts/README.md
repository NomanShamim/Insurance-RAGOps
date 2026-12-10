# Failed retrieval-only sweep attempts (kept as evidence, NOT used as results)

The valid retrieval-only results are in `../retrieval/` and `../retrieval_summary.json`
(the third, complete run). These two earlier attempts are kept unchanged because their
failures are findings about the system.

| Attempt | Started (UTC) | Reached | Failure | Fix |
|---|---|---|---|---|
| 1 | 2026-12-10 17:56 | A (256) and B (512) probed; indexing C (1024) failed | all 5 documents failed at stage `index`: `502 Bad Gateway` from `doc-embedding` (`/embed`). The doc-embedding container crashed and restarted (RestartCount 1, restarted 17:59:13) while embedding 1024-token chunks: 2 parallel ingestion workers x batches of 16 long texts with no inner batching. Docker reported `OOMKilled=false`, so the memory cause is inferred from timing and request size, not confirmed by the kernel flag. | `doc-embedding` bounded: `EMBED_INNER_BATCH=4`, `EMBED_MAX_CONCURRENCY=1` (online `embedding` unchanged). |
| 2 | 2026-12-10 18:01 | A, B, C probed (C = 1024 indexed 5/5, 37 chunks); indexing D (512, 0 %) failed | 1 of 5 documents (Domestic) failed at stage `qdrant`: `Waiting for consensus operation commit failed. Timeout set at: 10 seconds` during collection setup while 2 workers ran in parallel on the 3-node Raft cluster. The other 4 documents were indexed; the ingestion service stayed up. | collection setup serialised with a lock, consensus timeout 60 s, bounded retry (4 attempts, exponential backoff). |

Files:
* `attempt1_*/console.log`, `attempt2_*/console.log` - console output of each run.
* `attempt2_*/retrieval/*.json`, `attempt2_*/retrieval_summary.json` - per-config probe output of
  attempt 2 (no latency fields yet). Attempt 1's per-config files were overwritten by attempt 2
  (same file names); attempt 1's A/B numbers survive only in its console log.
* `ingestion_error_logs.jsonl` - the structured error logs the ingestion service wrote for both failures.
