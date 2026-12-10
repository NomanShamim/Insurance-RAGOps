# Retrieval-only parameter sweep (measured, no LLM calls)

Context precision/recall over the 43 answerable questions (page-level relevance against the
reference sources). Latency = client round trip to the retrieval service (query embedding +
Qdrant search), 55 queries per config. Peak memory = max `docker stats` sample (~every 2-3 s)
during that collection's indexing window.

| Config | Chunk | Overlap | k | Chunks | Precision | Recall | Cross-doc recall | Irrelevant max score | Retrieval avg / P95 ms | Qdrant avg ms | Index wall s | Peak doc-embedding MiB | Peak ingestion MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_c256_o10_k5 | 256 | 10 % | 5 | 150 | 0.73 | 0.785 | 0.375 | 0.768 | 112.1 / 212.8 | 17.5 | 49.4 | 364.5 | 179.1 |
| B_c512_o10_k5 | 512 | 10 % | 5 | 73 | 0.667 | 0.746 | 0.464 | 0.765 | 92.6 / 177.2 | 14.8 | reused | - | - |
| C_c1024_o10_k5 | 1024 | 10 % | 5 | 37 | 0.714 | 0.832 | 0.62 | 0.778 | 294.4 / 1571.1 | 94.0 | 90.8 | 793.9 | 167.0 |
| D_c512_o0_k5 | 512 | 0 % | 5 | 71 | 0.681 | 0.769 | 0.507 | 0.768 | 120.2 / 183.8 | 19.4 | 52.1 | 759.3 | 164.9 |
| E_c512_o20_k5 | 512 | 20 % | 5 | 81 | 0.791 | 0.852 | 0.654 | 0.763 | 94.0 / 149.6 | 15.0 | 67.3 | 789.1 | 161.9 |
| F_c512_o10_k3 | 512 | 10 % | 3 | 73 | 0.678 | 0.64 | 0.404 | 0.765 | 87.6 / 138.7 | 13.6 | reused | - | - |
| G_c512_o10_k10 | 512 | 10 % | 10 | 73 | 0.646 | 0.912 | 0.693 | 0.765 | 113.7 / 208.4 | 19.0 | reused | - | - |

## Online query path during indexing

`/ask` probe (gate-rejected questions, no LLM calls): 420 requests, non-200 responses: 0, requests that passed the gate: 0.
- idle (before indexing): {'n': 76, 'avg': 122.7, 'p95': 289.4, 'max': 1188.4}
- during indexing windows: {'n': 255, 'avg': 190.0, 'p95': 373.5, 'max': 6061.2}
