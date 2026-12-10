# Load test results - SIMULATED LLM (infrastructure test)

| Replicas | Workload | Users | Requests | Throughput (req/s) | Avg latency (ms) | P95 (ms) | Error rate | CPU % (online svcs, avg) | Memory MiB (online svcs, avg) | Busiest service (avg CPU %) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | baseline | 1 | 28 | 0.48 | 1114.3 | 1284.0 | 0.00% | 50 | 450 | embedding (16.8) |
| 1 | light | 10 | 259 | 4.35 | 1267.8 | 2400.0 | 0.00% | 50 | 450 | embedding (18.2) |
| 1 | moderate | 25 | 470 | 7.82 | 2147.6 | 2600.0 | 0.00% | 66 | 455 | embedding (19.8) |
| 1 | high | 50 | 494 | 7.8 | 5118.6 | 5600.0 | 0.00% | 123 | 467 | api (42.4) |
| 1 | peak | 100 | 533 | 7.62 | 10710.7 | 12000.0 | 0.00% | 120 | 468 | embedding (56.0) |
| 2 | baseline | 1 | 26 | 0.46 | 1234.4 | 1500.0 | 0.00% | 25 | 1036 | retrieval (14.3) |
| 2 | light | 10 | 239 | 4.22 | 1353.9 | 3900.0 | 0.00% | 165 | 1044 | embedding (59.2) |
| 2 | moderate | 25 | 612 | 10.52 | 1353.3 | 2500.0 | 0.00% | 168 | 1034 | retrieval (57.3) |
| 2 | high | 50 | 859 | 14.01 | 2472.4 | 4700.0 | 0.00% | 201 | 1008 | embedding (68.3) |
| 2 | peak | 100 | 982 | 14.61 | 5185.3 | 8400.0 | 0.00% | 193 | 1015 | api (60.1) |
| 4 | baseline | 1 | 26 | 0.45 | 1296.6 | 2300.0 | 0.00% | 116 | 1514 | generation (42.6) |
| 4 | light | 10 | 255 | 4.31 | 1350.7 | 3500.0 | 0.00% | 209 | 1508 | embedding (71.2) |
| 4 | moderate | 25 | 493 | 8.05 | 2075.0 | 6100.0 | 0.00% | 310 | 1534 | embedding (94.0) |
| 4 | high | 50 | 664 | 8.8 | 3729.9 | 14000.0 | 0.00% | 363 | 1539 | embedding (129.1) |
| 4 | peak | 100 | 926 | 14.97 | 5325.7 | 12000.0 | 0.00% | 336 | 1486 | embedding (117.4) |

CPU % is the sum over replicas of `docker stats` CPU (100 % = one core), sampled every ~3 s.
Per-service breakdown is in results.json (`resources`).
