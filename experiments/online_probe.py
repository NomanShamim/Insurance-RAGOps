"""Online-availability probe used while the offline pipeline indexes documents.

Sends one /ask request per second through the public gateway and records status and latency.
It uses only questions that the relevance gate rejects (top retrieval score well below
MIN_RELEVANCE_SCORE), so every request exercises the full online path
api -> retrieval -> embedding -> Qdrant but never calls the LLM API. If any response is not a
`low_retrieval_score` abstention the probe stops at once, so it cannot spend LLM quota.

    python experiments/online_probe.py --out experiments/results/online_probe.csv
Stop it with Ctrl+C (or by killing the process); every row is flushed as it is written.
"""
import argparse
import csv
import itertools
import time
from datetime import datetime, timezone

import httpx

# Irrelevant questions whose baseline top score was <= 0.71 (gate: 0.75) -> rejected before the LLM.
QUESTIONS = ["What is the price of Bitcoin today?", "Who won the FIFA World Cup in 2018?",
             "Give me a recipe for chicken biryani.", "What is the capital of Australia?"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8080")
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=1.0)
    a = ap.parse_args()
    with open(a.out, "w", newline="", encoding="utf-8") as fh, httpx.Client(timeout=30) as http:
        w = csv.writer(fh)
        w.writerow(["utc", "status", "latency_ms", "server_latency_ms", "abstention_reason", "top_score", "error"])
        for q in itertools.cycle(QUESTIONS):
            t0 = time.perf_counter()
            row = [datetime.now(timezone.utc).isoformat(timespec="milliseconds")]
            try:
                r = http.post(f"{a.api}/ask", json={"question": q})
                ms = round((time.perf_counter() - t0) * 1000, 1)
                body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
                reason = body.get("abstention_reason")
                row += [r.status_code, ms, (body.get("timings_ms") or {}).get("total"), reason,
                        (body.get("retrieval") or {}).get("top_score"), ""]
                w.writerow(row)
                fh.flush()
                if r.status_code == 200 and reason != "low_retrieval_score":
                    print(f"STOP: request passed the relevance gate ({reason}); refusing to risk LLM calls")
                    return
            except httpx.HTTPError as exc:
                row += ["", round((time.perf_counter() - t0) * 1000, 1), "", "", "", type(exc).__name__]
                w.writerow(row)
                fh.flush()
            time.sleep(max(0.0, a.interval - (time.perf_counter() - t0)))


if __name__ == "__main__":
    main()
