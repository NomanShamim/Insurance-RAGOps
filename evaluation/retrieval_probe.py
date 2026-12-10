"""Retrieval-only evaluation (no LLM): context precision/recall and similarity scores per category.

Used to calibrate MIN_RELEVANCE_SCORE and to check retrieval quality without spending LLM quota.
    docker compose --profile tools run --rm evaluation python evaluation/retrieval_probe.py --top-k 5
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from metrics import context_precision, context_recall  # noqa: E402

RETRIEVAL_URL = os.getenv("RETRIEVAL_URL", "http://loadbalancer:8002")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--collection")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "retrieval_probe.json"))
    a = ap.parse_args()
    qs = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))["questions"]
    rows = []
    for q in qs:
        t0 = time.perf_counter()
        r = httpx.post(f"{RETRIEVAL_URL}/retrieve", json={"query": q["question"], "top_k": a.top_k,
                                                          "collection": a.collection}, timeout=30)
        client_ms = (time.perf_counter() - t0) * 1000
        r.raise_for_status()
        body = r.json()
        chunks = body["chunks"]
        rows.append({"id": q["id"], "category": q["category"], "top_score": chunks[0]["score"] if chunks else 0,
                     "context_precision": context_precision(chunks, q["sources"]),
                     "context_recall": context_recall(chunks, q["sources"]),
                     "client_ms": round(client_ms, 1), "embedding_ms": body["embedding_ms"],
                     "qdrant_ms": body["qdrant_ms"],
                     "retrieved": [f"{c['doc_name'][:12]}#p{c['page_start']}-{c['page_end']}" for c in chunks]})
    by_cat = {}
    for cat in sorted({r["category"] for r in rows}):
        rs = [r for r in rows if r["category"] == cat]
        def m(k):
            v = [r[k] for r in rs if r[k] is not None]
            return round(statistics.mean(v), 3) if v else None
        by_cat[cat] = {"n": len(rs), "top_score_min": round(min(r["top_score"] for r in rs), 3),
                       "top_score_mean": m("top_score"), "top_score_max": round(max(r["top_score"] for r in rs), 3),
                       "context_precision": m("context_precision"), "context_recall": m("context_recall")}
    def lat(k):
        v = sorted(r[k] for r in rows)
        return {"avg": round(statistics.mean(v), 1), "p50": round(statistics.median(v), 1),
                "p95": round(v[min(len(v) - 1, int(0.95 * len(v)))], 1), "max": round(v[-1], 1)}
    latency_ms = {"client": lat("client_ms"), "query_embedding": lat("embedding_ms"), "qdrant": lat("qdrant_ms")}
    answerable = [r for r in rows if r["context_precision"] is not None]
    overall = {"context_precision": round(statistics.mean(r["context_precision"] for r in answerable), 3),
               "context_recall": round(statistics.mean(r["context_recall"] for r in answerable), 3),
               "n_answerable": len(answerable)}
    out = {"top_k": a.top_k, "collection": a.collection or "default", "overall": overall,
           "latency_ms": latency_ms, "by_category": by_cat, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(by_cat, indent=2))


if __name__ == "__main__":
    main()
