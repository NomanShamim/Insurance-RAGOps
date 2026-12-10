"""Experimental evaluation of three RAG parameters (one factor at a time around a baseline).

    chunk size : 256 / 512 / 1024 tokens   (overlap 10 %, top-k 5)
    overlap    : 0 % / 10 % / 20 %         (chunk 512,  top-k 5)
    top-k      : 3 / 5 / 10                (chunk 512,  overlap 10 %)

The baseline (512 tokens, 10 %, k=5) is shared by all three sweeps -> 7 distinct configurations.
Each chunk configuration is indexed into its own Qdrant collection through the ingestion API
(the baseline chunking is the production collection `insurance_policies`), then the full
question set is evaluated with evaluation/evaluate.py. Runs resume from
experiments/results/runs/<config>/per_question.jsonl, so a run interrupted by an API quota
limit continues where it stopped; config B is the same configuration as the baseline
evaluation, whose rows can be copied there instead of being re-generated.

--retrieval-only computes context precision/recall for every configuration without any LLM call.

Run:  docker compose --profile tools run --rm evaluation python experiments/run_experiments.py
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import evaluate  # noqa: E402

INGESTION_URL = os.getenv("INGESTION_URL", "http://loadbalancer:8090")
QDRANT_URL = os.getenv("QDRANT_URL", "http://loadbalancer:6333")
OUT = ROOT / "experiments" / "results"

CONFIGS = [  # id, chunk_size, overlap, top_k, sweep(s)
    ("A_c256_o10_k5", 256, 0.10, 5, ["chunk_size"]),
    ("B_c512_o10_k5", 512, 0.10, 5, ["chunk_size", "overlap", "top_k"]),  # baseline
    ("C_c1024_o10_k5", 1024, 0.10, 5, ["chunk_size"]),
    ("D_c512_o0_k5", 512, 0.00, 5, ["overlap"]),
    ("E_c512_o20_k5", 512, 0.20, 5, ["overlap"]),
    ("F_c512_o10_k3", 512, 0.10, 3, ["top_k"]),
    ("G_c512_o10_k10", 512, 0.10, 10, ["top_k"]),
]


def collection_name(size: int, overlap: float) -> str:
    # The production collection already uses the baseline chunking (512 tokens, 10 %),
    # so baseline-chunking configs reuse it instead of building an identical copy.
    if (size, round(overlap, 2)) == (512, 0.10):
        return "insurance_policies"
    return f"exp_c{size}_o{int(round(overlap * 100))}"


def build_collection(size: int, overlap: float) -> dict:
    col = collection_name(size, overlap)
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0 = time.perf_counter()
    r = httpx.post(f"{INGESTION_URL}/ingest/directory",
                   json={"collection": col, "chunk_size": size, "chunk_overlap": overlap}, timeout=1800)
    r.raise_for_status()
    body = r.json()
    if body["summary"]["failed"] or body["summary"]["invalid"]:
        raise RuntimeError(f"ingestion problems for {col}: {body['summary']}")
    info = httpx.get(f"{QDRANT_URL}/collections/{col}", timeout=30).json()["result"]
    return {"collection": col, "points": info["points_count"], "ingest_wall_s": round(time.perf_counter() - t0, 1),
            "started_utc": started, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ingest_summary": body["summary"],
            "indexed_doc_seconds": round(sum(d.get("duration_s", 0) for d in body["results"]), 1)}


def _load_summary(path: Path) -> dict[str, dict]:
    if path.exists():
        return {r["config"]: r for r in json.loads(path.read_text(encoding="utf-8"))}
    return {}


def _save_summary(path: Path, rows: dict[str, dict]) -> None:
    order = [c[0] for c in CONFIGS]
    path.write_text(json.dumps([rows[c] for c in order if c in rows], indent=2), encoding="utf-8")


def retrieval_only(cid: str, col: str, k: int) -> dict:
    """Context precision/recall from the retrieval service alone (no LLM calls)."""
    out = OUT / "retrieval" / f"{cid}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "evaluation" / "retrieval_probe.py"), "--top-k", str(k),
                    "--collection", col, "--out", str(out)], check=True)
    return json.loads(out.read_text(encoding="utf-8"))


def seed_baseline(cid: str) -> None:
    """Config B is exactly the baseline evaluation (production collection, k=5): reuse its rows."""
    src = ROOT / "evaluation" / "results" / "baseline" / "per_question.jsonl"
    dst = OUT / "runs" / cid / "per_question.jsonl"
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        print(f"   reusing baseline evaluation rows for {cid}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="config ids to run (default: all)")
    ap.add_argument("--limit", type=int, help="first N questions only (smoke test)")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="context precision/recall per config without any LLM call")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summary_file = OUT / ("retrieval_summary.json" if a.retrieval_only else "summary.json")
    rows = _load_summary(summary_file)
    collections: dict[str, dict] = {}
    for cid, size, overlap, k, sweeps in CONFIGS:
        if a.only and cid not in a.only:
            continue
        col = collection_name(size, overlap)
        if col not in collections:
            print(f"== indexing {col}", flush=True)
            collections[col] = build_collection(size, overlap)
            print(json.dumps(collections[col]), flush=True)
        base = {"config": cid, "chunk_size": size, "overlap": overlap, "top_k": k, "sweeps": sweeps,
                **{f"index_{k2}": v for k2, v in collections[col].items()}}
        if a.retrieval_only:
            print(f"== retrieval probe {cid}", flush=True)
            r = retrieval_only(cid, col, k)
            rows[cid] = {**base, **r["overall"], "retrieval_latency_ms": r["latency_ms"],
                         "by_category": r["by_category"]}
            _save_summary(summary_file, rows)
            continue
        if not a.limit and cid.startswith("B_"):
            seed_baseline(cid)
        print(f"== evaluating {cid}", flush=True)
        s = evaluate.run(cid, Path(ROOT / "evaluation" / "questions.json"), col, k,
                         limit=a.limit, out_root=OUT / "runs")
        rows[cid] = {**base, **s["overall"],
                     "abstention_unanswerable": s["by_category"].get("unanswerable", {}).get("abstention_accuracy"),
                     "abstention_irrelevant": s["by_category"].get("irrelevant", {}).get("abstention_accuracy"),
                     "avg_latency_s": s["latency_s"]["avg"], "p95_latency_s": s["latency_s"]["p95"],
                     "avg_llm_latency_s": s["latency_s"]["avg_answered_with_llm"],
                     "avg_input_tokens": s["tokens"]["avg_input"], "avg_output_tokens": s["tokens"]["avg_output"],
                     "generation_cost_usd": s["tokens"]["total_cost_usd"], "request_errors": s["request_errors"],
                     "judge_errors": s["judge_errors"]}
        _save_summary(summary_file, rows)
    print(f"wrote {summary_file}")


if __name__ == "__main__":
    main()
