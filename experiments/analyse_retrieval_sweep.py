"""Builds the retrieval-only comparison (tables + graphs) from measured outputs only.

Inputs : experiments/results/retrieval_summary.json        (run_experiments.py --retrieval-only)
         experiments/results/monitoring/resources.csv       (sample_resources.py, docker stats)
         experiments/results/monitoring/online_probe.csv    (online_probe.py, /ask during the sweep)
Outputs: experiments/results/retrieval_comparison.md / .csv, retrieval_sweeps.png
"""
import csv
import json
import statistics
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).parent / "results"


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def main() -> None:
    rows = json.loads((R / "retrieval_summary.json").read_text(encoding="utf-8"))
    res = list(csv.DictReader(open(R / "monitoring" / "resources.csv", encoding="utf-8")))
    probe = list(csv.DictReader(open(R / "monitoring" / "online_probe.csv", encoding="utf-8")))

    def peak(service: str, a: datetime, b: datetime) -> float | None:
        v = [float(r["mem_mib"]) for r in res if r["service"] == service and a <= ts(r["utc"]) <= b]
        return max(v) if v else None

    windows = []
    out = []
    for r in rows:
        a, b = ts(r["index_started_utc"]), ts(r["index_finished_utc"])
        built = r["index_ingest_summary"]["indexed"] > 0
        if built:
            windows.append((a, b))
        lat = r["retrieval_latency_ms"]
        out.append({
            "config": r["config"], "chunk_size": r["chunk_size"], "overlap_pct": int(r["overlap"] * 100),
            "top_k": r["top_k"], "collection": r["index_collection"], "chunks": r["index_points"],
            "context_precision": r["context_precision"], "context_recall": r["context_recall"],
            "cross_doc_recall": r["by_category"]["cross_document"]["context_recall"],
            "irrelevant_max_top_score": r["by_category"]["irrelevant"]["top_score_max"],
            "unanswerable_mean_top_score": r["by_category"]["unanswerable"]["top_score_mean"],
            "retrieval_avg_ms": lat["client"]["avg"], "retrieval_p95_ms": lat["client"]["p95"],
            "qdrant_avg_ms": lat["qdrant"]["avg"], "query_embed_avg_ms": lat["query_embedding"]["avg"],
            "index_wall_s": r["index_ingest_wall_s"] if built else None,
            "peak_doc_embedding_mib": peak("doc-embedding", a, b) if built else None,
            "peak_ingestion_mib": peak("ingestion", a, b) if built else None,
            "note": "" if built else "collection already indexed (reused; no indexing in this run)",
        })

    # Online path during indexing vs idle (the probe ran before and during the sweep).
    ok = [p for p in probe if p["status"] == "200"]
    during = [float(p["latency_ms"]) for p in ok if any(a <= ts(p["utc"]) <= b for a, b in windows)]
    first_idx = min(a for a, _ in windows)
    idle = [float(p["latency_ms"]) for p in ok if ts(p["utc"]) < first_idx][1:]  # drop cold-start request

    def stats(v):
        v = sorted(v)
        return {"n": len(v), "avg": round(statistics.mean(v), 1), "p95": round(v[int(0.95 * (len(v) - 1))], 1),
                "max": round(v[-1], 1)} if v else None
    online = {"requests": len(probe), "non_200": len(probe) - len(ok),
              "non_gate_abstentions": sum(1 for p in ok if p["abstention_reason"] != "low_retrieval_score"),
              "idle_ms": stats(idle), "during_indexing_ms": stats(during)}
    (R / "online_during_indexing.json").write_text(json.dumps(online, indent=2), encoding="utf-8")

    cols = list(out[0].keys())
    with open(R / "retrieval_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    md = ["# Retrieval-only parameter sweep (measured, no LLM calls)", "",
          "Context precision/recall over the 43 answerable questions (page-level relevance against the",
          "reference sources). Latency = client round trip to the retrieval service (query embedding +",
          "Qdrant search), 55 queries per config. Peak memory = max `docker stats` sample (~every 2-3 s)",
          "during that collection's indexing window.", "",
          "| Config | Chunk | Overlap | k | Chunks | Precision | Recall | Cross-doc recall | Irrelevant max score | Retrieval avg / P95 ms | Qdrant avg ms | Index wall s | Peak doc-embedding MiB | Peak ingestion MiB |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for o in out:
        md.append(f"| {o['config']} | {o['chunk_size']} | {o['overlap_pct']} % | {o['top_k']} | {o['chunks']} | "
                  f"{o['context_precision']} | {o['context_recall']} | {o['cross_doc_recall']} | "
                  f"{o['irrelevant_max_top_score']} | {o['retrieval_avg_ms']} / {o['retrieval_p95_ms']} | "
                  f"{o['qdrant_avg_ms']} | {o['index_wall_s'] if o['index_wall_s'] is not None else 'reused'} | "
                  f"{o['peak_doc_embedding_mib'] or '-'} | {o['peak_ingestion_mib'] or '-'} |")
    md += ["", "## Online query path during indexing", "",
           f"`/ask` probe (gate-rejected questions, no LLM calls): {online['requests']} requests, "
           f"non-200 responses: {online['non_200']}, requests that passed the gate: {online['non_gate_abstentions']}.",
           f"- idle (before indexing): {online['idle_ms']}",
           f"- during indexing windows: {online['during_indexing_ms']}", ""]
    (R / "retrieval_comparison.md").write_text("\n".join(md), encoding="utf-8")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    sweeps = [("chunk_size", ["A_c256_o10_k5", "B_c512_o10_k5", "C_c1024_o10_k5"], "chunk size (tokens)"),
              ("overlap_pct", ["D_c512_o0_k5", "B_c512_o10_k5", "E_c512_o20_k5"], "overlap (%)"),
              ("top_k", ["F_c512_o10_k3", "B_c512_o10_k5", "G_c512_o10_k10"], "top-k")]
    by = {o["config"]: o for o in out}
    for axis, (key, ids, label) in zip(ax, sweeps):
        x = [by[i][key] for i in ids]
        for m, name in (("context_precision", "precision"), ("context_recall", "recall"),
                        ("cross_doc_recall", "cross-doc recall")):
            axis.plot(x, [by[i][m] for i in ids], marker="o", label=name)
        axis.set_xlabel(label)
        axis.set_xticks(x)
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.3)
        axis.legend()
    fig.suptitle("Retrieval-only sweep (measured; baseline = 512 tokens, 10 %, k=5)")
    fig.tight_layout()
    fig.savefig(R / "retrieval_sweeps.png", dpi=120)
    print("\n".join(md))


if __name__ == "__main__":
    main()
