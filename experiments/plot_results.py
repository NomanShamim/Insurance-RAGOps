"""Comparative tables and graphs from experiments/results/summary.json (actual measurements only)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).parent / "results"
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]


def main():
    df = pd.DataFrame(json.loads((OUT / "summary.json").read_text(encoding="utf-8")))
    cols = ["config", "chunk_size", "overlap", "top_k", *METRICS, "false_abstention_rate",
            "abstention_unanswerable", "abstention_irrelevant", "avg_latency_s", "p95_latency_s",
            "avg_input_tokens", "generation_cost_usd", "index_points"]
    table = df[[c for c in cols if c in df.columns]]
    (OUT / "comparison.md").write_text(table.to_markdown(index=False, floatfmt=".3f") + "\n", encoding="utf-8")
    table.to_csv(OUT / "comparison.csv", index=False)

    for sweep, xcol, xlabel in (("chunk_size", "chunk_size", "Chunk size (tokens)"),
                                ("overlap", "overlap", "Chunk overlap (fraction)"),
                                ("top_k", "top_k", "Top-k retrieved chunks")):
        sub = df[df["sweeps"].apply(lambda s: sweep in s)].sort_values(xcol)
        if len(sub) < 2:
            continue
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
        for m in METRICS:
            ax1.plot(sub[xcol].astype(str), sub[m], marker="o", label=m)
        ax1.set_ylim(0, 1.05)
        ax1.set_xlabel(xlabel)
        ax1.set_ylabel("score")
        ax1.set_title(f"Quality vs {sweep}")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)
        ax2.bar(sub[xcol].astype(str), sub["avg_latency_s"], color="#4C72B0", label="avg latency (s)")
        ax2.set_xlabel(xlabel)
        ax2.set_ylabel("average end-to-end latency (s)")
        ax2b = ax2.twinx()
        ax2b.plot(sub[xcol].astype(str), sub["avg_input_tokens"], color="#DD8452", marker="s",
                  label="avg input tokens / LLM call")
        ax2b.set_ylabel("input tokens per call")
        ax2.set_title(f"Latency and prompt size vs {sweep}")
        fig.tight_layout()
        fig.savefig(OUT / f"sweep_{sweep}.png", dpi=130)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(df["avg_latency_s"], df["answer_correctness"], s=60)
    for _, r in df.iterrows():
        ax.annotate(r["config"], (r["avg_latency_s"], r["answer_correctness"]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("average end-to-end latency (s)")
    ax.set_ylabel("answer correctness")
    ax.set_title("Quality vs latency trade-off (all configurations)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "quality_vs_latency.png", dpi=130)
    print(f"wrote tables and plots to {OUT}")


if __name__ == "__main__":
    main()
