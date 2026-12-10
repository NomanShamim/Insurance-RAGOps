"""Comparative tables and graphs for the 1/2/4-replica load tests (actual measurements only).

    .venv\\Scripts\\python load_testing/plot_results.py --mode simulated
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parent / "results"
ONLINE = ["api", "retrieval", "embedding", "generation"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="simulated")
    a = ap.parse_args()
    out = ROOT / a.mode
    rows = json.loads((out / "results.json").read_text())
    rows.sort(key=lambda r: (r["replicas"], r["users"]))
    replicas = sorted({r["replicas"] for r in rows})
    label = "SIMULATED LLM (infrastructure test)" if a.mode == "simulated" else "REAL Gemini end-to-end"

    # ---- table
    lines = [f"# Load test results - {label}", "",
             "| Replicas | Workload | Users | Requests | Throughput (req/s) | Avg latency (ms) | P95 (ms) | "
             "Error rate | CPU % (online svcs, avg) | Memory MiB (online svcs, avg) | Busiest service (avg CPU %) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        res = r["resources"]
        cpu = sum(res.get(s, {}).get("cpu_pct_avg", 0) for s in ONLINE)
        mem = sum(res.get(s, {}).get("mem_mib_avg", 0) for s in ONLINE)
        busiest = max(ONLINE, key=lambda s: res.get(s, {}).get("cpu_pct_avg", 0))
        lines.append(f"| {r['replicas']} | {r['workload']} | {r['users']} | {r['requests']} | {r['throughput_rps']} | "
                     f"{r['avg_latency_ms']} | {r['p95_ms']} | {r['error_rate']:.2%} | {cpu:.0f} | {mem:.0f} | "
                     f"{busiest} ({res.get(busiest, {}).get('cpu_pct_avg', 0)}) |")
    lines += ["", "CPU % is the sum over replicas of `docker stats` CPU (100 % = one core), sampled every ~3 s.",
              "Per-service breakdown is in results.json (`resources`)."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- figures
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    panels = [("throughput_rps", "Throughput (requests/s)"), ("avg_latency_ms", "Average latency (ms)"),
              ("p95_ms", "P95 latency (ms)"), ("error_rate", "Error rate")]
    for ax, (key, title) in zip(axes.flat, panels):
        for n in replicas:
            rs = [r for r in rows if r["replicas"] == n]
            ax.plot([r["users"] for r in rs], [r[key] for r in rs], marker="o", label=f"{n} replica(s)")
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 25, 50, 100])
        ax.set_xticklabels(["1", "10", "25", "50", "100"])
        ax.set_xlabel("concurrent users")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
        if key == "error_rate":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.suptitle(f"Horizontal scaling: 1 vs 2 vs 4 replicas - {label}")
    fig.tight_layout()
    fig.savefig(out / "scaling_comparison.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    width = 0.2
    users = sorted({r["users"] for r in rows})
    for i, n in enumerate(replicas):
        rs = {r["users"]: r for r in rows if r["replicas"] == n}
        for ax, key in zip(axes, ("cpu_pct_avg", "mem_mib_avg")):
            bottoms = [0.0] * len(users)
            for j, svc in enumerate(ONLINE):
                vals = [rs[u]["resources"].get(svc, {}).get(key, 0) if u in rs else 0 for u in users]
                xs = [k + (i - 1) * width for k in range(len(users))]
                ax.bar(xs, vals, width, bottom=bottoms, color=f"C{j}", label=svc if i == 0 else None,
                       edgecolor="white")
                bottoms = [b + v for b, v in zip(bottoms, vals)]
    for ax, title in zip(axes, ("CPU (% of one core, summed over replicas)", "Memory (MiB, summed over replicas)")):
        ax.set_xticks(range(len(users)))
        ax.set_xticklabels([f"{u} users\n(bars: {', '.join(map(str, replicas))} replicas)" for u in users], fontsize=8)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Resource utilisation of online services - {label}")
    fig.tight_layout()
    fig.savefig(out / "resources.png", dpi=130)
    print(f"wrote {out / 'summary.md'}, scaling_comparison.png, resources.png")


if __name__ == "__main__":
    main()
