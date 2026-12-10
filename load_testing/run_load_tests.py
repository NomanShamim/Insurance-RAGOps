"""Runs the load-test matrix: {1, 2, 4} replicas x {1, 10, 25, 50, 100} concurrent users.

For each replica count the online stateless services (api, retrieval, embedding, generation)
are scaled to N with `docker compose up -d --scale`. During every Locust run `docker stats`
is sampled to record CPU and memory per Compose service.

By default the generation service runs in LLM_MODE=simulated (fixed ~1 s fake LLM latency) so
that the infrastructure, not Gemini's rate limit, is measured. Those results are labelled
"simulated" and must be reported separately from real end-to-end Gemini results.

Usage (PowerShell, from the project root, stack already running and indexed):
    .venv\\Scripts\\python load_testing/run_load_tests.py --mode simulated
    .venv\\Scripts\\python load_testing/run_load_tests.py --mode gemini --replicas 1 --users 1 10 --duration 60
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "load_testing" / "results"
SCALED = ["api", "retrieval", "embedding", "generation"]
WORKLOADS = {"baseline": 1, "light": 10, "moderate": 25, "high": 50, "peak": 100}
DOCKER = os.environ.get("DOCKER_EXE", "docker")


def sh(args: list[str], env=None, check=True) -> str:
    res = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, env=env)
    if check and res.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed:\n{res.stderr[-2000:]}")
    return res.stdout


def scale(n: int, mode: str) -> None:
    env = {**os.environ, "LLM_MODE": mode}
    args = [DOCKER, "compose", "up", "-d", "--no-build", "--wait"]
    for s in SCALED:
        args += ["--scale", f"{s}={n}"]
    args += SCALED
    sh(args, env=env)
    # wait until the gateway answers through the load balancer
    for _ in range(60):
        try:
            if httpx.get("http://localhost:8080/health/deep", timeout=5).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(2)
    gen = httpx.get("http://localhost:8080/health/deep", timeout=5).json()["dependencies"]["generation"]
    if gen.get("mode") != mode:
        raise RuntimeError(f"generation is in mode {gen.get('mode')}, expected {mode}")
    time.sleep(6)  # let Nginx DNS cache (valid=5s) pick up new replicas
    # Warm-up (not measured): touch every replica so cold starts do not distort the first run.
    for _ in range(8 * n):
        try:
            httpx.post("http://localhost:8080/ask", json={"question": "What risks are covered under the motor policy?"},
                       timeout=60)
        except httpx.HTTPError:
            pass


class StatsSampler(threading.Thread):
    """Samples `docker stats` every few seconds; aggregates CPU% and memory per compose service."""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples: list[dict] = []
        self.stop_flag = threading.Event()
        names = sh([DOCKER, "ps", "--filter", "label=com.docker.compose.project=insurance-ragops",
                    "--format", '{{.Names}}|{{.Label "com.docker.compose.service"}}']).split()
        self.service_of = dict(n.split("|") for n in names if "|" in n)

    def run(self):
        while not self.stop_flag.is_set():
            out = sh([DOCKER, "stats", "--no-stream", "--format", "{{json .}}"], check=False)
            ts = time.time()
            for line in out.splitlines():
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                svc = self.service_of.get(d["Name"])
                if not svc:
                    continue
                mem = d["MemUsage"].split("/")[0].strip()
                self.samples.append({"t": ts, "service": svc, "container": d["Name"],
                                     "cpu_pct": float(d["CPUPerc"].rstrip("%") or 0), "mem_mib": _mib(mem)})
            self.stop_flag.wait(3)

    def summary(self) -> dict:
        per: dict[str, dict] = {}
        by_t: dict[tuple, dict] = {}
        for s in self.samples:  # sum replicas of a service at the same sampling time
            k = (s["service"], round(s["t"]))
            agg = by_t.setdefault(k, {"cpu": 0.0, "mem": 0.0})
            agg["cpu"] += s["cpu_pct"]
            agg["mem"] += s["mem_mib"]
        for (svc, _), v in by_t.items():
            p = per.setdefault(svc, {"cpu": [], "mem": []})
            p["cpu"].append(v["cpu"])
            p["mem"].append(v["mem"])
        return {svc: {"cpu_pct_avg": round(sum(v["cpu"]) / len(v["cpu"]), 1), "cpu_pct_max": round(max(v["cpu"]), 1),
                      "mem_mib_avg": round(sum(v["mem"]) / len(v["mem"]), 1), "mem_mib_max": round(max(v["mem"]), 1)}
                for svc, v in per.items()}


def _mib(s: str) -> float:
    units = {"KiB": 1 / 1024, "MiB": 1, "GiB": 1024, "kB": 1 / 1024, "MB": 1, "GB": 1024, "B": 1 / 1024 / 1024}
    for u, f in units.items():
        if s.endswith(u):
            return round(float(s[: -len(u)]) * f, 1)
    return 0.0


def run_locust(users: int, duration: int, prefix: Path) -> dict:
    spawn = max(1, min(users, 20))
    sh([sys.executable, "-m", "locust", "-f", str(ROOT / "load_testing" / "locustfile.py"), "--headless",
        "-u", str(users), "-r", str(spawn), "-t", f"{duration}s", "--host", "http://localhost:8080",
        "--csv", str(prefix), "--only-summary", "--stop-timeout", "30"], check=False)
    with open(f"{prefix}_stats.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["Name"] == "/ask":
                n = int(row["Request Count"])
                return {"requests": n, "failures": int(row["Failure Count"]),
                        "error_rate": round(int(row["Failure Count"]) / n, 4) if n else None,
                        "throughput_rps": round(float(row["Requests/s"]), 2),
                        "avg_latency_ms": round(float(row["Average Response Time"]), 1),
                        "p50_ms": float(row["50%"]), "p95_ms": float(row["95%"]), "p99_ms": float(row["99%"])}
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["simulated", "gemini"], default="simulated")
    ap.add_argument("--replicas", type=int, nargs="*", default=[1, 2, 4])
    ap.add_argument("--users", type=int, nargs="*", default=list(WORKLOADS.values()))
    ap.add_argument("--duration", type=int, default=60)
    a = ap.parse_args()

    out = OUT / a.mode
    (out / "raw").mkdir(parents=True, exist_ok=True)
    results_file = out / "results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else []
    names = {v: k for k, v in WORKLOADS.items()}
    for n in a.replicas:
        print(f"== scaling online services to {n} replica(s), LLM_MODE={a.mode}", flush=True)
        scale(n, a.mode)
        for users in a.users:
            print(f"   running {names.get(users, users)} ({users} users) for {a.duration}s", flush=True)
            sampler = StatsSampler()
            sampler.start()
            stats = run_locust(users, a.duration, out / "raw" / f"r{n}_u{users}")
            sampler.stop_flag.set()
            sampler.join()
            row = {"mode": a.mode, "replicas": n, "workload": names.get(users, str(users)), "users": users,
                   "duration_s": a.duration, **stats, "resources": sampler.summary(),
                   "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            results = [r for r in results if not (r["replicas"] == n and r["users"] == users)] + [row]
            results_file.write_text(json.dumps(results, indent=2))
            print(f"   -> {json.dumps(stats)}", flush=True)
            time.sleep(5)
    print(f"wrote {results_file}")


if __name__ == "__main__":
    main()
