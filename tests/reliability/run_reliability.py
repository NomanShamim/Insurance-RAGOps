"""Reproducible reliability and fault-tolerance tests (assignment section 9).

Each scenario injects a real fault with the Docker CLI, measures what happens and records
expected vs. observed behaviour in tests/reliability/results/. The stack must be running
and the default collection indexed.

    .venv\\Scripts\\python tests/reliability/run_reliability.py              # all scenarios
    .venv\\Scripts\\python tests/reliability/run_reliability.py --only duplicate invalid

Scenarios that only exercise infrastructure switch the generation service to the
*simulated* LLM so no Gemini quota is used; `abstention` uses the real Gemini API.
"""
import argparse
import asyncio
import json
import os
import subprocess
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "reliability" / "results"
API = "http://localhost:8080"
INGEST = "http://localhost:8090"
QDRANT = "http://localhost:6333"
PROM = "http://localhost:9090"
LOKI = "http://localhost:3100"
DOCKER = os.environ.get("DOCKER_EXE", "docker")
COLLECTION = "insurance_policies"
POLICY_DIR = ROOT / "data" / "policies"
Q = "What risks are covered under the motor insurance policy?"


def sh(args, env=None, check=True):
    r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)}\n{r.stderr[-1500:]}")
    return r.stdout.strip()


def compose(*args, env_overrides=None):
    env = {**os.environ, **(env_overrides or {})}
    return sh([DOCKER, "compose", *args], env=env)


def containers(service):
    return sh([DOCKER, "ps", "-q", "--filter", "label=com.docker.compose.project=insurance-ragops",
               "--filter", f"label=com.docker.compose.service={service}"]).split()


def wait_api(timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if httpx.get(f"{API}/health/deep", timeout=5).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(2)
    return False


def set_generation(mode, extra=None):
    """Recreate the generation service with a given LLM mode (and optional env overrides)."""
    compose("up", "-d", "--no-build", "--no-deps", "--force-recreate", "--wait", "generation",
            env_overrides={"LLM_MODE": mode, **(extra or {})})
    wait_api()
    time.sleep(6)  # nginx DNS cache


def ask_many(n, concurrency=4, question=Q, timeout=60):
    async def one(client, sem):
        async with sem:
            t0 = time.perf_counter()
            try:
                r = await client.post(f"{API}/ask", json={"question": question}, timeout=timeout)
                body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
                return {"status": r.status_code, "latency_s": time.perf_counter() - t0,
                        "served_by": body.get("served_by"), "abstained": body.get("abstained"),
                        "detail": body.get("detail"), "retry_after": r.headers.get("retry-after")}
            except httpx.HTTPError as exc:
                return {"status": None, "latency_s": time.perf_counter() - t0, "detail": type(exc).__name__}

    async def main():
        sem = asyncio.Semaphore(concurrency)
        async with httpx.AsyncClient() as client:
            return await asyncio.gather(*(one(client, sem) for _ in range(n)))
    return asyncio.run(main())


def stats(results):
    ok = [r for r in results if r["status"] == 200]
    lat = sorted(r["latency_s"] for r in ok)
    return {"requests": len(results), "success": len(ok), "success_rate": round(len(ok) / len(results), 3),
            "status_counts": {str(s): sum(r["status"] == s for r in results) for s in {r["status"] for r in results}},
            "avg_latency_s": round(sum(lat) / len(lat), 3) if lat else None,
            "p95_latency_s": round(lat[int(0.95 * (len(lat) - 1))], 3) if lat else None}


def points(collection=COLLECTION):
    return httpx.get(f"{QDRANT}/collections/{collection}", timeout=10).json()["result"]["points_count"]


# ------------------------------------------------------------------------------- scenarios
def embedding_failure():
    compose("up", "-d", "--no-build", "--no-recreate", "--wait", "--scale", "embedding=2", "embedding")
    time.sleep(6)
    before = ask_many(20, 4)
    replicas_before = sorted({(r["served_by"] or {}).get("embedding") for r in before if r["status"] == 200})
    victim = containers("embedding")[0]
    victim_name = sh([DOCKER, "inspect", "-f", "{{.Config.Hostname}}", victim])
    sh([DOCKER, "stop", "-t", "2", victim])
    during = ask_many(40, 4)
    replicas_during = sorted({(r["served_by"] or {}).get("embedding") for r in during if r["status"] == 200})
    sh([DOCKER, "start", victim])
    compose("up", "-d", "--no-build", "--no-recreate", "--wait", "--scale", "embedding=1", "embedding")
    s = stats(during)
    return {"expected": "Requests are routed to the remaining embedding replica",
            "stopped_replica": victim_name, "replicas_used_before": replicas_before,
            "replicas_used_after_failure": replicas_during, "before": stats(before), "during_failure": s,
            "passed": s["success_rate"] == 1.0 and victim_name not in replicas_during}


def qdrant_failure():
    cluster_before = httpx.get(f"{QDRANT}/collections/{COLLECTION}/cluster", timeout=10).json()["result"]
    n_before = points()
    results = {"expected": "Retrieval continues while one node is down (3 shards x replication factor 2)",
               "points_before": n_before, "shard_layout_before": _layout(cluster_before), "runs": {}}
    passed = True
    for node in ("qdrant3", "qdrant1"):
        sh([DOCKER, "stop", "-t", "5", containers(node)[0]])
        time.sleep(8)
        r = ask_many(30, 3)
        s = stats(r)
        try:
            cnt = points()
        except Exception as exc:  # noqa: BLE001
            cnt = f"error: {type(exc).__name__}"
        results["runs"][f"{node}_down"] = {**s, "points_visible": cnt}
        passed &= s["success_rate"] == 1.0
        compose("up", "-d", "--no-build", "--no-recreate", "--wait", node)
        time.sleep(10)
    # two of three nodes down: some shards lose all replicas -> expected to fail (documented limit)
    for node in ("qdrant2", "qdrant3"):
        sh([DOCKER, "stop", "-t", "5", containers(node)[0]])
    time.sleep(8)
    results["runs"]["two_nodes_down"] = {**stats(ask_many(10, 2)),
                                         "note": "expected degradation: some shards have no live replica"}
    compose("up", "-d", "--no-build", "--no-recreate", "--wait", "qdrant2", "qdrant3")
    time.sleep(15)
    cluster_after = httpx.get(f"{QDRANT}/collections/{COLLECTION}/cluster", timeout=10).json()["result"]
    results["shard_layout_after_recovery"] = _layout(cluster_after)
    results["points_after_recovery"] = points()
    results["after_recovery"] = stats(ask_many(10, 2))
    results["passed"] = passed and results["points_after_recovery"] == n_before
    return results


def _layout(cluster):
    shards = [{"shard": s["shard_id"], "state": s["state"], "where": "local@peer " + str(cluster["peer_id"])}
              for s in cluster.get("local_shards", [])]
    shards += [{"shard": s["shard_id"], "state": s["state"], "where": f"peer {s['peer_id']}"}
               for s in cluster.get("remote_shards", [])]
    return sorted(shards, key=lambda x: (x["shard"], x["where"]))


def llm_unavailable():
    # Black-hole address: every attempt times out -> bounded retries -> graceful 503.
    # A dummy key is used so the real key is never sent to a non-Google host.
    set_generation("gemini", {"GEMINI_BASE_URL": "http://10.255.255.1:81", "GEMINI_API_KEY": "dummy-fault-test",
                              "LLM_TIMEOUT_S": "5", "LLM_MAX_ATTEMPTS": "3"})
    r = ask_many(3, 3, timeout=120)
    retries = _prom('sum(llm_retries_total)')
    set_generation(os.environ.get("RESTORE_LLM_MODE", "simulated"))
    lat = [x["latency_s"] for x in r]
    return {"expected": "Bounded retries (3 attempts x 5 s timeout) then graceful 503 with an explanation",
            "responses": [{k: x[k] for k in ("status", "latency_s", "detail")} for x in r],
            "max_latency_s": round(max(lat), 2), "llm_retries_total_metric": retries,
            "passed": all(x["status"] == 503 for x in r) and max(lat) < 40}


def invalid_documents():
    real = (POLICY_DIR / "Motor-Insurance-Policy-Wording.pdf").read_bytes()
    cases = {
        "not_a_pdf.pdf": b"this is plain text pretending to be a PDF",
        "truncated.pdf": real[:4096],
        "empty.pdf": b"",
        "notes.txt": b"hello",
    }
    out = {}
    for name, data in cases.items():
        r = httpx.post(f"{INGEST}/ingest/upload", files={"file": (name, data, "application/pdf")}, timeout=120)
        out[name] = {"status": r.status_code, "body": r.json()}
    health = httpx.get(f"{INGEST}/health", timeout=5).status_code
    time.sleep(5)
    logs = _loki('{compose_service="ingestion"} | json | message="invalid document rejected"', minutes=5)
    return {"expected": "Each invalid upload is rejected (4xx), logged, and ingestion keeps running",
            "uploads": out, "ingestion_health_after": health, "error_log_lines_in_loki": len(logs),
            "sample_log": logs[0] if logs else None,
            "passed": all(400 <= v["status"] < 500 for v in out.values()) and health == 200 and len(logs) >= 3}


def duplicate_documents():
    data = (POLICY_DIR / "Motor-Insurance-Policy-Wording.pdf").read_bytes()
    before = points()
    r1 = httpx.post(f"{INGEST}/ingest/upload", files={"file": ("Motor-Insurance-Policy-Wording.pdf", data)}, timeout=300)
    r2 = httpx.post(f"{INGEST}/ingest/upload", files={"file": ("renamed-copy-of-motor.pdf", data)}, timeout=300)
    r3 = httpx.post(f"{INGEST}/ingest/directory", json={}, timeout=600)
    after = points()
    return {"expected": "Re-uploading identical content (even under another name) does not add points",
            "points_before": before, "points_after": after,
            "upload_same_name": r1.json()["status"], "upload_renamed": r2.json()["status"],
            "directory_rescan_summary": r3.json()["summary"],
            "passed": before == after and r1.json()["status"] == "duplicate" and r2.json()["status"] == "duplicate"}


def high_load_backpressure():
    # Part 1: load balancing across 2 API replicas under 200 requests (concurrency 50).
    compose("up", "-d", "--no-build", "--no-recreate", "--wait", "--scale", "api=2", "api")
    time.sleep(6)
    r = ask_many(200, 50)
    lb = {}
    for x in r:
        if x["status"] == 200:
            k = x["served_by"]["api"]
            lb[k] = lb.get(k, 0) + 1
    part1 = {**stats(r), "requests_per_api_replica": lb}
    compose("up", "-d", "--no-build", "--no-recreate", "--wait", "--scale", "api=1", "api")
    # Part 2: a deliberately tiny admission limit shows controlled backpressure (fast 503 + Retry-After).
    compose("up", "-d", "--no-build", "--no-deps", "--force-recreate", "--wait", "api",
            env_overrides={"MAX_INFLIGHT_REQUESTS": "4", "QUEUE_TIMEOUT_S": "0.5"})
    wait_api()
    time.sleep(6)
    r2 = ask_many(100, 100)
    rejected = [x for x in r2 if x["status"] == 503]
    compose("up", "-d", "--no-build", "--no-deps", "--force-recreate", "--wait", "api")
    wait_api()
    part2 = {**stats(r2), "rejected_with_retry_after": sum(1 for x in rejected if x.get("retry_after")),
             "max_rejection_latency_s": round(max((x["latency_s"] for x in rejected), default=0), 3)}
    return {"expected": "Requests spread across replicas; when saturated, excess requests get a fast 503 "
                        "with Retry-After instead of timing out", "load_balancing": part1, "backpressure": part2,
            "passed": len(lb) == 2 and part1["success_rate"] == 1.0 and len(rejected) > 0
            and all(x["status"] in (200, 503) for x in r2)}


def online_during_ingestion():
    col = "reliability_ingest_test"
    baseline = stats(ask_many(20, 2))
    import threading
    box = {}
    t = threading.Thread(target=lambda: box.update(r=httpx.post(
        f"{INGEST}/ingest/directory", json={"collection": col, "chunk_size": 384, "chunk_overlap": 0.1},
        timeout=900).json()))
    t.start()
    during = []
    while t.is_alive():
        during += ask_many(4, 2)
    t.join()
    httpx.delete(f"{QDRANT}/collections/{col}", timeout=30)
    s = stats(during)
    return {"expected": "Queries keep succeeding while documents are being indexed",
            "baseline": baseline, "during_ingestion": s, "ingestion_summary": box["r"]["summary"],
            "passed": s["success_rate"] == 1.0}


def persistence():
    before = points()
    compose("restart", "qdrant1", "qdrant2", "qdrant3")
    for _ in range(60):
        try:
            if httpx.get(f"{QDRANT}/collections/{COLLECTION}", timeout=5).json()["result"]["status"] == "green":
                break
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    time.sleep(5)
    after = points()
    return {"expected": "Vectors survive a restart of all Qdrant nodes (named volumes)",
            "points_before": before, "points_after_restart": after, "query_after": stats(ask_many(5, 1)),
            "passed": before == after}


def abstention():
    qs = ["Does travel insurance cover damage to a spacecraft?", "What is the price of Bitcoin today?",
          "Who won the FIFA World Cup in 2018?"]
    out = []
    for q in qs:
        r = httpx.post(f"{API}/ask", json={"question": q}, timeout=180)
        b = r.json()
        out.append({"question": q, "status": r.status_code, "abstained": b.get("abstained"),
                    "reason": b.get("abstention_reason"), "answer": b.get("answer"),
                    "top_score": (b.get("retrieval") or {}).get("top_score")})
    return {"expected": "The system abstains instead of inventing an answer", "results": out,
            "passed": all(x["abstained"] for x in out)}


def _prom(expr):
    try:
        res = httpx.get(f"{PROM}/api/v1/query", params={"query": expr}, timeout=5).json()["data"]["result"]
        return float(res[0]["value"][1]) if res else None
    except Exception:  # noqa: BLE001
        return None


def _loki(query, minutes=5):
    now = time.time_ns()
    r = httpx.get(f"{LOKI}/loki/api/v1/query_range", params={
        "query": query, "start": now - minutes * 60 * 10**9, "end": now, "limit": 50}, timeout=10).json()
    return [v[1] for s in r["data"]["result"] for v in s["values"]]


SCENARIOS = {"embedding": embedding_failure, "qdrant": qdrant_failure, "llm_down": llm_unavailable,
             "invalid": invalid_documents, "duplicate": duplicate_documents, "load": high_load_backpressure,
             "ingest_online": online_during_ingestion, "persistence": persistence, "abstention": abstention}
INFRA = {"embedding", "qdrant", "load", "ingest_online", "persistence"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(SCENARIOS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out_file = OUT / "reliability_results.json"
    results = json.loads(out_file.read_text()) if out_file.exists() else {}
    names = a.only or list(SCENARIOS)
    if any(n in INFRA for n in names):
        set_generation("simulated")
    for name in names:
        if name == "abstention":
            set_generation("gemini")
        print(f"== {name}", flush=True)
        t0 = time.time()
        try:
            res = SCENARIOS[name]()
        except Exception as exc:  # noqa: BLE001
            res = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        res["duration_s"] = round(time.time() - t0, 1)
        res["run_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        results[name] = res
        out_file.write_text(json.dumps(results, indent=2))
        print(json.dumps(res, indent=2)[:3000], flush=True)
        if name == "abstention":
            set_generation("simulated")
    print(f"wrote {out_file}")


if __name__ == "__main__":
    main()
