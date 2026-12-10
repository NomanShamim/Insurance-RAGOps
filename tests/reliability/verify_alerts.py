"""Triggers each Prometheus alert with a real fault and records when it starts firing.

    .venv\\Scripts\\python tests/reliability/verify_alerts.py
Writes tests/reliability/results/alerts_verification.json. Uses the simulated LLM / a fake
LLM endpoint, so no Gemini quota is consumed. Takes ~10 minutes.
"""
import json
import threading
import time
from pathlib import Path

import httpx

from run_reliability import API, OUT, PROM, compose, set_generation, wait_api

Q = "Does motor insurance cover damage caused by flooding?"


def firing(name, job=None):
    alerts = httpx.get(f"{PROM}/api/v1/alerts", timeout=5).json()["data"]["alerts"]
    return [a for a in alerts if a["labels"]["alertname"] == name and a["state"] == "firing"
            and (job is None or a["labels"].get("job") == job)]


def traffic(stop: threading.Event, concurrency=6):
    def worker():
        with httpx.Client(timeout=120) as c:
            while not stop.is_set():
                try:
                    c.post(f"{API}/ask", json={"question": Q})
                except httpx.HTTPError:
                    time.sleep(0.5)
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
    for t in threads:
        t.start()
    return threads


def wait_for(name, job=None, timeout=360):
    t0 = time.time()
    while time.time() - t0 < timeout:
        f = firing(name, job)
        if f:
            return {"fired": True, "seconds_to_fire": round(time.time() - t0), "alert": f[0]}
        time.sleep(5)
    return {"fired": False, "seconds_waited": timeout}


def with_traffic(name, concurrency=6):
    stop = threading.Event()
    threads = traffic(stop, concurrency)
    try:
        return wait_for(name)
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=150)


def main():
    results = {}
    # 1) High latency: simulated LLM that takes 10 s -> P95 > 8 s threshold
    set_generation("simulated", {"SIM_LLM_LATENCY_S": "10"})
    results["HighQueryLatency"] = {"fault": "generation in simulated mode with 10 s latency, 6 concurrent users",
                                   **with_traffic("HighQueryLatency")}
    # 2) High error rate + LLM API failures: LLM endpoint unreachable (black-hole IP), fast timeouts
    set_generation("gemini", {"GEMINI_BASE_URL": "http://10.255.255.1:81", "GEMINI_API_KEY": "dummy-fault-test",
                              "LLM_TIMEOUT_S": "2", "LLM_MAX_ATTEMPTS": "2"})
    stop = threading.Event()
    threads = traffic(stop, 6)
    results["HighErrorRate"] = {"fault": "LLM endpoint unreachable, 6 concurrent users", **wait_for("HighErrorRate")}
    results["LLMApiFailures"] = {"fault": "same as HighErrorRate", **wait_for("LLMApiFailures")}
    stop.set()
    for t in threads:
        t.join(timeout=150)
    set_generation("simulated")
    # 3) Service unavailable: every generation replica stopped
    compose("stop", "generation")
    results["ServiceUnavailable"] = {"fault": "all generation replicas stopped",
                                     **wait_for("ServiceUnavailable", job="generation")}
    compose("up", "-d", "--no-build", "--no-deps", "--wait", "generation", env_overrides={"LLM_MODE": "simulated"})
    wait_api()
    out =Path(OUT) / "alerts_verification.json"
    out.write_text(json.dumps({"run_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "results": results}, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
