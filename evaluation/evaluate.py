"""Automated RAG evaluation.

Sends every question in questions.json to the running API (/ask), measures latency,
scores answers with metrics.py and writes per-question rows plus a summary.

Run inside the Compose network (recommended):
  docker compose --profile tools run --rm evaluation python evaluation/evaluate.py --label baseline

Options let the experiment runner pick a collection / top-k. Re-running with the same
--label resumes: questions already scored are not sent again (saves API quota).
"""
import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
import metrics  # noqa: E402

API_URL = os.getenv("API_URL", "http://loadbalancer:8080")
EVAL_WORKERS = int(os.getenv("EVAL_WORKERS", "2"))
ANSWERABLE = {"simple_factual", "complex_conditional", "cross_document", "exclusions_limitations"}
ABSTAIN_CATEGORIES = {"unanswerable", "irrelevant"}
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]


def ask(question: str, collection: str | None, top_k: int | None, attempts: int = 4) -> tuple[dict | None, float, str | None]:
    payload = {"question": question, "include_contexts": True}
    if collection:
        payload["collection"] = collection
    if top_k:
        payload["top_k"] = top_k
    err = None
    for attempt in range(1, attempts + 1):
        t0 = time.perf_counter()
        try:
            r = httpx.post(f"{API_URL}/ask", json=payload, timeout=180)
            latency = time.perf_counter() - t0
            if r.status_code == 200:
                return r.json(), latency, None
            err = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code not in (429, 502, 503, 504):
                return None, latency, err
        except httpx.HTTPError as exc:
            latency = time.perf_counter() - t0
            err = f"{type(exc).__name__}: {exc}"
        time.sleep(10 * attempt)  # back off (e.g. LLM rate limit) before retrying the question
    return None, latency, err


def evaluate_one(q: dict, judge: "metrics.Judge | None", collection, top_k) -> dict:
    row = {"id": q["id"], "category": q["category"], "question": q["question"]}
    resp, latency, err = ask(q["question"], collection, top_k)
    row["client_latency_s"] = round(latency, 3)
    if resp is None:
        row["error"] = err
        return row
    chunks = resp.get("contexts") or []
    row.update({
        "answer": resp["answer"], "abstained": resp["abstained"], "abstention_reason": resp["abstention_reason"],
        "server_latency_s": round(resp["timings_ms"]["total"] / 1000, 3),
        "retrieval_ms": resp["timings_ms"].get("retrieval"), "generation_ms": resp["timings_ms"].get("generation"),
        "top_score": resp["retrieval"]["top_score"], "num_chunks": resp["retrieval"]["num_chunks"],
        "retrieved": [f"{c['doc_name']}#p{c['page_start']}-{c['page_end']}" for c in chunks],
        "input_tokens": (resp.get("generation") or {}).get("input_tokens", 0),
        "output_tokens": (resp.get("generation") or {}).get("output_tokens", 0),
        "cost_usd": (resp.get("generation") or {}).get("cost_usd", 0.0),
    })
    if q["category"] in ABSTAIN_CATEGORIES:
        row["correct_abstention"] = bool(resp["abstained"])
        return row

    sources = q.get("sources", [])
    row["context_precision"] = metrics.context_precision(chunks, sources)
    row["context_recall"] = metrics.context_recall(chunks, sources)
    if resp["abstained"]:
        # Answerable question but the system abstained: no claims to verify, nothing correct.
        row.update({"false_abstention": True, "faithfulness": None, "answer_relevancy": 0.0,
                    "answer_correctness": 0.0})
        return row
    row["false_abstention"] = False
    if judge is None:
        return row
    try:
        j = judge.judge(q["question"], [c["text"] for c in chunks], q["reference_answer"], resp["answer"])
        row.update(metrics.score_answer(j, q["question"], resp["answer"], q["reference_answer"]))
    except Exception as exc:
        row["judge_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return row


def _mean(values):
    vals = [v for v in values if isinstance(v, (int, float)) and v is not None]
    return round(statistics.mean(vals), 4) if vals else None


def _pct(values, p):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    k = max(0, min(len(vals) - 1, int(round(p / 100 * (len(vals) - 1)))))
    return round(vals[k], 3)


def pipeline_info() -> dict:
    """Generation model/mode reported by the running stack (GET /health/deep), recorded per run."""
    try:
        gen = httpx.get(f"{API_URL}/health/deep", timeout=15).json()["dependencies"]["generation"]
        return {"model": gen.get("model"), "mode": gen.get("mode")}
    except Exception as exc:  # noqa: BLE001 - metadata only, never fail the run for it
        return {"model": None, "mode": None, "error": type(exc).__name__}


def summarise(rows: list[dict], meta: dict) -> dict:
    ok = [r for r in rows if "error" not in r]
    ans = [r for r in ok if r["category"] in ANSWERABLE]
    summary = {**meta, "questions": len(rows), "request_errors": len(rows) - len(ok),
               "judge_errors": sum("judge_error" in r for r in rows)}
    summary["overall"] = {m: _mean(r.get(m) for r in ans) for m in METRICS}
    summary["overall"]["false_abstention_rate"] = _mean(float(r.get("false_abstention", False)) for r in ans)
    summary["by_category"] = {}
    for cat in sorted({r["category"] for r in rows}):
        rs = [r for r in ok if r["category"] == cat]
        if cat in ABSTAIN_CATEGORIES:
            summary["by_category"][cat] = {"n": len(rs), "abstention_accuracy": _mean(float(r["correct_abstention"]) for r in rs)}
        else:
            summary["by_category"][cat] = {"n": len(rs), **{m: _mean(r.get(m) for r in rs) for m in METRICS}}
    lat = [r["client_latency_s"] for r in ok]
    srv = [r["server_latency_s"] for r in ok]
    gen = [r for r in ok if r.get("generation_ms")]
    summary["latency_s"] = {"avg": _mean(lat), "p50": _pct(lat, 50), "p95": _pct(lat, 95),
                            "server_avg": _mean(srv), "server_p95": _pct(srv, 95),
                            "avg_answered_with_llm": _mean(r["server_latency_s"] for r in gen)}
    summary["tokens"] = {"avg_input": _mean(r.get("input_tokens") for r in gen),
                         "avg_output": _mean(r.get("output_tokens") for r in gen),
                         "total_cost_usd": round(sum(r.get("cost_usd") or 0 for r in ok), 6)}
    return summary


def write_markdown(summary: dict, path: Path) -> None:
    o = summary["overall"]
    lines = [f"# Evaluation: {summary['label']}", "",
             f"- Collection: `{summary['collection']}`, top-k: {summary['top_k']}",
             f"- Generation model: {(summary.get('generation') or {}).get('model')} "
             f"(mode: {(summary.get('generation') or {}).get('mode')}); judge model: {summary['judge_model']}",
             f"- Questions in set: {summary.get('questions_in_set')} - completed: {summary.get('completed')}, "
             f"failed: {summary.get('failed')}, pending: {summary.get('pending')}",
             f"- Request errors: {summary['request_errors']}, judge errors: {summary['judge_errors']}", "",
             "| Metric (answerable questions) | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in o.items()]
    lines += ["", "| Category | n | Metrics |", "|---|---|---|"]
    for cat, v in summary["by_category"].items():
        lines.append(f"| {cat} | {v['n']} | " + ", ".join(f"{k}={val}" for k, val in v.items() if k != "n") + " |")
    lat = summary["latency_s"]
    lines += ["", f"Latency (client): avg {lat['avg']} s, P50 {lat['p50']} s, P95 {lat['p95']} s; "
                  f"server avg {lat['server_avg']} s", "",
              f"Tokens per LLM call: input {summary['tokens']['avg_input']}, output {summary['tokens']['avg_output']}; "
              f"estimated generation cost {summary['tokens']['total_cost_usd']} USD"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(label: str, questions_file: Path, collection: str | None, top_k: int | None,
        limit: int | None = None, no_judge: bool = False, out_root: Path | None = None) -> dict:
    questions = json.loads(questions_file.read_text(encoding="utf-8"))["questions"]
    if limit:
        questions = questions[:limit]
    out = (out_root or Path(__file__).parent / "results") / label
    out.mkdir(parents=True, exist_ok=True)
    rows_file = out / "per_question.jsonl"
    done = {}
    if rows_file.exists():  # resume: keep rows that completed without errors
        for line in rows_file.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "error" not in r and "judge_error" not in r:
                done[r["id"]] = r
    todo = [q for q in questions if q["id"] not in done]
    print(f"[{label}] {len(done)} already done, {len(todo)} to run (workers={EVAL_WORKERS})", flush=True)

    judge = None if no_judge else metrics.Judge()
    serving = pipeline_info()
    print(f"[{label}] generation: {serving}", flush=True)
    rows = list(done.values())
    with ThreadPoolExecutor(max_workers=EVAL_WORKERS) as pool:
        futures = {pool.submit(evaluate_one, q, judge, collection, top_k): q for q in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            with rows_file.open("a", encoding="utf-8") as fh:  # checkpoint: survives a crash or kill
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            status = row.get("error") or row.get("judge_error") or ("abstained" if row.get("abstained") else "ok")
            print(f"[{label}] {i}/{len(todo)} {row['id']} {status} {row['client_latency_s']}s", flush=True)
    order = {q["id"]: i for i, q in enumerate(questions)}
    rows.sort(key=lambda r: order.get(r["id"], 1e9))
    rows_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    meta = {"label": label, "collection": collection or "default", "top_k": top_k or "default",
            "generation": serving,
            "judge_model": None if no_judge else metrics.JUDGE_MODEL,
            "questions_in_set": len(questions),
            "completed": sum("error" not in r and "judge_error" not in r for r in rows),
            "failed": sum("error" in r or "judge_error" in r for r in rows),
            "pending": len({q["id"] for q in questions} - {r["id"] for r in rows}),
            "judge_calls": judge.calls if judge else 0,
            "judge_tokens": {"input": judge.input_tokens, "output": judge.output_tokens} if judge else None,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    summary = summarise(rows, meta)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown(summary, out / "summary.md")
    print(json.dumps(summary["overall"], indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--questions", default=str(Path(__file__).parent / "questions.json"))
    ap.add_argument("--collection")
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-judge", action="store_true", help="skip LLM-judged metrics (retrieval metrics only)")
    a = ap.parse_args()
    run(a.label, Path(a.questions), a.collection, a.top_k, a.limit, a.no_judge)
