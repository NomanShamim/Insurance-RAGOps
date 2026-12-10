"""Generates monitoring/grafana/dashboards/rag-overview.json (provisioned into Grafana).

Run:  python monitoring/grafana/build_dashboard.py
"""
import json
from pathlib import Path

PROM = {"type": "prometheus", "uid": "prometheus"}
LOKI = {"type": "loki", "uid": "loki"}
OUT = Path(__file__).parent / "dashboards" / "rag-overview.json"

panels: list[dict] = []
_y = 0
_next_id = 1


def _id() -> int:
    global _next_id
    _next_id += 1
    return _next_id


def row(title: str) -> None:
    global _y
    panels.append({"type": "row", "title": title, "id": _id(), "collapsed": False,
                   "gridPos": {"h": 1, "w": 24, "x": 0, "y": _y}})
    _y += 1


def ts(title, targets, x, w=8, h=8, unit="short", desc="", stack=False):
    panels.append({
        "type": "timeseries", "title": title, "id": _id(), "datasource": PROM, "description": desc,
        "gridPos": {"h": h, "w": w, "x": x, "y": _y},
        "fieldConfig": {"defaults": {"unit": unit, "custom": {
            "lineWidth": 2, "fillOpacity": 10, "showPoints": "never",
            "stacking": {"mode": "normal" if stack else "none"}}}, "overrides": []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}},
        "targets": [{"refId": chr(65 + i), "expr": e, "legendFormat": l, "datasource": PROM}
                    for i, (e, l) in enumerate(targets)]})


def stat(title, expr, x, w=4, h=4, unit="short", decimals=None, desc=""):
    defaults = {"unit": unit, "color": {"mode": "thresholds"},
                "thresholds": {"mode": "absolute", "steps": [{"color": "blue", "value": None}]}}
    if decimals is not None:
        defaults["decimals"] = decimals
    panels.append({
        "type": "stat", "title": title, "id": _id(), "datasource": PROM, "description": desc,
        "gridPos": {"h": h, "w": w, "x": x, "y": _y},
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "value", "graphMode": "area"},
        "targets": [{"refId": "A", "expr": expr, "datasource": PROM}]})


def logs(title, expr, x, w=12, h=10):
    panels.append({
        "type": "logs", "title": title, "id": _id(), "datasource": LOKI,
        "gridPos": {"h": h, "w": w, "x": x, "y": _y},
        "options": {"showTime": True, "wrapLogMessage": True, "sortOrder": "Descending",
                    "enableLogDetails": True, "prettifyLogMessage": False},
        "targets": [{"refId": "A", "expr": expr, "datasource": LOKI}]})


def nl(h):
    global _y
    _y += h


def q(quantile, metric, by="le", flt=""):
    return f'histogram_quantile({quantile}, sum by ({by}) (rate({metric}_bucket{flt}[1m])))'


ASK = '{service="api", path="/ask"}'

# ------------------------------------------------------------------ overview stats
row("Overview")
stat("Throughput (req/s)", f"sum(rate(http_requests_total{ASK}[1m]))", 0, unit="reqps", decimals=2)
stat("P95 latency", q(0.95, "rag_query_latency_seconds"), 4, unit="s", decimals=2)
stat("Error rate", f'sum(rate(http_requests_total{{service="api", path="/ask", status=~"5.."}}[5m])) / '
                   f'clamp_min(sum(rate(http_requests_total{ASK}[5m])), 1e-9)', 8, unit="percentunit", decimals=1)
stat("Vectors in Qdrant", 'max by (collection) (qdrant_collection_vectors{collection="insurance_policies"})', 12)
stat("Total tokens", "sum(llm_tokens_total)", 16,
     desc="Sum over replicas of input+output+thinking tokens since the replicas started")
stat("Estimated LLM cost (USD)", "sum(llm_cost_usd_total)", 20, unit="currencyUSD", decimals=4)
nl(4)

# ------------------------------------------------------------------ online pipeline
row("Online query pipeline")
ts("Request throughput (requests/s)", [
    (f"sum(rate(http_requests_total{ASK}[1m]))", "/ask total"),
    ('sum by (status) (rate(http_requests_total{service="api", path="/ask"}[1m]))', "status {{status}}"),
], 0, unit="reqps")
ts("End-to-end latency P50 / P95 / P99", [
    (q(0.50, "rag_query_latency_seconds"), "P50"),
    (q(0.95, "rag_query_latency_seconds"), "P95"),
    (q(0.99, "rag_query_latency_seconds"), "P99"),
], 8, unit="s")
ts("Error rate (% of /ask requests with 5xx)", [
    (f'100 * sum(rate(http_requests_total{{service="api", path="/ask", status=~"5.."}}[1m])) / '
     f'clamp_min(sum(rate(http_requests_total{ASK}[1m])), 1e-9)', "error %"),
], 16, unit="percent")
nl(8)
ts("Stage latency P95", [
    (q(0.95, "embedding_latency_seconds", flt='{kind="query"}'), "query embedding"),
    (q(0.95, "retrieval_latency_seconds"), "retrieval (embed + search)"),
    (q(0.95, "qdrant_query_latency_seconds"), "Qdrant search"),
    (q(0.95, "llm_generation_latency_seconds"), "LLM generation"),
], 0, unit="s")
ts("Stage latency P50", [
    (q(0.50, "embedding_latency_seconds", flt='{kind="query"}'), "query embedding"),
    (q(0.50, "retrieval_latency_seconds"), "retrieval"),
    (q(0.50, "qdrant_query_latency_seconds"), "Qdrant search"),
    (q(0.50, "llm_generation_latency_seconds"), "LLM generation"),
], 8, unit="s")
ts("Query outcomes & abstentions (per min)", [
    ("sum by (outcome) (rate(rag_queries_total[1m])) * 60", "{{outcome}}"),
    ("sum by (reason) (rate(rag_abstentions_total[1m])) * 60", "abstain: {{reason}}"),
], 16, unit="short")
nl(8)
ts("Retrieval statistics", [
    (q(0.5, "retrieval_top_score"), "median top-1 similarity"),
    ("sum(rate(retrieval_results_count_sum[1m])) / clamp_min(sum(rate(retrieval_results_count_count[1m])), 1e-9)",
     "avg chunks returned"),
], 0, unit="short")
ts("Requests in flight / backpressure rejections", [
    ("sum(rag_inflight_requests)", "in flight"),
    ("sum(rate(rag_backpressure_rejections_total[1m])) * 60", "rejected / min"),
], 8)
ts("Healthy replicas per service", [("count by (job) (up == 1)", "{{job}}")], 16)
nl(8)

# ------------------------------------------------------------------ LLM
row("LLM (Gemini) usage")
ts("Token consumption (tokens/min)", [
    ("sum by (type) (rate(llm_tokens_total[5m])) * 60", "{{type}}"),
], 0, unit="short")
ts("Estimated LLM cost (USD, cumulative)", [("sum by (model) (llm_cost_usd_total)", "{{model}}")], 8,
   unit="currencyUSD")
ts("LLM calls by outcome & retries (per min)", [
    ("sum by (outcome) (rate(llm_requests_total[1m])) * 60", "{{outcome}}"),
    ("sum(rate(llm_retries_total[1m])) * 60", "retries"),
], 16)
nl(8)

# ------------------------------------------------------------------ ingestion
row("Offline ingestion pipeline")
ts("Ingestion throughput", [
    ("sum(rate(ingestion_chunks_total[1m]))", "chunks/s (1m rate)"),
    ("max(ingestion_last_chunks_per_second)", "chunks/s of last document"),
    ("sum(rate(ingestion_documents_total{status=\"indexed\"}[5m])) * 60", "documents/min"),
], 0)
ts("Documents processed by status (cumulative)", [
    ("sum by (status) (ingestion_documents_total)", "{{status}}"),
], 8)
ts("Ingestion stage latency (P95)", [
    ('histogram_quantile(0.95, sum by (le, stage) (rate(ingestion_stage_seconds_bucket[15m])))', "{{stage}}"),
], 16, unit="s")
nl(8)

# ------------------------------------------------------------------ qdrant
row("Qdrant vector database")
ts("Vector count per collection", [("max by (collection) (qdrant_collection_vectors)", "{{collection}}")], 0)
ts("Qdrant query latency", [
    (q(0.50, "qdrant_query_latency_seconds"), "P50 (client side)"),
    (q(0.95, "qdrant_query_latency_seconds"), "P95 (client side)"),
], 8, unit="s")
ts("Qdrant storage (disk, all replicas)", [
    ("max by (collection) (qdrant_collection_storage_bytes)", "{{collection}}"),
], 16, unit="bytes")
nl(8)

# ------------------------------------------------------------------ resources
row("Resource utilisation per service")
ts("CPU (cores used)", [
    ("sum by (job) (rate(process_cpu_seconds_total{job!~\"prometheus|loki\"}[1m]))", "{{job}}"),
], 0, w=12, unit="short")
ts("Memory (resident)", [
    ("sum by (job) (process_resident_memory_bytes{job!~\"prometheus|loki\"})", "{{job}}"),
    ("sum(memory_resident_bytes{job=\"qdrant\"})", "qdrant (3 nodes)"),
], 12, w=12, unit="bytes")
nl(8)
ts("Qdrant cluster health (replicas)", [
    ("min(collection_active_replicas_min{job=\"qdrant\"})", "min active replicas of any shard"),
    ("max(collection_dead_replicas{job=\"qdrant\"})", "dead replicas"),
    ("count(up{job=\"qdrant\"} == 1)", "Qdrant nodes up"),
], 0, w=12)
ts("Qdrant points stored per node (local shard replicas)",
   [("sum by (instance) (collection_points{job=\"qdrant\", id=\"insurance_policies\"})", "{{instance}}")], 12, w=12)
nl(8)

# ------------------------------------------------------------------ logs
row("Centralized logs (Loki)")
logs("Errors and warnings (all services)",
     '{compose_service=~".+"} | json | level=~"error|warning"', 0)
logs("API gateway requests (request_id, duration_ms, retrieved docs)",
     '{compose_service="api"} | json | message=~"answered question|abstained.*|request completed"', 12)
nl(10)

dashboard = {
    "uid": "rag-overview", "title": "Insurance RAG - RAGOps overview", "tags": ["rag", "ragops"],
    "timezone": "browser", "schemaVersion": 39, "version": 1, "refresh": "10s",
    "time": {"from": "now-30m", "to": "now"}, "panels": panels, "editable": True,
}
OUT.write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
print(f"wrote {OUT} with {len(panels)} panels")
