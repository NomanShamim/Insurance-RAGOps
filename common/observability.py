"""FastAPI middleware that assigns request IDs, logs requests and records Prometheus metrics."""
import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from .logging_setup import request_id_var

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 30, 60)

HTTP_REQUESTS = Counter(
    "http_requests_total", "HTTP requests handled", ["service", "method", "path", "status"]
)
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds", "HTTP request latency", ["service", "method", "path"],
    buckets=LATENCY_BUCKETS,
)

_SKIP_LOG = {"/metrics", "/health"}


def instrument(app: FastAPI, service: str) -> None:
    log = logging.getLogger(service)

    @app.middleware("http")
    async def _observe(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(rid)
        start = time.perf_counter()
        status = 500
        # Use the route template (e.g. /ask) rather than the raw URL to keep label cardinality low.
        path = request.url.path
        try:
            response = await call_next(request)
            status = response.status_code
            route = request.scope.get("route")
            path = getattr(route, "path", path)
            response.headers["X-Request-ID"] = rid
            return response
        except Exception:
            log.exception("unhandled error", extra={"path": path})
            raise
        finally:
            elapsed = time.perf_counter() - start
            HTTP_REQUESTS.labels(service, request.method, path, str(status)).inc()
            HTTP_LATENCY.labels(service, request.method, path).observe(elapsed)
            if path not in _SKIP_LOG:
                log.info(
                    "request completed",
                    extra={"method": request.method, "path": path, "status": status,
                           "duration_ms": round(elapsed * 1000, 1)},
                )
            request_id_var.reset(token)

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
