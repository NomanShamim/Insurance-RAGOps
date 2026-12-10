"""Structured JSON logging with a per-request correlation ID.

Every log line is one JSON object on stdout. Grafana Alloy ships container stdout
to Loki, where lines can be filtered with e.g. `{service="api"} | json | request_id="..."`.
"""
import contextvars
import json
import logging
import re
import sys
from datetime import datetime, timezone

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

# Defensive scrubbing: never let something that looks like an API key reach the logs.
_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),                      # Google API keys
    re.compile(r"(?i)(api[_-]?key|password|secret|token)=([^&\s\"']+)"),
]

_RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", None, None)).keys()) | {"message", "asctime"}


import os  # noqa: E402

# Exact values of configured secrets are always redacted, whatever their format.
_SECRET_VALUES = [v for k in ("GEMINI_API_KEY", "GRAFANA_ADMIN_PASSWORD")
                  if (v := os.getenv(k)) and len(v) >= 8 and not v.startswith("your-")]


def _scrub(value):
    if isinstance(value, str):
        for secret in _SECRET_VALUES:
            value = value.replace(secret, "***")
        for pattern in _SECRET_PATTERNS:
            value = pattern.sub(lambda m: (m.group(1) + "=***") if m.lastindex else "***", value)
    return value


class JsonFormatter(logging.Formatter):
    def __init__(self, service: str):
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "service": self.service,
            "logger": record.name,
            "request_id": request_id_var.get(),
            "message": _scrub(record.getMessage()),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = _scrub(value)
        if record.exc_info:
            payload["exception"] = _scrub(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def setup_logging(service: str, level: str = "INFO") -> logging.Logger:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(service))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    # Route uvicorn logs through the JSON formatter; silence the noisy access log
    # (our middleware logs every request with richer fields).
    for name in ("uvicorn", "uvicorn.error"):
        lg = logging.getLogger(name)
        lg.handlers = []
        lg.propagate = True
    logging.getLogger("uvicorn.access").disabled = True
    # httpx logs full URLs at INFO; keep it quiet.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    return logging.getLogger(service)
