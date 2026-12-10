"""Service-to-service REST calls with timeouts and *bounded* retries.

Only transient failures are retried (connection errors, timeouts, 502/503/504).
The request ID is forwarded so a single query can be followed across services in Loki.
"""
import logging

import httpx
from tenacity import (AsyncRetrying, retry_if_exception, stop_after_attempt,
                      wait_exponential_jitter)

from .logging_setup import request_id_var

log = logging.getLogger("http_client")

RETRYABLE_STATUS = {502, 503, 504}


class UpstreamError(Exception):
    def __init__(self, service: str, status: int | None, detail: str):
        super().__init__(f"{service} failed (status={status}): {detail}")
        self.service = service
        self.status = status
        self.detail = detail


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
        return True
    return isinstance(exc, UpstreamError) and exc.status in RETRYABLE_STATUS


async def post_json(client: httpx.AsyncClient, service: str, url: str, payload: dict,
                    timeout: float, attempts: int = 3) -> dict:
    """POST JSON and return the decoded body, retrying transient errors up to `attempts` times."""
    headers = {"X-Request-ID": request_id_var.get()}
    try:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(attempts),
            wait=wait_exponential_jitter(initial=0.2, max=2.0),
            retry=retry_if_exception(_is_transient),
            reraise=True,
        ):
            with attempt:
                n = attempt.retry_state.attempt_number
                if n > 1:
                    log.warning("retrying upstream call", extra={"upstream": service, "attempt": n})
                resp = await client.post(url, json=payload, headers=headers, timeout=timeout)
                if resp.status_code >= 400:
                    try:
                        detail = resp.json().get("detail", resp.text)
                    except ValueError:
                        detail = resp.text
                    raise UpstreamError(service, resp.status_code, str(detail)[:500])
                return resp.json()
    except UpstreamError:
        raise
    except (httpx.TransportError, httpx.TimeoutException) as exc:
        raise UpstreamError(service, None, f"{type(exc).__name__}: {exc}") from exc
    raise UpstreamError(service, None, "unreachable")  # pragma: no cover
