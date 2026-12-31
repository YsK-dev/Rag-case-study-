"""Prometheus metrics: how many requests, how long they take, and where the time goes."""

import time

from fastapi import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQUESTS = Counter("rag_http_requests_total", "HTTP requests", ["method", "route", "status"])
# A local model can take minutes to answer on a CPU, so the buckets go up to 5 minutes.
SLOW_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300)
REQUEST_SECONDS = Histogram("rag_http_request_seconds", "Time until the response is fully sent",
                            ["method", "route"], buckets=SLOW_BUCKETS)
RETRIEVAL_SECONDS = Histogram("rag_retrieval_seconds", "Time to find the passages", buckets=SLOW_BUCKETS)
GENERATION_SECONDS = Histogram("rag_generation_seconds", "Time to write the answer", ["model"],
                               buckets=SLOW_BUCKETS)
LLM_ERRORS = Counter("rag_llm_errors_total", "Questions the language model failed to answer", ["model"])


class MetricsMiddleware:
    """Counts requests under the route pattern, not the raw path, so file names and conversation
    ids do not each create a new time series. Streamed answers are timed to their last byte."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        status = "500"
        start = time.perf_counter()

        async def record_status(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = str(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, record_status)
        finally:
            route = getattr(scope.get("route"), "path", "unmatched")
            REQUESTS.labels(scope["method"], route, status).inc()
            REQUEST_SECONDS.labels(scope["method"], route).observe(time.perf_counter() - start)


def metrics_response() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
