"""Custom Prometheus metrics for the amazan API (Story 3.10).

The fastapi-instrumentator covers generic HTTP metrics (request count and
duration by handler/method/status — error rates by status code come from
those). This module adds the amazan-specific gauges the AC asks for:

  - amazan_vram_bytes        GPU VRAM reserved after model warmup (< 6GB NFR)
  - amazan_api_request_seconds  per-route latency histogram with fine buckets
                             (p50/p95/p99 via histogram_quantile in PromQL)

Custom collectors are registered once at import (module-level singletons,
the prometheus_client default registry).
"""

from __future__ import annotations

import time

from prometheus_client import Gauge, Histogram

VRAM_BYTES = Gauge(
    "amazan_vram_bytes",
    "GPU VRAM reserved by the warm model set (torch.cuda.memory_reserved)",
)

API_LATENCY = Histogram(
    "amazan_api_request_seconds",
    "End-to-end wall latency of /api/v1 routes (encode + ANN + rerank)",
    labelnames=("route",),
    buckets=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 0.75, 1.0, 2.5, 5.0, 10.0),
)


def record_vram(reserved_bytes: float) -> None:
    VRAM_BYTES.set(reserved_bytes)


class RouteTimingMiddleware:
    """ASGI middleware: records amazan_api_request_seconds for /api/v1 routes.

    Uses the matched route template (e.g. /api/v1/similar/{asin}) instead of
    the raw request path to prevent unbounded Prometheus label cardinality.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or not scope.get("path", "").startswith("/api/v1"):
            await self.app(scope, receive, send)
            return
        start = time.perf_counter()
        try:
            await self.app(scope, receive, send)
        finally:
            matched = scope.get("route")
            route = getattr(matched, "path", None) or "unmatched"
            API_LATENCY.labels(route=route).observe(time.perf_counter() - start)
