"""Story 3.10 — NFR-S1 verification: measured (not assumed) p95 latency.

Sequential end-to-end text searches through the real stack (BGE-M3 encode →
Qdrant ANN → cross-encoder rerank → response) on the k3s-gpu tier.
NFR-S1: p95 ≤ 300 ms. Requires the HNSW index GREEN (a yellow collection
serves brute-force scans and will fail the budget by orders of magnitude).

    # port-forwards 6333+6334 up, collection green, then:
    .venv-ml/Scripts/python.exe -m core.tests._bench_p95_3_10 [N]
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time

import httpx

from api.main import create_app

QUERIES = [
    "walnut armchair mid-century",
    "stainless steel electric kettle",
    "winter thermal work gloves",
    "cordless drill brushless",
    "noise cancelling headphones over ear",
    "standing desk converter",
    "non-stick frying pan 12 inch",
    "outdoor camping tent 4 person",
    "ergonomic mesh office chair",
    "mechanical keyboard tkl hot swappable",
]

NFR_P95_MS = 300.0


def _pct(sorted_times: list[float], p: float) -> float:
    idx = min(len(sorted_times) - 1, int(round(p / 100 * (len(sorted_times) - 1))))
    return sorted_times[idx]


async def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    app = create_app()  # k3s-gpu, api.warmup=all
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            # warm to steady state (like a long-running server): CUDA kernels,
            # gRPC channel, AND the Qdrant page cache for every measured query.
            # The memmapped index (8GB, 2.6 anti-OOM config) serves cold graph
            # pages from disk; steady-state RAM cache is the honest NFR regime.
            for _ in range(3):
                for q in QUERIES:
                    await client.post("/api/v1/search", json={"query": q})

            times: list[float] = []
            for i in range(n):
                q = QUERIES[i % len(QUERIES)]
                t0 = time.perf_counter()
                resp = await client.post("/api/v1/search", json={"query": q})
                dt = (time.perf_counter() - t0) * 1000
                assert resp.status_code == 200, resp.text[:200]
                assert resp.json()["total"] > 0, f"no candidates for {q!r}"
                times.append(dt)

    s = sorted(times)
    p50, p95, p99 = _pct(s, 50), _pct(s, 95), _pct(s, 99)
    print(f"\nN={n} sequential text searches (k3s-gpu, warm):")
    print(f"  min  {s[0]:7.1f} ms")
    print(f"  p50  {p50:7.1f} ms")
    print(f"  p95  {p95:7.1f} ms   (NFR-S1 budget: {NFR_P95_MS:.0f} ms)")
    print(f"  p99  {p99:7.1f} ms")
    print(f"  max  {s[-1]:7.1f} ms   mean {statistics.mean(times):.1f} ms")
    verdict = "PASS" if p95 <= NFR_P95_MS else "FAIL (is the collection green?)"
    print(f"\nNFR-S1 verdict: {verdict}")
    sys.exit(0 if p95 <= NFR_P95_MS else 1)


if __name__ == "__main__":
    asyncio.run(main())
