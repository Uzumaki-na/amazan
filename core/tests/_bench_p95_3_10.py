"""Story 3.10 — NFR-S1 verification: measured (not assumed) p95 latency.

Sequential end-to-end text searches through the real stack (encode → ANN →
rerank → response).

Tier-aware (3.10b): on k3s-gpu this is the NFR-S1 gate (p95 ≤ 300 ms,
requires the HNSW index GREEN). On cpu it is an honest
informational measurement — NFR-S1 is explicitly a Tier-0 budget; CPU text
encoding alone measures ~1.4 s (3.3), so the script reports and exits 0.

    # GPU tier (port-forwards 6333+6334 up, collection green):
    .venv-ml/Scripts/python.exe -m core.tests._bench_p95_3_10 100
    # CPU tier with embedded data (QDRANT_EMBEDDED_PATH set, models ~5GB):
    DEPLOYMENT_TIER=cpu QDRANT_EMBEDDED_PATH=deploy/hf-spaces/embedded-index \
        .venv-ml/Scripts/python.exe -m core.tests._bench_p95_3_10 20
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

from api.main import create_app

LATENCY_OUT = (
    Path(__file__).resolve().parents[2] / "Data(amazan)" / "eval" / "latency_bench.json"
)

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
    "wireless bluetooth earbuds waterproof",
    "cast iron skillet 10 inch pre seasoned",
    "mens leather bifold wallet rfid",
    "dog chew toys aggressive chewers",
    "organic green tea bags matcha",
    "usb c hub multiport hdmi adapter",
    "yoga mat thick non slip exercise",
    "stainless steel insulated travel mug",
    "led desk lamp dimmable usb charging",
    "memory foam pillow neck pain",
]

NFR_P95_MS = 300.0  # NFR-S1 — Tier 0 (k3s-gpu) budget only


def _pct(sorted_times: list[float], p: float) -> float:
    idx = min(len(sorted_times) - 1, int(round(p / 100 * (len(sorted_times) - 1))))
    return sorted_times[idx]


def _summary(times: list[float]) -> dict[str, float]:
    s = sorted(times)
    return {
        "min": round(s[0], 2),
        "p50": round(_pct(s, 50), 2),
        "p95": round(_pct(s, 95), 2),
        "p99": round(_pct(s, 99), 2),
        "max": round(s[-1], 2),
        "mean": round(statistics.mean(times), 2),
    }


async def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    app = create_app()  # k3s-gpu, api.warmup=all
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            # Cold pass: first-time unseen queries (honest cold-page signal)
            cold_times: list[float] = []
            for q in QUERIES:
                t0 = time.perf_counter()
                resp = await client.post("/api/v1/search", json={"query": q})
                dt = (time.perf_counter() - t0) * 1000
                assert resp.status_code == 200, resp.text[:200]
                assert resp.json()["total"] > 0, f"no candidates for {q!r}"
                cold_times.append(dt)

            # Warm to steady state (CUDA kernels, gRPC channel, Qdrant page cache)
            for _ in range(2):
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

    cold_s = _summary(cold_times)
    warm_s = _summary(times)
    cfg = app.state.config
    vram_mib = round(getattr(app.state, "vram_bytes", 0.0) / (1024 * 1024), 1)
    report = {
        "tier": cfg.deployment_tier,
        "protocol": "httpx.ASGITransport sequential",
        "unique_queries": len(QUERIES),
        "n_warm": n,
        "vram_reserved_mib": vram_mib,
        "cold_ms": cold_s,
        "warm_ms": warm_s,
        "nfr_p95_budget_ms": NFR_P95_MS,
        "nfr_passed": warm_s["p95"] <= NFR_P95_MS,
        "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    LATENCY_OUT.parent.mkdir(parents=True, exist_ok=True)
    LATENCY_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nCold ({len(QUERIES)} unseen queries): {cold_s}")
    print(f"Warm (N={n}, tier={cfg.deployment_tier}, VRAM={vram_mib} MiB): {warm_s}")
    print(f"Saved -> {LATENCY_OUT}")

    if cfg.is_cpu:
        print("\nCPU tier: informational measurement — NFR-S1 (p95 <= 300ms) is a k3s-gpu budget.")
        sys.exit(0)

    verdict = "PASS" if warm_s["p95"] <= NFR_P95_MS else "FAIL (is the collection green?)"
    print(f"\nNFR-S1 verdict: {verdict} (budget {NFR_P95_MS:.0f} ms)")
    sys.exit(0 if warm_s["p95"] <= NFR_P95_MS else 1)


if __name__ == "__main__":
    asyncio.run(main())
