"""Story 3.10 diagnosis — per-stage latency profile of /search (gpu tier).

Splits each request into encode / ANN / rerank wall time over the bench
queries to localize the bimodal slow mode (~2.5s) vs the fast mode (~150ms).

    .venv-ml/Scripts/python.exe -m core.tests._profile_stages_3_10
"""

from __future__ import annotations

import asyncio
import time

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


async def main() -> None:
    app = create_app()
    async with app.router.lifespan_context(app):
        enc = app.state.container.encoder
        ann = app.state.container.ann
        rr = app.state.container.reranker

        print(f"{'query':40s} {'encode':>7s} {'ann':>7s} {'rerank':>8s} {'total':>8s}")
        for q in QUERIES:
            t0 = time.perf_counter()
            vec = await enc.encode_text(q)
            t1 = time.perf_counter()
            cands = await ann.search(vec, top_k=50, vector_name="text_dense")
            t2 = time.perf_counter()
            await rr.rerank(q, cands)
            t3 = time.perf_counter()
            title_lens = sorted(len(str(c.payload.get("title") or "")) for c in cands)
            print(
                f"{q[:40]:40s} {(t1 - t0) * 1000:6.0f}m {(t2 - t1) * 1000:6.0f}m "
                f"{(t3 - t2) * 1000:7.0f}m {(t3 - t0) * 1000:7.0f}m"
                f"   titles p50={title_lens[25]} p95={title_lens[47]} max={title_lens[-1]} chars"
            )


if __name__ == "__main__":
    asyncio.run(main())
