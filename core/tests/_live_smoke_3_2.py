"""Story 3.2 live smoke — real search against the production Qdrant index.

Needs the port-forward (svc/qdrant 6333). Not part of the pytest suite:
run directly with the ML env.
    .venv-ml/Scripts/python.exe core/tests/_live_smoke_3_2.py
"""

from __future__ import annotations

import asyncio
import time

import numpy as np
import polars as pl

from core.adapters.qdrant_ann import QdrantAnnAdapter
from core.config import SharedConfig

TEXT_PARQUET = "Data(amazan)/embeddings/text.parquet"


async def main() -> None:
    cfg = SharedConfig.create()  # k3s-gpu tier from shared.yaml
    adapter = QdrantAnnAdapter(cfg, embedded=False)
    print(f"mode={adapter.mode} collection={adapter.collection}")

    # take a real product's text embedding as the query
    row = pl.read_parquet(TEXT_PARQUET, n_rows=1)
    query_asin = row["asin"][0]
    vec = np.frombuffer(row["embedding"][0], dtype=np.float16).astype(float).tolist()
    print(f"query product: {query_asin} ({len(vec)}-d)")

    t0 = time.perf_counter()
    hits = await adapter.search(vec, top_k=5)
    dt = (time.perf_counter() - t0) * 1000
    print(f"\n[1] text_dense top-5 in {dt:.0f}ms:")
    for h in hits:
        print(
            f"    {h.asin}  score={h.score:.4f}  cat={h.payload.get('category_name')!r}"
            f"  price={h.payload.get('price_normalized')}"
        )
    assert hits[0].asin == query_asin, "self should be the top-1 cosine match"
    assert all("category_name" in h.payload for h in hits)

    # named-vector axis: graph (64-d), using the same product's graph vector
    grow = pl.read_parquet("Data(amazan)/embeddings/graph.parquet").filter(
        pl.col("asin") == query_asin
    )
    gvec = np.frombuffer(grow["embedding"][0], dtype=np.float16).astype(float).tolist()
    t0 = time.perf_counter()
    ghits = await adapter.search(gvec, top_k=3, vector_name="graph")
    dt = (time.perf_counter() - t0) * 1000
    print(f"\n[2] graph-axis top-3 in {dt:.0f}ms: {[h.asin for h in ghits]}")

    # payload filter: restrict to the top hit's own category
    cat_id = hits[0].payload["category_id"]
    fhits = await adapter.search(vec, top_k=5, filter_dict={"category_id": cat_id})
    print(f"\n[3] category_id={cat_id} filter top-5: {[h.asin for h in fhits]}")
    assert all(h.payload["category_id"] == cat_id for h in fhits)

    # graceful degradation: wrong-port server -> [] after retries
    bad = QdrantAnnAdapter(
        SharedConfig(qdrant_url="http://localhost:1"),
        embedded=False,
        retry_count=2,
        retry_backoff=0.05,
    )
    t0 = time.perf_counter()
    empty = await bad.search(vec, top_k=3)
    print(f"\n[4] dead-server degradation: {empty!r} in {time.perf_counter() - t0:.1f}s")
    assert empty == []

    adapter.close()
    bad.close()
    print("\nLIVE SMOKE PASSED")


if __name__ == "__main__":
    asyncio.run(main())
