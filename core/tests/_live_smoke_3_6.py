"""Story 3.6 live smoke — /api/v1/search against the real stack.

Real BGE-M3 encode + real Qdrant ANN (port-forwarded k3s collection, with
title/imgUrl payloads from the 3.6 rebuild) + real cross-encoder rerank.
Needs the qdrant port-forwards (6333 + 6334). Not part of the pytest suite.

    .venv-ml/Scripts/python.exe -m core.tests._live_smoke_3_6
"""

from __future__ import annotations

import asyncio
import time

import httpx

from api.main import create_app

QUERY = "walnut armchair mid-century"  # straight from the story AC


async def main() -> None:
    app = create_app()  # k3s-gpu tier, api.warmup=all -> all three models load
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            # warm the gRPC channel + ANN path
            await client.post("/api/v1/search", json={"query": QUERY})

            t0 = time.perf_counter()
            resp = await client.post("/api/v1/search", json={"query": QUERY})
            warm_ms = (time.perf_counter() - t0) * 1000
            assert resp.status_code == 200, resp.text
            body = resp.json()
            print(
                f"[1] '{QUERY}' in {warm_ms:.0f}ms — confidence {body['confidence']}, "
                f"total {body['total']}"
            )
            found = body["found"]
            if found:
                img = "yes" if found["image_url"] else "NO"
                print(
                    f"    found: {found['asin']} | {found['title'][:60]!r} | "
                    f"${found['price']} | {found['category']} | img {img}"
                )
                assert found["title"], "payload rebuild missing title"
                assert found["image_url"], "payload rebuild missing imgUrl"
            print(f"    similar[0..2]: {[p['title'][:40] for p in body['similar'][:3]]}")
            assert body["similar"], "empty similar list"
            assert all(p["title"] for p in body["similar"][:5])

            t0 = time.perf_counter()
            resp = await client.post(
                "/api/v1/search",
                json={
                    "query": "electric kettle",
                    "price_max": 100.0,
                    "min_stars": 4.0,
                    "sort": "price_asc",
                },
            )
            filt_ms = (time.perf_counter() - t0) * 1000
            body2 = resp.json()
            prices = [p["price"] for p in body2["similar"] if p["price"]]
            print(
                f"\n[2] filters+sort in {filt_ms:.0f}ms — total {body2['total']}, "
                f"prices asc: {prices[:5]}"
            )
            assert body2["total"] > 0, "filtered kettle query must have candidates when indexed"
            assert prices == sorted(prices)
            assert all((p["stars"] or 0) >= 4.0 for p in body2["similar"])

            resp = await client.post("/api/v1/search", json={"query": "qwzxv unmappable thing"})
            body3 = resp.json()
            print(
                f"\n[3] unmatched query — confidence {body3['confidence']}, "
                f"found {body3['found']}, shortlist {len(body3['shortlist'])}"
            )
            assert body3["confidence"] < 0.65

            # [4] image query: use a REAL corpus product's imgUrl (3.7)
            first = app.state.container.ann.client.scroll(
                collection_name="amazan-products", limit=1, with_payload=True
            )[0][0]
            img_url = first.payload["imgUrl"]
            t0 = time.perf_counter()
            resp = await client.post("/api/v1/search", json={"image_url": img_url})
            img_ms = (time.perf_counter() - t0) * 1000
            body4 = resp.json()
            top = body4["found"] or (body4["shortlist"] or body4["similar"])[0]
            print(
                f"\n[4] image_url query ({img_url[:60]}...) in {img_ms:.0f}ms — "
                f"confidence {body4['confidence']}, top {top['asin']} {top['title'][:40]!r}"
            )
            assert resp.status_code == 200
            assert body4["similar"] or body4["shortlist"], "image query returned nothing"

    print("\nLIVE SMOKE PASSED")


if __name__ == "__main__":
    asyncio.run(main())
