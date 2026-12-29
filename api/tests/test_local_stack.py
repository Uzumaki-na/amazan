"""Opt-in live service smoke test. Does not change the collection."""

import base64
import io
import os

import httpx
import pytest


@pytest.mark.skipif(not os.getenv("AMAZAN_TEST_URL"), reason="requires prepared local stack")
def test_live_retrieval():
    from PIL import Image

    with httpx.Client(base_url=os.environ["AMAZAN_TEST_URL"], timeout=45, trust_env=False) as api:
        health = api.get("/health").raise_for_status().json()
        assert health["two_hop"] and health["lexical"]
        stream = io.BytesIO()
        Image.new("RGB", (64, 64), "red").save(stream, "PNG")
        image = base64.b64encode(stream.getvalue()).decode()
        for req in (
            {"query": "mechanical keyboard", "lexical": True, "rerank_k": 8},
            {"query": "mechanical keyboard", "title_model": True},
            {"image": image},
            {"query": "red chair", "image": image, "image_weight": 0.4},
        ):
            body = api.post("/api/v1/search", json={**req, "top_k": 10}).raise_for_status().json()
            products = ([body["found"]] if body["found"] else []) + body["similar"]
            assert len({p["asin"] for p in products}) == 10
            if req.get("title_model"):
                scores = [p["evidence"]["title_score"] for p in products]
                assert scores == sorted(scores, reverse=True)
            if req.get("lexical"):
                assert any("bm25_rank" in p["evidence"] for p in products)
            if "image_weight" in req:
                assert all(p["evidence"]["image_weight"] == 0.4 for p in products)
        anchor = "B000EVU89I"
        path = f"/api/v1/similar/{anchor}?axis=bought-together&limit=5"
        items = api.get(path).raise_for_status().json()["results"]
        assert len(items) == 5 and all(p["asin"] != anchor for p in items)
        assert items[0]["evidence"]["relevance_rank"] == 1
        assert "adamic_adar" in items[0]["evidence"]
        api.get(items[0]["similar_link"]).raise_for_status()
        detail = (
            api.get(
                "/api/v1/explain/" + items[0]["asin"],
                params={"anchor_asin": anchor, "axis": "bought-together"},
            )
            .raise_for_status()
            .json()
        )
        assert detail["signals"]["graph_similarity"] == pytest.approx(
            items[0]["evidence"]["graph"], abs=0.001
        )


@pytest.mark.skipif(not os.getenv("AMAZAN_TEST_URL"), reason="requires prepared local stack")
def test_live_discovery():
    with httpx.Client(base_url=os.environ["AMAZAN_TEST_URL"], timeout=45, trust_env=False) as api:
        path = "/api/v1/similar/B000EVU89I?axis=bought-together&learned=true"
        ranked = api.get(path).raise_for_status().json()["results"]
        assert "learned_score" in ranked[0]["evidence"]
        diverse = api.get(path + "&diversity=1").raise_for_status().json()["results"]
        assert len({p["category_id"] for p in diverse}) >= len({p["category_id"] for p in ranked})
        kit = api.get("/api/v1/bundle/B000EVU89I?budget_cents=50000").raise_for_status().json()
        assert 0 < kit["estimated_total_cents"] <= 50000
        assert sum(round(100 * p["price"]) for p in kit["items"]) == kit["estimated_total_cents"]
        assert len({p["category_id"] for p in kit["items"]}) == len(kit["items"])


@pytest.mark.skipif(not os.getenv("AMAZAN_TEST_URL"), reason="requires prepared local stack")
def test_live_title_lookup():
    with httpx.Client(base_url=os.environ["AMAZAN_TEST_URL"], timeout=45, trust_env=False) as api:
        body = (
            api.post(
                "/api/v1/search",
                json={"query": "mechanical keyboard", "title_lookup": True, "top_k": 5},
            )
            .raise_for_status()
            .json()
        )
        rows = ([body["found"]] if body["found"] else []) + body["similar"]
        assert len(rows) == 5
        levels = [p["evidence"]["title_match"] for p in rows]
        assert levels == sorted(levels, reverse=True)
        assert levels[0] > 0
        assert all(p["ann_score"] is None for p in rows)


@pytest.mark.skipif(not os.getenv("AMAZAN_TEST_URL"), reason="requires prepared local stack")
def test_live_unseen_partners():
    from core.neighbors import Neighbors
    from offline.stages.neighbors import DATA

    anchor = "B000EVU89I"
    graph = Neighbors(DATA / "graph/neighbors-full.npz", split="full")
    known = graph.direct(anchor)
    assert known
    with httpx.Client(base_url=os.environ["AMAZAN_TEST_URL"], timeout=45, trust_env=False) as api:
        path = (
            f"/api/v1/similar/{anchor}?axis=bought-together&learned=true&unseen_only=true&limit=100"
        )
        rows = api.get(path).raise_for_status().json()["results"]
        assert rows and not known.intersection(r["asin"] for r in rows)
        assert all("unseen_only=True" in r["similar_link"] for r in rows)


@pytest.mark.skipif(not os.getenv("AMAZAN_TEST_URL"), reason="requires prepared local stack")
def test_live_listwise():
    from core.neighbors import Neighbors
    from core.partners import DEFAULT_PROFILES, PartnerIndex
    from offline.stages.neighbors import DATA

    anchor = "B000EVU89I"
    graph = Neighbors(DATA / "graph/neighbors-full.npz", split="full")
    from pathlib import Path

    index = PartnerIndex(Path(os.environ.get("AMAZAN_PARTNERS") or DEFAULT_PROFILES), graph)
    expected = index.lookup(anchor)
    assert len(expected) == 100
    with httpx.Client(base_url=os.environ["AMAZAN_TEST_URL"], timeout=45, trust_env=False) as api:
        assert api.get("/ready").raise_for_status().json()["status"] == "ready"
        assert api.get("/health").raise_for_status().json()["listwise"]
        path = f"/api/v1/similar/{anchor}?axis=bought-together&partner_model=listwise&limit=100"
        resp = api.get(path).raise_for_status()
        assert "points;dur=" in resp.headers["server-timing"]
        rows = resp.json()["results"]
        assert [r["asin"] for r in rows] == [r.asin for r in expected]
        assert not graph.direct(anchor).intersection(r["asin"] for r in rows)
        for row, profile in zip(rows, expected, strict=True):
            assert row["score"] == pytest.approx(profile.score, abs=1e-6)
        chosen = rows[0]["category_id"]
        filtered = api.get(path + f"&category_id={chosen}").raise_for_status().json()["results"]
        assert [r["asin"] for r in filtered] == [
            r["asin"] for r in rows if r["category_id"] == chosen
        ]
        assert "partner_model=listwise" in filtered[0]["similar_link"]
        cold = api.get(path.replace(anchor, "B014TMV5YE")).raise_for_status().json()["results"]
        assert cold and "cold_score" in cold[0]["evidence"]
