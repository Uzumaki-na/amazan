"""Story 3.6 — /api/v1/search text endpoint tests.

Offline: real embedded Qdrant (fixture products) + keyword one-hot fake
encoder + bestseller-priority fake reranker, injected through the same
container seam the app uses. Exercises the full request flow — encode →
ANN (filters) → rerank → confidence gate → sort — without models.

Run (ML env — needs qdrant_client):
    .venv-ml/Scripts/python.exe -m pytest api/tests/test_search_endpoint.py -v
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("qdrant_client", reason="qdrant_client only installed in the ML env")

from fastapi.testclient import TestClient  # noqa: E402

import api.main as main_mod  # noqa: E402
from api.main import create_app  # noqa: E402
from core.adapters.qdrant_ann import QdrantAnnAdapter  # noqa: E402
from core.config import SharedConfig  # noqa: E402
from core.ports.ann import ScoredCandidate  # noqa: E402
from core.ports.encoder import EncoderPort  # noqa: E402
from core.ports.reranker import RerankerPort  # noqa: E402

AXES = {"glove": 0, "kettle": 1, "chair": 2}
GENERIC_AXIS = 3
DIM = 1024

PRODUCTS = [
    # asin, axis, title, price, stars, reviews, bestseller, bought, cat
    ("P1", 0, "Winter Work Gloves", 25.0, 4.5, 10, False, 5, "5"),
    ("P2", 0, "Premium Leather Gloves", 90.0, 4.8, 200, True, 100, "5"),  # ties P1 on ANN;
    # the bestseller-first reranker deterministically lifts it to found
    ("P3", 1, "Electric Gooseneck Kettle", 40.0, 4.0, 55, False, 30, "9"),
    ("P4", 2, "Walnut Armchair Mid-Century", 310.0, 4.9, 900, True, 500, "12"),
]


class KeywordEncoder(EncoderPort):
    """Pure one-hot by keyword; anything else lands on the generic axis
    (no fixture vector there -> all-zero similarities). Mirrors the real
    encoder's whitespace contract so the endpoint's 422 path is exercised."""

    async def encode_text(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("query text must be a non-empty string")
        v = [0.0] * DIM
        for kw, ax in AXES.items():
            if kw in text.lower():
                v[ax] = 1.0
        if not any(v):
            v[GENERIC_AXIS] = 1.0
        return v

    async def encode_image(self, image_bytes: bytes) -> list[float]:
        raise NotImplementedError("image path is Story 3.7")


class BestsellerFirstReranker(RerankerPort):
    """Deterministic reorder: bestsellers jump ahead — observable rerank effect.
    Honors the port contract's provenance (payload["ann_score"]) like the real
    adapter (3.5)."""

    async def rerank(self, query: str, candidates: list[ScoredCandidate]):
        from dataclasses import replace

        head, tail = candidates[:50], candidates[50:]
        ranked = sorted(
            head,
            key=lambda c: (not bool(c.payload.get("isBestSeller")), -c.score),
        )
        return [replace(c, payload={**c.payload, "ann_score": c.score}) for c in ranked] + tail


def _axis_vec(axis: int) -> list[float]:
    v = [0.0] * DIM
    v[axis] = 1.0
    return v


def _build_fake_container(cfg: SharedConfig):
    ann = QdrantAnnAdapter(cfg, embedded=True)
    from qdrant_client.models import Distance, PointStruct, VectorParams

    ann.client.create_collection(
        ann.collection,
        vectors_config={"text_dense": VectorParams(size=DIM, distance=Distance.COSINE)},
    )
    points = [
        PointStruct(
            id=i,
            vector={"text_dense": _axis_vec(axis)},
            payload={
                "asin": asin,
                "title": title,
                "imgUrl": f"https://img.example/{asin}.jpg",
                "category_id": cat,
                "category_name": {"5": "Tools", "9": "Kitchen", "12": "Furniture"}[cat],
                "price_normalized": price,
                "stars": stars,
                "reviews": reviews,
                "isBestSeller": best,
                "boughtInLastMonth": bought,
            },
        )
        for i, (asin, axis, title, price, stars, reviews, best, bought, cat) in enumerate(PRODUCTS)
    ]
    ann.client.upload_points(ann.collection, points=points, wait=True)
    return SimpleNamespace(
        ann=ann,
        encoder=KeywordEncoder(),
        reranker=BestsellerFirstReranker(),
        tier=cfg.deployment_tier,
    )


@pytest.fixture()
def api(monkeypatch):
    monkeypatch.setattr(main_mod, "build_container", _build_fake_container)
    app = create_app(SharedConfig(deployment_tier="hf-spaces-cpu", api_warmup="none"))
    with TestClient(app) as c:
        yield c


def test_found_confidence_similar(api) -> None:
    body = api.post("/api/v1/search", json={"query": "warm winter work gloves"}).json()
    assert body["total"] == 4
    assert body["confidence"] == pytest.approx(1.0)  # exact axis hit
    # rerank lifted the bestseller P2 (Premium Leather Gloves) over ANN-top P1
    assert body["found"]["asin"] == "P2"
    assert body["found"]["title"] == "Premium Leather Gloves"
    assert body["found"]["image_url"] == "https://img.example/P2.jpg"
    assert body["found"]["price"] == 90.0
    assert body["found"]["category"] == "Tools"
    assert body["found"]["is_best_seller"] is True
    assert body["found"]["ann_score"] is not None  # provenance kept
    assert body["shortlist"] == []
    # similar = final ranked list minus found: bestsellers first (fake reranker),
    # then by score -> P4 (bestseller, cos 0) before P1 (cos 1.0), then P3
    assert [p["asin"] for p in body["similar"]] == ["P4", "P1", "P3"]


def test_low_confidence_gives_shortlist(api) -> None:
    body = api.post("/api/v1/search", json={"query": "zzz unmatched qqq"}).json()
    # generic axis only: cosine vs fixture vectors is low -> below threshold
    assert body["found"] is None
    assert len(body["shortlist"]) > 0
    assert body["confidence"] < 0.65


def test_filters_pre_rerank(api) -> None:
    body = api.post(
        "/api/v1/search",
        json={"query": "gloves", "price_max": 50.0},
    ).json()
    asins = [p["asin"] for p in body["similar"]] + (
        [body["found"]["asin"]] if body["found"] else [p["asin"] for p in body["shortlist"]]
    )
    assert "P2" not in asins  # price 90 -> filtered out BEFORE rerank
    assert "P1" in asins  # the cheap glove survives

    body = api.post("/api/v1/search", json={"query": "gloves", "category_id": 5}).json()
    asins = {p["asin"] for p in body["similar"]} | (
        {body["found"]["asin"]} if body["found"] else {p["asin"] for p in body["shortlist"]}
    )
    assert asins == {"P1", "P2"}  # int 5 -> stored "5" matched; others excluded


def test_sort_price_and_popularity(api) -> None:
    body = api.post(
        "/api/v1/search", json={"query": "gloves kettle chair", "sort": "price_asc"}
    ).json()
    prices = [p["price"] for p in body["similar"]]
    assert prices == sorted(prices)

    body = api.post(
        "/api/v1/search", json={"query": "gloves kettle chair", "sort": "popularity"}
    ).json()
    bought = [p["bought_in_last_month"] for p in body["similar"]]
    assert bought == sorted(bought, reverse=True)


def test_whitespace_query_422(api) -> None:
    assert api.post("/api/v1/search", json={"query": "   "}).status_code == 422


def test_no_results(api) -> None:
    body = api.post("/api/v1/search", json={"query": "gloves", "price_max": 0.01}).json()
    assert body == {
        "found": None,
        "confidence": 0.0,
        "shortlist": [],
        "similar": [],
        "total": 0,
    }
