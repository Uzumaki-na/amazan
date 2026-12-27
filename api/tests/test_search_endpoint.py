"""Story 3.6 — /api/v1/search text endpoint tests.

Offline (fixture machinery in conftest.py): real embedded Qdrant + fake
encoder/reranker through the app's own container seam. Exercises the full
request flow — encode → ANN (filters) → rerank → confidence gate → sort.

Run (ML env — needs qdrant_client):
    .venv-ml/Scripts/python.exe -m pytest api/tests/test_search_endpoint.py -v
"""

from __future__ import annotations

import pytest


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
    # generic axis only: cosine vs fixture vectors is 0 -> below threshold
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


def test_metrics_exposed_after_api_traffic(api) -> None:
    """Story 3.10: amazan_api_request_seconds (route histogram) and the
    instrumentator's per-status metrics appear on /metrics after traffic."""
    from prometheus_client import REGISTRY

    api.post("/api/v1/search", json={"query": "gloves"})
    metrics = api.get("/metrics").text
    assert "amazan_api_request_seconds_count" in metrics
    count = REGISTRY.get_sample_value(
        "amazan_api_request_seconds_count", {"route": "/api/v1/search"}
    )
    assert count is not None and count >= 1.0

    # Path-parameterized routes must use the route template, not raw ASINs
    api.get("/api/v1/similar/P1?axis=textual")
    api.get("/api/v1/similar/P2?axis=textual")
    sim_count = REGISTRY.get_sample_value(
        "amazan_api_request_seconds_count", {"route": "/api/v1/similar/{asin}"}
    )
    assert sim_count is not None and sim_count >= 2.0
    assert (
        REGISTRY.get_sample_value(
            "amazan_api_request_seconds_count", {"route": "/api/v1/similar/P1"}
        )
        is None
    )


def test_sort_preserves_found_as_highest_relevance(api) -> None:
    base = api.post("/api/v1/search", json={"query": "warm winter work gloves"}).json()
    sorted_asc = api.post(
        "/api/v1/search", json={"query": "warm winter work gloves", "sort": "price_asc"}
    ).json()
    assert sorted_asc["found"]["asin"] == base["found"]["asin"]
    prices = [p["price"] for p in sorted_asc["similar"]]
    assert prices == sorted(prices)
