"""Story 3.8 — GET /api/v1/similar/{asin} tests (offline, conftest fixtures).

The collaborative axis combines text with graph scores within a shared model.
Products without graph evidence fall back to dense retrieval.

Run (ML env):
    .venv-ml/Scripts/python.exe -m pytest api/tests/test_similar_endpoint.py -v
"""

from __future__ import annotations


def test_default_axis_textual_and_category_scope(api) -> None:
    body = api.get("/api/v1/similar/P1?limit=10").json()
    assert body["asin"] == "P1"
    assert body["axis"] == "textual"  # default from shared.yaml (FR-2.2)
    # category scope (FR-2.4): P1 is cat 5 -> only P2 survives; P3/P9-cat and
    # P4/furniture-cat are out; P1 itself never returned
    assert [p["asin"] for p in body["results"]] == ["P2"]
    assert body["total"] == 1
    # recursive navigation link (FR-2.3)
    assert body["results"][0]["similar_link"] == "/api/v1/similar/P2?axis=textual&limit=10"


def test_search_all_disables_category_scope(api) -> None:
    body = api.get("/api/v1/similar/P1?search_all=true&limit=10").json()
    asins = [p["asin"] for p in body["results"]]
    assert "P1" not in asins  # self still excluded
    assert set(asins) == {"P2", "P3", "P4"}
    assert asins[0] == "P2"  # text axis 0: cos 1.0 (P1 excluded, P2 next)


def test_visual_axis(api) -> None:
    body = api.get("/api/v1/similar/P1?axis=visual&search_all=true").json()
    assert body["axis"] == "visual"
    assert body["results"][0]["asin"] == "P2"  # image blend -> cos 0.9, highest non-self


def test_bought_together_blends_comparable_graph_scores(api) -> None:
    body = api.get("/api/v1/similar/P1?axis=bought-together&search_all=true").json()
    assert body["axis"] == "bought-together"
    assert body["results"][0]["asin"] == "P2"
    by_id = {r["asin"]: r for r in body["results"]}
    assert by_id["P3"]["evidence"]["graph"] == 1
    assert by_id["P3"]["score"] == 0.35


def test_unknown_asin_404(api) -> None:
    resp = api.get("/api/v1/similar/B0NOPE")
    assert resp.status_code == 404
    assert "unknown ASIN" in resp.json()["detail"]


def test_missing_graph_falls_back_to_dense(api) -> None:
    # P4 is a partial point: no graph vector (like the dead-image 226)
    resp = api.get("/api/v1/similar/P4?axis=bought-together")
    assert resp.status_code == 200
    assert all("graph" not in p["evidence"] for p in resp.json()["results"])


def test_filters_and_limit(api) -> None:
    body = api.get("/api/v1/similar/P1?search_all=true&price_max=50").json()
    assert {p["asin"] for p in body["results"]} <= {"P2", "P3"}  # P4 (310) out
    assert "P2" not in [p["asin"] for p in body["results"]]  # 90 > 50

    body = api.get("/api/v1/similar/P1?search_all=true&limit=1").json()
    assert len(body["results"]) == 1


def test_sort_price_asc(api) -> None:
    body = api.get("/api/v1/similar/P1?search_all=true&sort=price_asc").json()
    prices = [p["price"] for p in body["results"]]
    assert prices == sorted(prices)
