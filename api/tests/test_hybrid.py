from urllib.parse import parse_qs, urlsplit

import pytest


def test_winner_confidence_is_not_first_ann_score(api):
    body = api.post("/api/v1/search", json={"query": "kettle"}).json()
    # Bestseller-first fake promotes a product with zero cosine.
    assert body["confidence"] == 0
    assert body["found"] is None
    fast = api.post("/api/v1/search", json={"query": "kettle", "rerank_k": 0}).json()
    assert fast["found"]["asin"] == "P3"
    assert fast["confidence"] == 1


@pytest.mark.parametrize(
    "extra",
    [
        {"price_min": 10, "price_max": 1},
        {"image": "a", "image_url": "https://example.org"},
        {"image_weight": 0.4},
        {"image": " "},
        {"rerank_k": -1},
    ],
)
def test_invalid_requests(api, extra):
    assert api.post("/api/v1/search", json={"query": "chair", **extra}).status_code == 422


def test_recursive_filter_roundtrip(api):
    url = (
        "/api/v1/similar/P1?axis=bought-together&category_id=5&category_id=9"
        "&price_max=50&sort=price_asc&search_all=true"
    )
    body = api.get(url).json()
    assert [p["asin"] for p in body["results"]] == ["P3"]
    link = body["results"][0]["similar_link"]
    query = parse_qs(urlsplit(link).query)
    assert query["category_id"] == ["5", "9"]
    assert query["price_max"] == ["50.0"]
    assert query["sort"] == ["price_asc"]
    assert api.get(link).status_code == 200
    assert api.get("/api/v1/similar/P1?price_min=9&price_max=1").status_code == 422


def test_two_hop_filters_and_explanations(api):
    class Graph:
        def lookup(self, key, k):
            return {"P3": 2.0}

        def space(self, key):
            return None

    api.app.state.neighbors = Graph()
    url = "/api/v1/similar/P1?axis=bought-together"
    top = api.get(url).json()["results"][0]
    assert top["asin"] == "P3"
    assert top["evidence"]["two_hop_rank"] == 1
    assert top["evidence"]["rank_without_two_hop"] == 2
    assert top["evidence"]["relevance_rank"] == 1
    assert top["score"] == pytest.approx(2 / 11 + 1 / 12, abs=1e-6)
    limited = api.get(url + "&category_id=5").json()["results"]
    assert [r["asin"] for r in limited] == ["P2"]


def test_lexical_index_and_filter_intersection(api, tmp_path, monkeypatch):
    import polars as pl

    from core.lexical import search_titles
    from offline.stages.lexical import build

    path = tmp_path / "titles.sqlite"
    monkeypatch.setattr(api.app.state, "title_index", path)
    req = {"query": "gloves", "lexical": True, "rerank_k": 0}
    assert api.post("/api/v1/search", json=req).status_code == 503
    source = tmp_path / "source.parquet"
    pl.DataFrame(
        {"asin": ["P1", "P2", "P3"], "title": ["winter gloves", "gloves", "kettle"]}
    ).write_parquet(source)
    assert build(source, path) == 3
    assert search_titles(path, 'gloves " OR *', 3) == []
    assert search_titles(path, "gloves", 3) == ["P2", "P1"]
    resp = api.post("/api/v1/search", json={**req, "price_max": 50}).json()
    assert resp["found"]["asin"] == "P1"
    assert resp["found"]["evidence"]["bm25_rank"] == 1
    assert "P2" not in {p["asin"] for p in resp["similar"]}


def test_joint_overfetch_and_threshold(api):
    import base64

    api.app.state.config.joint_threshold = 0.9
    req = {
        "query": "chair",
        "image": base64.b64encode(b"IMG-GLOVE").decode(),
        "image_weight": 0.8,
        "top_k": 1,
    }
    body = api.post("/api/v1/search", json=req).json()
    assert body["found"] is None
    assert body["shortlist"][0]["asin"] == "P1"
    assert body["confidence"] == pytest.approx(0.8)


def test_embedded_cross_partition_graph_is_not_used(api):
    ann = api.app.state.container.ann
    ann.client.set_payload(
        ann.collection, payload={"graph_space": "other"}, points=[ann._point_id("P3")]
    )
    results = api.get("/api/v1/similar/P1?axis=bought-together").json()["results"]
    assert "graph" not in next(c for c in results if c["asin"] == "P3")["evidence"]
    signals = api.get("/api/v1/explain/P3?anchor_asin=P1").json()["signals"]
    assert signals["graph_similarity"] is None
