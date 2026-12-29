import polars as pl
import pytest

from core.lexical import search_titles, title_match
from offline.stages.lexical import build


@pytest.mark.parametrize(
    "q,title,expected",
    [
        ("USB-C 3", "USB C 3", 3),
        ("USB C", "USB-C Adapter", 2),
        ("usb c", "White USB-C Adapter", 1),
        ("usb c", "White USB cable", 0),
        ("a a", "a b a", 0),
        ("", "chair", 0),
        ("!!!", "!!!", 0),
    ],
)
def test_token_boundaries(q, title, expected):
    assert title_match(q, title) == expected


@pytest.fixture
def titles(api, tmp_path, monkeypatch):
    path = tmp_path / "titles.sqlite"
    source = tmp_path / "products.parquet"
    pl.DataFrame(
        {
            "asin": ["P1", "P2", "P3", "P4"],
            "title": [
                "Winter Work Gloves",
                "Premium Leather Gloves",
                "Electric Gooseneck Kettle",
                "Walnut Armchair Mid-Century",
            ],
        }
    ).write_parquet(source)
    build(source, path)
    monkeypatch.setattr(api.app.state, "title_index", path)
    return path


def test_phrase_and_filters(api, titles):
    assert search_titles(titles, "winter gloves", 10) == ["P1"]
    assert search_titles(titles, "winter gloves", 10, phrase=True) == []
    assert search_titles(titles, "work gloves", 10, phrase=True) == ["P1"]
    req = {"query": "work gloves", "title_lookup": True, "top_k": 1}
    body = api.post("/api/v1/search", json=req).raise_for_status().json()
    assert body["found"]["asin"] == "P1"
    assert body["found"]["evidence"]["title_match"] == 1
    filtered = api.post("/api/v1/search", json={**req, "price_min": 80}).json()
    assert filtered["found"]["asin"] == "P2"
    assert filtered["found"]["evidence"]["title_match"] == 0
    for extra in [{"rerank_k": 8}, {"image": "abc"}]:
        assert api.post("/api/v1/search", json={**req, **extra}).status_code == 422


def test_probe_tracks_shortlist_without_double_counting(api, titles):
    from offline.stages.benchmark_lookup import compare

    report = compare(api, [("prefix", "winter work", "P1"), ("interior", "gooseneck kettle", "P3")])
    assert report["all"]["phrase"]["hit@1"] == 1


def test_esci_title_model_and_filters(api, titles):
    req = {"query": "winter work gloves", "title_model": True, "top_k": 1}
    body = api.post("/api/v1/search", json=req).raise_for_status().json()
    assert body["found"]["asin"] == "P1"
    assert body["found"]["evidence"]["title_score"] > 0
    filtered = api.post("/api/v1/search", json={**req, "price_min": 80}).json()
    assert filtered["found"]["asin"] == "P2"
    for extra in [{"rerank_k": 1}, {"title_lookup": True}, {"image": "abc"}]:
        assert api.post("/api/v1/search", json={**req, **extra}).status_code == 422
