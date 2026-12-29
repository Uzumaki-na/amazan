from types import SimpleNamespace

import pytest

from core.recommendations import Ranking


def install(api, degree=1):
    api.app.state.neighbors = SimpleNamespace(degree=lambda key: degree if key == "P1" else 1)
    api.app.state.partners = SimpleNamespace(
        lookup=lambda key: [
            Ranking("P3", 0.92, {"listwise_score": 0.92, "proposal_rank": 7}),
            Ranking("P2", 0.43, {"listwise_score": 0.43, "proposal_rank": 1}),
            Ranking("deleted", 0.12, {"listwise_score": 0.12, "proposal_rank": 2}),
        ]
    )


URL = "/api/v1/similar/P1?axis=bought-together&partner_model=listwise"


def test_partner_model_validation_and_availability(api):
    assert api.get(URL).status_code == 503
    assert api.get(URL + "&learned=true").status_code == 422
    assert api.get(URL.replace("bought-together", "visual")).status_code == 422
    assert api.get(URL.replace("listwise", "missing")).status_code == 422
    assert api.get("/health").json()["listwise"] is False
    install(api)
    assert api.get(URL.replace("P1", "unknown")).status_code == 404
    assert api.get("/health").json()["listwise"] is True


def test_compiled_policy_filters_relevance_and_recursive_links(api, monkeypatch):
    install(api)
    ann = api.app.state.container.ann
    original = ann.get_points
    requests = []

    async def capture(keys, **kwargs):
        requests.append(keys)
        return await original(keys, **kwargs)

    monkeypatch.setattr(ann, "get_points", capture)
    body = api.get(URL).raise_for_status().json()
    assert len(requests) == 1
    assert body["total"] == 2
    assert [p["asin"] for p in body["results"]] == ["P3", "P2"]
    top = body["results"][0]
    assert top["score"] == pytest.approx(0.92)
    assert top["evidence"]["proposal_rank"] == 7
    assert "partner_model=listwise" in top["similar_link"]
    body = api.get(URL + "&sort=price_desc").raise_for_status().json()
    assert body["results"][0]["asin"] == "P2"
    assert body["results"][0]["evidence"]["relevance_rank"] == 2
    filtered = (
        api.get(URL + "&category_id=5&price_max=100&isBestSeller=true").raise_for_status().json()
    )
    assert [p["asin"] for p in filtered["results"]] == ["P2"]
    assert filtered["results"][0]["evidence"]["relevance_rank"] == 1
    assert api.get(URL + "&price_max=15").json()["results"] == []


def test_cold_profile_uses_text_without_graph_vector(api):
    install(api, degree=0)
    rows = api.get(URL + "&category_id=5").raise_for_status().json()["results"]
    assert [p["asin"] for p in rows] == ["P2"]
    assert rows[0]["score"] == pytest.approx(rows[0]["evidence"]["cold_score"], abs=1e-6)
    assert "graph" not in rows[0]["evidence"]


def test_adaptive_cold_search_uses_wider_budget(api, monkeypatch):
    install(api, degree=0)
    api.app.state.partners.cold = (400, 0.1, 0.015)
    ann = api.app.state.container.ann
    original = ann.search
    calls = []

    async def search(*args, **kwargs):
        calls.append(kwargs["top_k"])
        return await original(*args, **kwargs)

    monkeypatch.setattr(ann, "search", search)
    api.get(URL).raise_for_status()
    assert calls == [401]
