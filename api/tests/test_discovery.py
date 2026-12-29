def test_bundle_endpoint(api):
    base = "/api/v1/bundle/P1?budget_cents="
    body = api.get(base + "35000").raise_for_status().json()
    assert {p["asin"] for p in body["items"]} == {"P3", "P4"}
    assert body["estimated_total_cents"] == 35000
    assert api.get(base + "3999").json()["items"] == []
    assert api.get(base + "4000").json()["estimated_total_cents"] == 4000
    assert api.get(base + "0").status_code == 422
    assert api.get(base + "100&max_items=9").status_code == 422


def test_modes_and_links(api):
    url = "/api/v1/similar/P3?search_all=true&diversity=1"
    rows = api.get(url).raise_for_status().json()["results"]
    assert len({r["category_id"] for r in rows[:2]}) == 2
    assert "diversity=1" in rows[0]["similar_link"]
    assert api.get(url + "&sort=price_asc").status_code == 422
    assert api.get(url + "&learned=true").status_code == 422
    assert api.get(url + "&axis=bought-together&learned=true").status_code == 503


def test_learned_policy(api):
    class Graph:
        def lookup(self, key, k):
            return {"P3": 2.0}

        def space(self, key):
            return None

        def degree(self, key):
            return 4

    api.app.state.neighbors = Graph()
    response = api.get("/api/v1/similar/P1?axis=bought-together&learned=true").raise_for_status()
    rows = response.json()["results"]
    assert all("learned_score" in c["evidence"] for c in rows)
    assert [p["score"] for p in rows] == sorted([p["score"] for p in rows], reverse=True)
    assert "learned=True" in rows[0]["similar_link"]


def test_blind_review(api):
    import pytest

    from offline.stages.review_pool import collect, export

    queue = list(collect(api, ["gloves"]))
    items = queue[0]["items"]
    assert len(items) == 4
    with pytest.raises(ValueError):
        export(queue, 8)
    for p in items:
        p["relevant"] = p["asin"] == "P2"
    assert export(queue, 50)[0]["relevant"] == ["P2"]
    assert export(queue, "lexical")[0]["request"] == {
        "query": "gloves",
        "lexical": True,
        "rerank_k": 0,
    }


def test_title_proxy(api, monkeypatch):
    import polars as pl

    from offline.stages import title_probe

    monkeypatch.setattr(title_probe, "QUERIES", [])
    source = pl.DataFrame({"asin": ["P2"], "title": ["warm gloves for winter weather a b c d e"]})
    cases, metrics = title_probe.probe(api, title_probe.sample(source, 1))
    assert metrics["8"]["hit@1"] == metrics["50"]["hit@1"] == 1
    assert all(p["relevant"] is None for p in cases[0]["items"])


def test_exclude_observed_partners(api):
    url = "/api/v1/similar/P1?unseen_only=true"
    assert api.get(url).status_code == 422
    url += "&axis=bought-together"
    assert api.get(url).status_code == 503

    class Graph:
        def lookup(self, key, k):
            return {"P3": 1.0}

        def space(self, key):
            return None

        def degree(self, key):
            return 2

        def direct(self, key):
            return {"P2", "P4"}

    api.app.state.neighbors = Graph()
    rows = api.get(url + "&learned=true").raise_for_status().json()["results"]
    assert [r["asin"] for r in rows] == ["P3"]
    assert "unseen_only=True" in rows[0]["similar_link"]
    assert rows[0]["evidence"]["dense_rank"] == 1
    assert api.get(url + "&category_id=5").raise_for_status().json()["results"] == []
