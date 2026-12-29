import re

import pytest


def test_traces_are_bounded_and_omit_user_inputs(api):
    resp = api.post("/api/v1/search", json={"query": "secretterm"})
    assert resp.status_code == 200
    timing = resp.headers["server-timing"]
    assert re.search(r"ann;dur=\d+\.\d+", timing)
    assert "total;dur=" in timing
    assert re.fullmatch("[0-9a-f]{32}", resp.headers["x-request-id"])
    second = api.get("/api/v1/similar/P1")
    assert second.headers["x-request-id"] != resp.headers["x-request-id"]
    metrics = api.get("/metrics").text
    assert "amazan_stage_seconds_count" in metrics
    assert "secretterm" not in timing + metrics
    assert resp.headers["x-request-id"] not in metrics


def test_readiness_rechecks_collection_and_recovers(api, monkeypatch):
    ann = api.app.state.container.ann
    assert api.get("/ready").status_code == 200
    original = ann.check_connection

    async def down():
        raise ConnectionError("private back-end message")

    monkeypatch.setattr(ann, "check_connection", down)
    unavailable = api.get("/ready")
    assert unavailable.status_code == 503 and "private" not in unavailable.text
    assert api.get("/health").status_code == 200
    monkeypatch.setattr(ann, "check_connection", original)
    assert api.get("/ready").status_code == 200


@pytest.mark.parametrize("method", ["query_points", "retrieve"])
def test_outages_return_retryable_503_instead_of_empty_or_not_found(api, monkeypatch, method):
    ann = api.app.state.container.ann

    def down(**kwargs):
        raise ConnectionError("connection refused")

    monkeypatch.setattr(ann.client, method, down)
    ann._retry_count = 0
    resp = (
        api.post("/api/v1/search", json={"query": "glove"})
        if method == "query_points"
        else api.get("/api/v1/similar/P1")
    )
    assert resp.status_code == 503
    assert resp.headers["retry-after"] == "1"
    assert "connection" not in resp.text


def test_reranker_failure_falls_back_to_retrieval_with_explicit_signal(api, monkeypatch):
    async def fail(*args):
        raise RuntimeError("backend unavailable")

    monkeypatch.setattr(api.app.state.container.reranker, "rerank", fail)
    body = api.post("/api/v1/search", json={"query": "kettle"}).raise_for_status().json()
    assert body["degraded"] == ["reranker"]
    assert body["found"]["asin"] == "P3"
    assert body["found"]["ann_score"] is None
    assert body["confidence"] == 1


def test_collection_loss_gives_retryable_unavailability_and_fails_readiness(api):
    ann = api.app.state.container.ann
    ann.client.delete_collection(ann.collection)
    assert api.get("/ready").status_code == 503
    for resp in (api.post("/api/v1/search", json={"query": "lamp"}), api.get("/api/v1/similar/P1")):
        assert resp.status_code == 503
        assert resp.headers["retry-after"] == "1"
        assert ann.collection not in resp.text
