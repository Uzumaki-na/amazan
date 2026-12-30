import asyncio
import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from api.demo import app
from api.limits import RequestLimits
from api.showcase import cases, data


def test_all_frozen_rows_and_provenance():
    manifest = json.loads(Path("benchmarks/partner-build.json").read_bytes())
    for key in ("model_sha256", "table_sha256"):
        assert manifest[key] == data[key]
    assert len(cases) == 576
    for anchor, case in cases.items():
        assert set(case) == {"ranked", "category", "pool_size", "text_order"}
        ranked = case["ranked"]
        assert len(ranked) == len({r["product"] for r in ranked}) == 10
        assert len(set(case["text_order"])) == 10
        assert ranked == sorted(ranked, key=lambda r: -r["score"])
        for r in ranked:
            assert set(r) == {"product", "score", "text", "image", "adamic_adar", "proposal_rank"}
        codes = {r["product"] for r in ranked} | set(case["text_order"])
        assert anchor not in codes
        assert all(re.fullmatch("P[0-9]{5}", k) for k in codes | {anchor})


def test_showcase_browse_and_budget():
    with TestClient(app) as client:
        meta = client.get("/showcase").json()
        assert len(meta["categories"]) == 18
        result = client.get(meta["example"]).json()
        assert result["precomputed"]
        assert result["illustrative_bundle"]["total_cents"] <= 9000
        key = result["anchor"]
        assert (
            client.get(f"/showcase/{key}?budget_cents=0").json()["illustrative_bundle"]["items"]
            == []
        )
        assert client.get("/showcase/missing").status_code == 404
        assert client.get("/showcase/anchors?limit=51").status_code == 422
        assert client.get("/showcase/anchors?category=electronics").json()["total"] == 32
        assert client.get("/metrics").status_code == 404


def test_limits_count_streamed_bytes_and_release_slots():
    async def run():
        service = RequestLimits(None, public=True)
        service.max_bytes = 3
        scope = {"type": "http", "method": "POST", "path": "/api/v1/search", "headers": []}
        replies = []

        async def send(msg):
            replies.append(msg)

        async def receive():
            return {"type": "http.request", "body": b"ab", "more_body": True}

        await service(scope, receive, send)
        assert replies[0]["status"] == 413 and service.inflight == 0
        service.inflight = 8
        await service(scope, receive, send)
        assert replies[-2]["status"] == 429 and service.inflight == 8

    asyncio.run(run())


def test_rate_replenishes_and_bounds_memory():
    time = [0.0]
    service = RequestLimits(None, public=True, clock=lambda: time[0])
    assert all(service.allowed("a") for _ in range(30))
    assert not service.allowed("a") and service.allowed("b")
    time[0] += 1
    assert service.allowed("a") and not service.allowed("a")
    for n in range(4200):
        service.allowed(str(n))
    assert len(service.peers) == 4096
