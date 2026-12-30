"""Story 3.2 — Qdrant ANN adapter tests.

Runs against Qdrant's embedded in-memory engine — no cluster needed — so the
real search path (named vectors, filter translation, result mapping, retry
and degradation semantics) is exercised offline. Skipped automatically in
environments without qdrant_client (the light workspace env).

Run in the ML env:
    .venv-ml/Scripts/python.exe -m pytest core/tests/test_qdrant_ann.py -v
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("qdrant_client", reason="qdrant_client only installed in the ML env")

from core.adapters.qdrant_ann import QdrantAnnAdapter, _build_filter  # noqa: E402
from core.config import SharedConfig  # noqa: E402

DIM = {"text_dense": 1024, "image": 512, "graph": 64}


def _axis_vec(axis: str, index: int) -> list[float]:
    """Unit vector with a 1.0 at `index` — clean cosine-similarity structure."""
    v = [0.0] * DIM[axis]
    v[index % DIM[axis]] = 1.0
    return v


@pytest.fixture()
def adapter() -> QdrantAnnAdapter:
    """Embedded adapter with a tiny 4-product collection (like amazan-products)."""
    from qdrant_client.models import Distance, PointStruct, VectorParams

    a = QdrantAnnAdapter(SharedConfig(deployment_tier="cpu"), embedded=True)
    vectors = {name: VectorParams(size=d, distance=Distance.COSINE) for name, d in DIM.items()}
    a.client.create_collection(a.collection, vectors_config=vectors)
    products = [
        # asin, text-axis, image-axis, payload
        (
            "A",
            0,
            0,
            {
                "asin": "A",
                "category_id": 1,
                "category_name": "Tools",
                "price_normalized": 10.0,
                "stars": 4.5,
                "reviews": 100,
                "isBestSeller": False,
                "boughtInLastMonth": 5,
            },
        ),
        (
            "B",
            1,
            1,
            {
                "asin": "B",
                "category_id": 2,
                "category_name": "Beauty",
                "price_normalized": 40.0,
                "stars": 3.0,
                "reviews": 50,
                "isBestSeller": False,
                "boughtInLastMonth": 2,
            },
        ),
        (
            "C",
            0,
            2,
            {
                "asin": "C",
                "category_id": 1,
                "category_name": "Tools",
                "price_normalized": 80.0,
                "stars": 4.9,
                "reviews": 900,
                "isBestSeller": True,
                "boughtInLastMonth": 500,
            },
        ),
        (
            "D",
            2,
            1,
            {
                "asin": "D",
                "category_id": 3,
                "category_name": "Toys",
                "price_normalized": 25.0,
                "stars": 5.0,
                "reviews": 10,
                "isBestSeller": True,
                "boughtInLastMonth": 20,
            },
        ),
    ]
    points = [
        PointStruct(
            id=a._point_id(payload["asin"]),
            vector={
                "text_dense": _axis_vec("text_dense", t),
                "image": _axis_vec("image", im),
                "graph": _axis_vec("graph", i),
            },
            payload=payload,
        )
        for i, (_, t, im, payload) in enumerate(products)
    ]
    a.client.upload_points(a.collection, points=points, wait=True)
    yield a
    a.close()


def _search(a: QdrantAnnAdapter, **kwargs):
    kwargs.setdefault("vector", _axis_vec("text_dense", 0))
    return asyncio.run(a.search(**kwargs))


def test_search_returns_scored_candidates_with_full_payload(adapter) -> None:
    results = _search(adapter, top_k=4)
    # A and C share the query's text axis (cosine 1.0, tie order arbitrary);
    # B and D are orthogonal to it (cosine 0.0).
    assert {r.asin for r in results[:2]} == {"A", "C"}
    assert all(r.score == pytest.approx(1.0) for r in results[:2])
    assert {r.asin for r in results[2:]} == {"B", "D"}
    top = results[0]
    assert top.score == pytest.approx(1.0)
    assert top.payload["category_name"] == "Tools"  # all stored payload fields flow through
    assert {k for k in top.payload} == {
        "asin",
        "category_id",
        "category_name",
        "price_normalized",
        "stars",
        "reviews",
        "isBestSeller",
        "boughtInLastMonth",
    }


def test_named_vector_selection(adapter) -> None:
    # image axis 1 == B and D; text axis 1 would be B alone — proves `using`
    image_hits = _search(adapter, vector=_axis_vec("image", 1), top_k=4, vector_name="image")
    assert {r.asin for r in image_hits if r.score > 0.9} == {"B", "D"}
    graph_hits = _search(adapter, vector=_axis_vec("graph", 2), top_k=4, vector_name="graph")
    assert graph_hits[0].asin == "C"  # graph axis 2 was assigned to product C


def test_filter_exact_match_and_match_any(adapter) -> None:
    cat1 = _search(adapter, top_k=4, filter_dict={"category_id": 1})
    assert {r.asin for r in cat1} == {"A", "C"}
    best = _search(adapter, top_k=4, filter_dict={"isBestSeller": True})
    assert {r.asin for r in best} == {"C", "D"}


def test_filter_numeric_range(adapter) -> None:
    cheap = _search(adapter, top_k=4, filter_dict={"price_normalized": {"lte": 25.0}})
    assert {r.asin for r in cheap} == {"A", "D"}
    mid = _search(adapter, top_k=4, filter_dict={"price_normalized": {"gt": 20.0, "lte": 50.0}})
    assert {r.asin for r in mid} == {"B", "D"}


def test_filter_rejects_unknown_range_ops(adapter) -> None:
    with pytest.raises(ValueError, match="range conditions accept"):
        _search(adapter, top_k=4, filter_dict={"price_normalized": {"eq": 10.0}})


def test_filter_combination_is_anded(adapter) -> None:
    hits = _search(
        adapter, top_k=4, filter_dict={"category_id": 1, "price_normalized": {"gte": 50.0}}
    )
    assert {r.asin for r in hits} == {"C"}


def test_top_k_limits_results(adapter) -> None:
    assert len(_search(adapter, top_k=1)) == 1


def test_collection_not_found_gives_clear_error(adapter) -> None:
    adapter._config = SharedConfig(deployment_tier="cpu", qdrant_collection="no-such-collection")
    with pytest.raises(RuntimeError, match="build it first"):
        _search(adapter, top_k=1)


def test_connection_refused_retries_then_degrades() -> None:
    # server mode against a dead port: 1 attempt + 3 retries, then []
    cfg = SharedConfig(deployment_tier="k3s-gpu", qdrant_url="http://localhost:1")
    a = QdrantAnnAdapter(cfg, embedded=False, retry_count=3, retry_backoff=0.01)
    results = asyncio.run(a.search(_axis_vec("text_dense", 0), top_k=3))
    assert results == []
    assert a._attempts == 4  # initial + 3 retries (exponential backoff applied between)
    a.close()


def test_build_filter_translations() -> None:
    from qdrant_client.models import Filter

    f = _build_filter({"category_id": [1, 2], "isBestSeller": True, "stars": {"gte": 4.0}})
    assert isinstance(f, Filter)
    assert len(f.must) == 3


# ── Tier-1 persistent path mode (deploy/hf-spaces data path) ───────────────


@pytest.fixture()
def path_store(tmp_path):
    """Persistent local-mode storage directory built the way
    deploy/hf-spaces/build_embedded_index.py builds it, then closed so the
    adapter can take its exclusive lock."""
    import uuid

    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    store = tmp_path / "embedded-index"
    b = QdrantClient(path=str(store))
    cfg = SharedConfig(deployment_tier="cpu")
    b.create_collection(
        cfg.qdrant_collection,
        vectors_config={
            name: VectorParams(size=d, distance=Distance.COSINE) for name, d in DIM.items()
        },
    )
    b.upload_points(
        cfg.qdrant_collection,
        points=[
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, "A")),  # production keying
                vector={name: _axis_vec(name, 0) for name in DIM},
                payload={"asin": "A", "category_id": 1},
            )
        ],
        wait=True,
    )
    b.close()
    return store


def test_path_mode_opens_serves_and_checks_healthy(path_store) -> None:
    cfg = SharedConfig(deployment_tier="cpu", qdrant_embedded_path=str(path_store))
    a = QdrantAnnAdapter(cfg, embedded=True)
    assert a.mode == "embedded"
    assert asyncio.run(a.check_connection()) is True
    hits = _search(a, top_k=1)
    assert len(hits) == 1 and hits[0].asin == "A"
    a.close()


def test_path_mode_without_collection_fails_at_boot(tmp_path) -> None:
    # A Tier-1 deployment missing its data must fail the STARTUP probe,
    # not the first search (3.10b fail-fast contract).
    empty = tmp_path / "dataless"
    empty.mkdir()
    cfg = SharedConfig(deployment_tier="cpu", qdrant_embedded_path=str(empty))
    a = QdrantAnnAdapter(cfg, embedded=True)
    with pytest.raises(RuntimeError, match="build_embedded_index"):
        asyncio.run(a.check_connection())
    a.close()


def test_config_env_overrides_yaml_embedded_path(monkeypatch) -> None:
    # Same pydantic precedence trap as DEPLOYMENT_TIER: init kwargs outrank
    # env vars, so create() probes QDRANT_EMBEDDED_PATH explicitly.
    monkeypatch.delenv("QDRANT_EMBEDDED_PATH", raising=False)
    assert SharedConfig.create().qdrant_embedded_path == ""
    monkeypatch.setenv("QDRANT_EMBEDDED_PATH", "/data/embedded-index")
    assert SharedConfig.create().qdrant_embedded_path == "/data/embedded-index"


def test_concurrent_searches_get_independent_retry_budgets(adapter, monkeypatch):
    import threading
    from collections import Counter
    from types import SimpleNamespace

    calls = Counter()
    barrier = threading.Barrier(2)

    def flaky(*, limit, **kwargs):
        calls[limit] += 1
        if calls[limit] == 1:
            barrier.wait(5)
        if calls[limit] < 3:
            raise ConnectionError("connection refused")
        return SimpleNamespace(points=[])

    monkeypatch.setattr(adapter.client, "query_points", flaky)
    adapter._retry_count = 2
    adapter._retry_backoff = 0

    async def both():
        await asyncio.gather(*(adapter.search([1], top_k=k) for k in [1, 2]))

    asyncio.run(both())
    assert calls == {1: 3, 2: 3}


def test_schema_guard_rejects_dimension_and_distance_drift(adapter):
    from qdrant_client import models

    from core.adapters.qdrant_ann import verify_vectors

    params = adapter.client.get_collection(adapter.collection).config.params.vectors
    verify_vectors(params, DIM)
    for bad in [
        None,
        {},
        {"text_dense": models.VectorParams(size=10, distance=models.Distance.COSINE)},
        {**params, "image": models.VectorParams(size=DIM["image"], distance=models.Distance.DOT)},
    ]:
        with pytest.raises(ValueError, match="Incompatible"):
            verify_vectors(bad, DIM)


def test_bounded_search_limits_concurrency_and_skips_cancelled_work(monkeypatch):
    import threading
    from types import SimpleNamespace

    from core.adapters.batching import BusyError
    from core.timing import Trace, current

    cfg = SharedConfig(deployment_tier="cpu", qdrant_max_searches=1, qdrant_max_waiting=2)
    ann = QdrantAnnAdapter(cfg, embedded=True)
    started, release = threading.Event(), threading.Event()
    processed = []

    def queued(*, limit, **kwargs):
        processed.append(limit)
        if limit == 1:
            started.set()
            release.wait(5)
        return SimpleNamespace(points=[])

    monkeypatch.setattr(ann.client, "query_points", queued)

    async def exercise():
        trace = Trace()
        current.set(trace)
        first = asyncio.create_task(ann.search([1], top_k=1))
        assert await asyncio.to_thread(started.wait, 3)
        abort = asyncio.create_task(ann.search([1], top_k=2))
        last = asyncio.create_task(ann.search([1], top_k=3))
        await asyncio.sleep(0.01)
        assert processed == [1]
        with pytest.raises(BusyError):
            await ann.search([1], top_k=4)
        abort.cancel()
        with pytest.raises(asyncio.CancelledError):
            await abort
        release.set()
        await asyncio.gather(first, last)
        assert processed == [1, 3]
        assert trace.seconds["ann_queue"] > 0
        assert trace.counts["ann_rejected"] == 1

    try:
        asyncio.run(exercise())
    finally:
        release.set()
        ann.close()


def test_empty_embedded_index_not_ready():
    ann = QdrantAnnAdapter(SharedConfig(deployment_tier="cpu"), embedded=True)
    try:
        assert not asyncio.run(ann.check_connection())
    finally:
        ann.close()


def test_graph_release_is_used_for_point_reads_and_checked(adapter):
    from qdrant_client.models import Distance, PointStruct, VectorParams

    adapter._config = adapter._config.model_copy(update={"qdrant_graph_collection": "next"})
    adapter.client.create_collection(
        "next", vectors_config={"graph": VectorParams(size=64, distance=Distance.COSINE)}
    )
    with pytest.raises(ValueError, match="Incomplete"):
        asyncio.run(adapter.check_connection())
    adapter.client.upsert(
        "next",
        [
            PointStruct(id=adapter._point_id(k), vector={"graph": _axis_vec("graph", 12)})
            for k in "ABCD"
        ],
    )
    assert asyncio.run(adapter.check_connection())
    candidate, vecs = asyncio.run(adapter.get_points(["A"], with_vectors=True))["A"]
    assert candidate.asin == "A" and vecs["text_dense"][0] == 1
    assert (
        vecs["graph"][12] == 1
        and asyncio.run(adapter.get_vector("A", vector_name="graph"))[12] == 1
    )
