import asyncio
import os
from types import SimpleNamespace

import pytest
from qdrant_client import grpc as g
from qdrant_client.conversions.conversion import GrpcToRest, payload_to_grpc

from core.adapters.qdrant_ann import QdrantAnnAdapter, _build_filter
from core.adapters.qdrant_wire import payload, query, retrieve
from core.config import SharedConfig


def test_payload_preserves_falsey_scalars_nested_objects_and_large_ints():
    raw = {
        "asin": "X",
        "zero": 0,
        "stars": 4.5,
        "flag": False,
        "empty": "",
        "null": None,
        "large": 2**60 + 13,
        "nested": {"x": [1, False, None, "a"]},
    }
    encoded = g.ScoredPoint(payload=payload_to_grpc(raw))
    assert payload(encoded) == GrpcToRest.convert_payload(encoded.payload) == raw


def test_wire_request_contract():
    def search(req, timeout):
        assert timeout > 0 and req.limit == 2 and req.params.hnsw_ef == 128
        assert req.query.nearest.dense.data == [0.25, 0.5]
        assert req.using == "image" and req.filter.must[0].field.key == "stars"
        return SimpleNamespace(result=[g.ScoredPoint(id=g.PointId(num=7), score=0.25)])

    def get(req, timeout):
        assert [i.uuid for i in req.ids] == ["key"]
        assert req.with_payload.enable
        assert not req.HasField("with_vectors")
        return SimpleNamespace(result=[g.RetrievedPoint(id=g.PointId(uuid="key"))])

    stub = SimpleNamespace(Query=search, Get=get)
    rows = query(
        "products",
        stub=stub,
        vector=[0.25, 0.5],
        using="image",
        limit=2,
        ef=128,
        filters=_build_filter({"stars": {"gte": 4}}),
    )
    assert rows[0].asin == "7" and rows[0].score == 0.25
    assert retrieve("products", stub=stub, keys={"key": "S1"})["S1"][0].asin == "S1"


@pytest.mark.skipif(not os.getenv("AMAZAN_TEST_URL"), reason="requires Qdrant tunnel")
def test_live_transport_equivalence():
    ann = QdrantAnnAdapter(SharedConfig(qdrant_url="http://127.0.0.1:6333"), embedded=False)

    async def run():
        ids = ["B000EVU89I", "B014TMV5YE", "does-not-exist"]
        records = ann.client.retrieve(
            ann.collection, [ann._point_id(a) for a in ids], with_payload=True, with_vectors=False
        )
        got = await ann.get_points(ids)
        assert {key: row.payload for key, (row, _) in got.items()} == {
            r.payload["asin"]: r.payload for r in records
        }
        for name in ["text_dense", "graph", "image"]:
            v = await ann.get_vector(ids[0], vector_name=name)
            assert v
            for filt in [None, {"price_normalized": {"lte": 150}, "stars": {"gte": 3.5}}]:
                from qdrant_client.models import SearchParams

                ref = ann.client.query_points(
                    ann.collection,
                    query=v,
                    using=name,
                    limit=15,
                    search_params=SearchParams(hnsw_ef=ann._config.hnsw_ef_search),
                    query_filter=_build_filter(filt) if filt else None,
                    with_payload=True,
                )
                actual = await ann.search(v, top_k=15, filter_dict=filt, vector_name=name)
                assert [(x.asin, x.score, x.payload) for x in actual] == [
                    (x.payload["asin"], x.score, x.payload) for x in ref.points
                ]

    try:
        asyncio.run(run())
    finally:
        ann.close()


@pytest.mark.skipif(not os.getenv("AMAZAN_TEST_GRAPH"), reason="requires refreshed graph tunnel")
def test_live_graph_point_reads():
    name = os.environ["AMAZAN_TEST_GRAPH"]
    ann = QdrantAnnAdapter(
        SharedConfig(qdrant_url="http://127.0.0.1:6333", qdrant_graph_collection=name),
        embedded=False,
    )

    async def run():
        assert await ann.check_connection()
        keys = ["B000EVU89I", "B014TMV5YE"]
        rows = await ann.get_points(keys, with_vectors=True)
        for key in keys:
            source = ann.client.retrieve(name, [ann._point_id(key)], with_vectors=True)[0]
            product, vectors = rows[key]
            assert product.asin == key and len(vectors["text_dense"]) == 1024
            assert vectors["graph"] == source.vector["graph"]
            assert await ann.get_vector(key, vector_name="graph") == vectors["graph"]

    try:
        asyncio.run(run())
    finally:
        ann.close()
