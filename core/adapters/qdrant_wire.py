"""Dense query and payload-only gRPC calls over the existing Qdrant channel.

Decode the catalog's common scalar fields directly. Retain the client's conversions
for nested JSON and filter semantics, and its regular path for named vector reads.
"""

from qdrant_client import grpc as g
from qdrant_client.conversions.conversion import GrpcToRest, RestToGrpc, value_to_json

from core.ports.ann import ScoredCandidate


def payload(point):
    data = {}
    for key, value in point.payload.items():
        kind = value.WhichOneof("kind")
        if kind in ("integer_value", "double_value", "bool_value", "string_value"):
            data[key] = getattr(value, kind)
        else:
            data[key] = value_to_json(value)
    return data


def query(collection_name, *, stub, vector, using, limit, ef, filters):
    req = g.QueryPoints(
        collection_name=collection_name,
        query=g.Query(nearest=g.VectorInput(dense=g.DenseVector(data=vector))),
        using=using,
        limit=limit,
        filter=RestToGrpc.convert_filter(filters) if filters else None,
        params=g.SearchParams(hnsw_ef=ef),
        with_payload=g.WithPayloadSelector(enable=True),
    )
    rows = []
    for p in stub.Query(req, timeout=30).result:
        data = payload(p)
        asin = data.get("asin") or str(GrpcToRest.convert_point_id(p.id))
        rows.append(ScoredCandidate(asin, p.score, data))
    return rows


def retrieve(collection_name, *, stub, keys):
    req = g.GetPoints(
        collection_name=collection_name,
        ids=[g.PointId(uuid=k) for k in keys],
        with_payload=g.WithPayloadSelector(enable=True),
    )
    rows = {}
    for p in stub.Get(req, timeout=30).result:
        data = payload(p)
        asin = data.get("asin") or keys[p.id.uuid]
        rows[asin] = (ScoredCandidate(asin, 0.0, data), {})
    return rows
