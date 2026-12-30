"""Verify a completed DVC build against the live local service before promotion."""

import argparse
import hashlib
import json
import uuid
from contextlib import closing
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from core.partners import checksum
from offline.stages.promote import promote


def check_counts(client, stats):
    name = stats["collection"]
    info = client.get_collection(name)
    n = client.count(name, exact=True).count
    if info.status != models.CollectionStatus.GREEN or n != stats["total_points"] or not n:
        raise ValueError("Collection unavailable or incomplete")
    if not set(stats["payload_fields"]) - {"title", "imgUrl"} <= set(info.payload_schema):
        raise ValueError("Missing payload indexes")
    counts = {}
    for key, field in (("text_dense", "text"), ("image", "image"), ("graph", "graph")):
        counts[key] = client.count(
            name,
            exact=True,
            count_filter=models.Filter(must=[models.HasVectorCondition(has_vector=key)]),
        ).count
        if counts[key] != stats[field + "_coverage"]:
            raise ValueError(f"Invalid coverage for {key}")
    indexed = info.indexed_vectors_count or 0
    if indexed < 0.99 * sum(counts.values()):
        raise ValueError("Incomplete HNSW")
    return dict(points=n, coverage=counts, indexed_vectors=indexed)


def verify(client, stats):
    import polars as pl

    from offline.stages import build_index as build
    from offline.stages.partner_graph import vectors

    name = stats["collection"]
    report = check_counts(client, stats)
    payload = build._load_payload()
    if len(payload) != report["points"]:
        raise ValueError("Catalog size mismatch")
    selected = payload.gather_every(max(1, len(payload) // 256))
    missing = (
        pl.scan_parquet(build.IMAGE_PARQUET)
        .filter(pl.col("embedding").is_null())
        .select("asin")
        .collect()
    )
    rows = (
        pl.concat([selected, payload.join(missing, on="asin", how="semi")])
        .unique("asin")
        .sort("asin")
    )
    ids = np.array(rows["asin"].to_list(), dtype="S")
    keys = [str(uuid.uuid5(uuid.NAMESPACE_URL, a)) for a in rows["asin"]]
    found = {
        str(p.id): p for p in client.retrieve(name, ids=keys, with_vectors=True, with_payload=True)
    }
    for k, row in zip(keys, rows.iter_rows(named=True), strict=True):
        if k not in found or any(
            found[k].payload.get(f) != row[f]
            for f in ("asin", "title", "category_id", "graph_space")
        ):
            raise ValueError("Payload mismatch")
    for axis, path, width in (
        ("text_dense", build.TEXT_PARQUET, 1024),
        ("image", build.IMAGE_PARQUET, 512),
        ("graph", build.GRAPH_PARQUET, 64),
    ):
        data = vectors(path, ids, width, allow_null=axis == "image").astype(np.float32)
        for k, v in zip(keys, data, strict=True):
            actual = found[k].vector.get(axis)
            if axis == "image" and found[k].payload["asin"] in missing["asin"]:
                if actual is not None:
                    raise ValueError("Expected omitted image")
            elif actual is None or not np.allclose(actual, v / np.linalg.norm(v), atol=0.001):
                raise ValueError(f"Vector mismatch for {axis}")
        probe = next(found[k].vector[axis] for k in keys if axis in found[k].vector)
        result = client.query_points(name, using=axis, query=probe, limit=10).points
        if len(result) != 10 or result[0].score < 0.98:
            raise ValueError(f"ANN smoke failure for {axis}")
    return {
        **report,
        "collection": name,
        "sampled_products": len(keys),
        "omitted_images_checked": len(missing),
        "stats_sha256": checksum(build.STATS_OUT),
        "stats_dvc_md5": hashlib.md5(
            build.STATS_OUT.read_bytes(), usedforsecurity=False
        ).hexdigest(),
        "build": stats,
    }


if __name__ == "__main__":
    from offline.stages.build_index import STATS_OUT

    parser = argparse.ArgumentParser()
    parser.add_argument("--promote", metavar="COLLECTION")
    parser.add_argument("--previous")
    args = parser.parse_args()
    stats = json.loads(STATS_OUT.read_text())
    with closing(
        QdrantClient(url="http://127.0.0.1:6333", prefer_grpc=True, timeout=180)
    ) as client:
        report = verify(client, stats)
        if args.promote:
            if args.promote != stats["collection"]:
                raise ValueError("Unexpected collection")
            promote(client, args.promote, report["points"], expected_previous=args.previous)
        Path("benchmarks/full-index.json").write_text(json.dumps(report, indent=2) + chr(10))
        print(report)
