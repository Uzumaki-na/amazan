"""Refresh only the point-read graph vectors. Never mutate the catalog or an existing release."""

import argparse
import json
import uuid
from pathlib import Path

import numpy as np
import polars as pl
from qdrant_client import QdrantClient, models

from core.partners import checksum
from offline.stages.neighbors import DATA


def point(asin):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, asin))


def matrix(frame):
    blobs = frame["embedding"].to_list()
    if not blobs or any(v is None or len(v) != 128 for v in blobs):
        raise ValueError("Invalid graph vector width")
    x = np.frombuffer(b"".join(blobs), dtype="<f2").reshape(-1, 64).astype(np.float32)
    if not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=0.002):
        raise ValueError("Invalid graph vector norms")
    return x


def verify(client, name, base, frame):
    info = client.get_collection(name)
    if info.status != models.CollectionStatus.GREEN or client.count(name, exact=True).count != len(
        frame
    ):
        raise ValueError("Incomplete graph release")
    sample = frame.gather_every(max(1, len(frame) // 256))
    ids = [point(a) for a in sample["asin"]]
    products = client.retrieve(base, ids=ids, with_vectors=False, with_payload=["asin"])
    if {str(r.id): r.payload["asin"] for r in products} != dict(
        zip(ids, sample["asin"], strict=True)
    ):
        raise ValueError("Catalog mapping mismatch")
    found = {
        str(r.id): r.vector["graph"] for r in client.retrieve(name, ids=ids, with_vectors=True)
    }
    if set(found) != set(ids) or not np.allclose(
        [found[k] for k in ids], matrix(sample), atol=0.001
    ):
        raise ValueError("Graph parity failure")
    return len(ids)


def release(client, base, path, catalog, *, verify_only=False):
    digest = checksum(path)
    name = "amazan-graph-" + digest[:16]
    frame = pl.read_parquet(path)
    ids = pl.read_parquet(catalog, columns=["asin"])
    if (
        len(frame) != client.count(base, exact=True).count
        or len(ids) != len(frame)
        or frame["asin"].n_unique() != len(frame)
        or ids["asin"].n_unique() != len(ids)
        or frame.join(ids, on="asin", how="anti").height
    ):
        raise ValueError("Incompatible graph and catalog")
    if not verify_only:
        if client.collection_exists(name):
            raise ValueError("Existing graph release. Use --verify-only")
        for chunk in frame.iter_slices(16384):
            matrix(chunk)
        client.create_collection(
            name,
            vectors_config={
                "graph": models.VectorParams(
                    size=64,
                    distance=models.Distance.COSINE,
                    datatype=models.Datatype.FLOAT16,
                    on_disk=True,
                )
            },
            hnsw_config=models.HnswConfigDiff(m=0),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
        )
        for i, chunk in enumerate(frame.iter_slices(2048)):
            client.upsert(
                name,
                models.Batch(
                    ids=[point(a) for a in chunk["asin"]], vectors={"graph": matrix(chunk).tolist()}
                ),
                wait=True,
            )
            if i % 50 == 0:
                print(i * 2048 + len(chunk), flush=True)
    probes = verify(client, name, base, frame)
    if checksum(path) != digest:
        raise ValueError("Graph changed during refresh")
    return dict(
        collection=name, base=base, points=len(frame), sha256=digest, verified_samples=probes
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    client = QdrantClient(url="http://127.0.0.1:6333", prefer_grpc=True, timeout=90)
    report = release(
        client,
        "amazan-products",
        DATA / "embeddings/graph.parquet",
        DATA / "features/enriched.parquet",
        verify_only=args.verify_only,
    )
    print(report)
    Path("benchmarks/graph-release.json").write_text(json.dumps(report, indent=2) + chr(10))
