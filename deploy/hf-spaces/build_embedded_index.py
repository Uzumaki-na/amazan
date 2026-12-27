"""Build the Tier-1 embedded Qdrant index (persistent local-mode directory).

The Tier-0 flow (build_index.py) upserts into the Qdrant SERVER; this script
writes the same data — same parquet sources, same uuid5(asin) point ids,
same named vectors + payloads — into a qdrant-client local-mode storage
directory that a container image ships at /app/embedded-index, opened via
qdrant.embedded_path (env QDRANT_EMBEDDED_PATH). Host-neutral: works for any
container host (HF Spaces deployment deferred 2026-08 — see README.md).

Why not restore the server's .snapshot file: qdrant-client local mode raises
NotImplementedError on snapshot recovery (verified 2026-08-23), so the
parquet artifacts remain the one true source and this rebuild is the
supported path. Build and serve with the SAME qdrant-client minor version —
embedded storage is not portable across minors (verified 1.19 vs 1.18).

Subsetting (--limit): local mode serves exact scans (~16KB/point on disk),
so keep the subset small enough that scans stay cheap: default
recommendation --limit 100000 (~1.6GB); the full 1.36M index is impractical
in local mode.

Usage (ML venv, from repo root — as a script; the hyphenated directory is
not importable as a module):
    .venv-ml/Scripts/python.exe deploy/hf-spaces/build_embedded_index.py ^
        --out deploy/hf-spaces/embedded-index --limit 100000 --sample random

Runbook prerequisite: nothing (reads local parquets only).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data(amazan)"
TEXT_PARQUET = DATA / "embeddings" / "text.parquet"
IMAGE_PARQUET = DATA / "embeddings" / "image.parquet"
GRAPH_PARQUET = DATA / "embeddings" / "graph.parquet"
ENRICHED_PARQUET = DATA / "features" / "enriched.parquet"
TAXONOMY_PARQUET = DATA / "taxonomy" / "category_labels.parquet"
SHARED_YAML = ROOT / "core" / "config" / "shared.yaml"

BATCH = 2048  # local-mode upsert batch (in-process, no network cap)


def _cfg() -> dict:
    import yaml

    with open(SHARED_YAML) as f:
        return yaml.safe_load(f)


def _load_payload(limit: int | None, sample: str) -> pl.DataFrame:
    enriched = pl.scan_parquet(ENRICHED_PARQUET).select(
        [
            "asin",
            "title",
            "imgUrl",
            "category_id",
            "price_normalized",
            "stars",
            "reviews",
            "isBestSeller",
            "boughtInLastMonth",
        ]
    )
    if limit:
        if sample == "random":
            # head-of-file subsets cluster into one category (enriched is
            # category-ordered); a seeded random sample spans the taxonomy
            asins = enriched.select("asin").collect().sample(n=limit, seed=42)
            enriched = enriched.join(asins.lazy(), on="asin", how="semi")
        else:
            enriched = enriched.limit(limit)
    tax = pl.scan_parquet(TAXONOMY_PARQUET).select(["category_id", "category_name"])
    return enriched.join(tax, on="category_id", how="left").collect()


def _graph_permutation(asins: list[str]) -> np.ndarray:
    gr = pl.read_parquet(GRAPH_PARQUET, columns=["asin"])["asin"].to_list()
    gidx = {a: i for i, a in enumerate(gr)}
    return np.fromiter((gidx[a] for a in asins), dtype=np.int64, count=len(asins))


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Tier-1 embedded Qdrant index")
    parser.add_argument("--out", required=True, help="output storage directory")
    parser.add_argument("--limit", type=int, default=None, help="subset to N products")
    parser.add_argument(
        "--sample",
        choices=["random", "head"],
        default="random",
        help="subset strategy: seeded random (spans categories) or file head",
    )
    args = parser.parse_args()

    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        HnswConfigDiff,
        OptimizersConfigDiff,
        PayloadSchemaType,
        PointStruct,
        VectorParams,
    )

    cfg = _cfg()
    collection = cfg["qdrant"]["collection"]
    dims = {k: v["dims"] for k, v in cfg["qdrant"]["vectors"].items()}
    out_dir = Path(args.out)
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"ERROR: {out_dir} exists and is not empty — remove it or pick a fresh path")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = _load_payload(args.limit, args.sample)
    n = payload.height
    asins = payload["asin"].to_list()
    print(f"  building embedded index for {n:,} products -> {out_dir}")

    print("  decoding graph vectors + permutation...")
    perm = _graph_permutation(asins)
    graph_raw = pl.read_parquet(GRAPH_PARQUET, columns=["embedding"])["embedding"].to_list()
    graph = np.empty((len(graph_raw), dims["graph"]), dtype=np.float16)
    for i, blob in enumerate(graph_raw):
        graph[i] = np.frombuffer(blob, dtype=np.float16)
    graph = graph[perm]

    pay = payload.to_dict(as_series=False)
    client = QdrantClient(path=str(out_dir), prefer_grpc=False)
    client.create_collection(
        collection,
        vectors_config={
            name: VectorParams(size=d, distance=Distance.COSINE) for name, d in dims.items()
        },
        hnsw_config=HnswConfigDiff(
            m=cfg["qdrant"]["hnsw"]["m"],
            ef_construct=cfg["qdrant"]["hnsw"]["ef_construction"],
        ),
        # Story-2.6 server bulk-load pattern, kept for config parity. Note:
        # qdrant-client LOCAL mode never builds HNSW (exact scan at query
        # time; fine at demo scale) and payload indexes are warn-no-ops —
        # these settings matter only if this collection is ever moved to a
        # Qdrant server.
        optimizers_config=OptimizersConfigDiff(
            indexing_threshold=cfg["qdrant"]["optimizer"]["indexing_threshold"],
            memmap_threshold=cfg["qdrant"]["optimizer"]["memmap_threshold"],
            max_optimization_threads=cfg["qdrant"]["optimizer"]["max_optimization_threads"],
        ),
    )

    # payload indexes mirror build_index.py (AD-4 schema) so Tier-1 filtered
    # queries don't linear-scan payloads
    _kw = {"asin", "category_id", "category_name"}
    _bo = {"isBestSeller"}
    _fl = {"price_normalized", "stars"}
    for field in dict.fromkeys(cfg["qdrant"]["payload_fields"] + ["asin", "category_name"]):
        schema = (
            PayloadSchemaType.KEYWORD
            if field in _kw
            else PayloadSchemaType.BOOL
            if field in _bo
            else PayloadSchemaType.FLOAT
            if field in _fl
            else PayloadSchemaType.INTEGER
        )
        client.create_payload_index(collection, field_name=field, field_schema=schema)

    # scan+filter keeps memory bounded when subsetting: only the subset's
    # rows materialize instead of the full 2.8GB/1.4GB embedding frames
    wanted = set(asins)
    tf = (
        pl.scan_parquet(TEXT_PARQUET)
        .select(["asin", "embedding"])
        .filter(pl.col("asin").is_in(wanted))
        .collect()
    )
    nf = (
        pl.scan_parquet(IMAGE_PARQUET)
        .select(["asin", "embedding"])
        .filter(pl.col("asin").is_in(wanted))
        .collect()
    )
    t_map = dict(zip(tf["asin"].to_list(), tf["embedding"].to_list()))
    i_map = dict(zip(nf["asin"].to_list(), nf["embedding"].to_list()))

    t0 = time.time()
    points, upserted = [], 0
    partial_image = 0
    for gi in range(n):
        t_blob = t_map.get(asins[gi])
        i_blob = i_map.get(asins[gi])
        vectors = {}
        if t_blob is not None:
            vectors["text_dense"] = np.frombuffer(t_blob, dtype=np.float16).tolist()
        if i_blob is not None:
            vectors["image"] = np.frombuffer(i_blob, dtype=np.float16).tolist()
        else:
            partial_image += 1
        vectors["graph"] = graph[gi].tolist()
        points.append(
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, asins[gi])),  # same keying as 2.6
                vector=vectors,
                payload={
                    "asin": pay["asin"][gi],
                    "title": pay["title"][gi],
                    "imgUrl": pay["imgUrl"][gi],
                    "category_id": pay["category_id"][gi],
                    "category_name": pay["category_name"][gi],
                    "price_normalized": pay["price_normalized"][gi],
                    "stars": pay["stars"][gi],
                    "reviews": pay["reviews"][gi],
                    "isBestSeller": pay["isBestSeller"][gi],
                    "boughtInLastMonth": pay["boughtInLastMonth"][gi],
                },
            )
        )
        if len(points) >= BATCH:
            client.upload_points(collection, points=points, wait=True)
            upserted += len(points)
            rate = upserted / max(time.time() - t0, 1e-9)
            print(f"    {upserted:,}/{n:,} ({rate:,.0f} pts/sec)")
            points = []
    if points:
        client.upload_points(collection, points=points, wait=True)
        upserted += len(points)

    count = client.count(collection, exact=True).count

    # restore the server-side indexing threshold (was 0 during upload). Local
    # mode ignores HNSW entirely (exact scan), so this is parity-only.
    opt = cfg["qdrant"]["optimizer"]
    client.update_collection(
        collection_name=collection,
        optimizers_config=OptimizersConfigDiff(
            indexing_threshold=opt["final_indexing_threshold"],
            memmap_threshold=opt["memmap_threshold"],
            max_optimization_threads=opt["max_optimization_threads"],
        ),
    )

    # bounded wait for a settled collection before writing meta.json.
    status, indexed = "unknown", None
    deadline = time.time() + 600
    while time.time() < deadline:
        info = client.get_collection(collection)
        status, indexed = str(info.status), info.indexed_vectors_count
        if status == "green":
            break
        time.sleep(2)

    meta = {
        "collection": collection,
        "points": count,
        "limit": args.limit,
        "sample": args.sample,
        "partial_image": partial_image,
        "build_seconds": round(time.time() - t0, 1),
        "dims": dims,
        "hnsw_status": status,
        "indexed_vectors": indexed,
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir.parent / f"{out_dir.name}.meta.json").write_text(json.dumps(meta, indent=2))
    try:
        client.close()
    except Exception as e:  # Windows portalocker quirk at close; data is flushed
        print(f"  note: local-mode close warning ({type(e).__name__}) — data already flushed")
    print(
        f"SUMMARY: {count:,} points, {partial_image:,} partial-image, "
        f"{meta['build_seconds']}s, hnsw={meta['hnsw_status']} -> {out_dir} (+ .meta.json)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
