"""Story 2.6 — Qdrant index build (runbook step, AD-14 human-in-the-loop).

Reads the three embedding parquets (text, image, graph) + enriched.parquet +
taxonomy, and upserts all ~1.36M products into Qdrant collection `amazan-products`
(named vectors text_dense 1024-d / image 512-d / graph 64-d, cosine), keyed by
uuid5(NAMESPACE_URL, asin) point-id with ASIN + payload in the payload.

The 226 products with null image embeddings (Story 2.4 dead_images.log) are
upserted with PARTIAL named vectors (text_dense + graph only); verified live
that Qdrant returns them on text/graph search and NOT on image search.

Build into a new collection. Set AMAZAN_BUILD_COLLECTION for repeatable release names.
Existing collections are never dropped or appended to. Writes index-build.stats.json
as the DVC marker out (the real collection lives in Qdrant).

Environment (loaded from core/config/.env):
  - QDRANT_URL (default http://localhost:6333)
  - MLFLOW_TRACKING_URI for stats logging

Runbook:
    minikube start --driver=docker --gpus nvidia   # if not already up
    kubectl -n amazan-infra port-forward svc/qdrant 6333:6333
    kubectl -n amazan-infra port-forward svc/mlflow 5000:5000   # for stats
    .venv-ml\\Scripts\\python.exe -u offline/stages/build_index.py
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Datatype,
    Distance,
    HnswConfigDiff,
    OptimizersConfigDiff,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ENV_PATH = ROOT / "core" / "config" / ".env"
SHARED_YAML = ROOT / "core" / "config" / "shared.yaml"

load_dotenv(ENV_PATH)
DATA = ROOT / "Data(amazan)"

TEXT_PARQUET = DATA / "embeddings" / "text.parquet"
IMAGE_PARQUET = DATA / "embeddings" / "image.parquet"
GRAPH_PARQUET = DATA / "embeddings" / "graph.parquet"
ENRICHED_PARQUET = DATA / "features" / "enriched.parquet"
TAXONOMY_PARQUET = DATA / "taxonomy" / "category_labels.parquet"
STATS_OUT = DATA / "embeddings" / "index-build.stats.json"

COLLECTION = os.getenv("AMAZAN_BUILD_COLLECTION", "amazan-products")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")

BATCH = 512  # qdrant upsert batch; 512 fits comfortably under gRPC msg cap.

RUNBOOK = (
    "cannot reach Qdrant — runbook:\n"
    "  minikube start --driver=docker --gpus nvidia\n"
    "  kubectl -n amazan-infra port-forward svc/qdrant 6333:6333\n"
    "  kubectl -n amazan-infra port-forward svc/mlflow 5000:5000   # for stats\n"
    "then re-run this script."
)


def _shared_yaml() -> dict:
    import yaml

    with open(SHARED_YAML) as f:
        return yaml.safe_load(f)


def _load_payload() -> pl.DataFrame:
    """enriched.parquet (9 payload cols) joined to taxonomy for category_name.

    title + imgUrl (Story 3.6): display fields + reranker input for the API —
    stored in the payload (not indexed — not filterable) so the collection is
    self-contained and travels with Tier-1 exports (qdrant-export.sh)."""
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
    tax = pl.scan_parquet(TAXONOMY_PARQUET).select(["category_id", "category_name"])
    from offline.stages.neighbors import graph_spaces

    spaces = graph_spaces(pl.read_parquet(DATA / "graph/bought-together-edges.parquet"))
    return (
        enriched.join(tax, on="category_id", how="left", maintain_order="left")
        .join(spaces.lazy(), on="asin", how="left", maintain_order="left")
        .collect()
    )


def _retry(fn, what: str, attempts: int = 5, settle: float = 3.0) -> None:
    """Qdrant cluster ops fail transiently with 'consensus commit timeout' right
    after a restart/restore; retry with a settle delay instead of aborting."""
    import time as _t

    last = None
    for i in range(attempts):
        try:
            fn()
            return
        except Exception as e:
            last = e
            if "consensus" in str(e).lower() or "timeout" in str(e).lower() or "500" in str(e):
                print(
                    f"    {what} attempt {i + 1}/{attempts} failed ({type(e).__name__}); "
                    f"settling {settle}s..."
                )
                _t.sleep(settle)
            else:
                raise
    raise last  # type: ignore[misc]


def _create_collection(client: QdrantClient, cfg: dict) -> None:
    h = cfg["qdrant"]["hnsw"]
    opt = cfg["qdrant"]["optimizer"]
    if client.collection_exists(COLLECTION):
        raise ValueError(f"Collection {COLLECTION!r} exists. Set a fresh AMAZAN_BUILD_COLLECTION.")
    vectors = {
        name: VectorParams(
            size=v["dims"],
            distance=Distance.COSINE,
            datatype=Datatype.FLOAT16 if v.get("dtype") == "fp16" else Datatype.FLOAT32,
        )
        for name, v in cfg["qdrant"]["vectors"].items()
    }
    # HNSW config at collection level (applies to all named vectors).
    # shared.yaml uses Qdrant REST name `ef_construction`; the Python client
    # field is `ef_construct` (renamed to avoid a verb-noun clash).
    _retry(
        lambda: client.create_collection(
            COLLECTION,
            vectors_config=vectors,
            hnsw_config=HnswConfigDiff(m=h["m"], ef_construct=h["ef_construction"]),
            # optimizer config (config-driven): memmap pages segments to disk so
            # the post-upload HNSW build never OOMs the pod on a constrained node.
            optimizers_config=OptimizersConfigDiff(
                indexing_threshold=opt["indexing_threshold"],  # 0 = append-only during upload
                memmap_threshold=opt["memmap_threshold"],  # 10000 KB = page big segments to disk
                max_optimization_threads=opt["max_optimization_threads"],
            ),
        ),
        "create_collection",
    )
    # payload field indexes for filter queries (AD-4 payload schema)
    kw = {"graph_space", "asin", "category_id", "category_name"}
    bo = {"isBestSeller"}
    fl = {"price_normalized", "stars"}
    indexed_fields = list(
        dict.fromkeys(cfg["qdrant"]["payload_fields"] + ["asin", "category_name", "graph_space"])
    )
    for field in indexed_fields:
        schema = (
            PayloadSchemaType.KEYWORD
            if field in kw
            else PayloadSchemaType.BOOL
            if field in bo
            else PayloadSchemaType.FLOAT
            if field in fl
            else PayloadSchemaType.INTEGER
        )
        _retry(
            lambda f=field, s=schema: client.create_payload_index(
                COLLECTION, field_name=f, field_schema=s
            ),
            f"create_payload_index({field})",
        )


def _graph_permutation() -> np.ndarray:
    """enriched-row-index -> graph-row-index map (graph parquet is permuted)."""
    en = pl.read_parquet(ENRICHED_PARQUET, columns=["asin"])["asin"].to_list()
    gr = pl.read_parquet(GRAPH_PARQUET, columns=["asin"])["asin"].to_list()
    gidx = {a: i for i, a in enumerate(gr)}
    if len(gidx) != len(gr) or len(gr) != len(en):
        raise ValueError("Duplicate or incomplete graph vectors")
    del gr
    return np.fromiter((gidx[a] for a in en), dtype=np.int64, count=len(en))


def _load_graph_array(perm: np.ndarray) -> np.ndarray:
    """Decode graph embeddings into one (n,64) fp16 array reordered to enriched order (~174MB)."""
    raw = pl.read_parquet(GRAPH_PARQUET, columns=["embedding"])["embedding"].to_list()
    n = len(raw)
    out = np.empty((n, 64), dtype=np.float16)
    for i, b in enumerate(raw):
        out[i] = np.frombuffer(b, dtype=np.float16)
    return out[perm]


def _validate_alignment(ids):
    if ids.null_count() or ids.n_unique() != len(ids):
        raise ValueError("Invalid catalog IDs")
    for path in (ENRICHED_PARQUET, TEXT_PARQUET, IMAGE_PARQUET):
        if not pl.read_parquet(path, columns=["asin"])["asin"].equals(ids):
            raise ValueError(f"Misaligned product IDs in {path.name}")


def _row_group_iter():
    """Decode bounded batches independently of the Parquet row group size."""

    def batches(path):
        return pq.ParquetFile(path).iter_batches(batch_size=BATCH, columns=["embedding"])

    for t_tbl, i_tbl in zip(batches(TEXT_PARQUET), batches(IMAGE_PARQUET), strict=True):
        t_blobs = t_tbl.column("embedding").to_pylist()
        i_blobs = i_tbl.column("embedding").to_pylist()
        t_vecs = [None if b is None else np.frombuffer(b, dtype=np.float16) for b in t_blobs]
        i_vecs = [None if b is None else np.frombuffer(b, dtype=np.float16) for b in i_blobs]
        yield t_vecs, i_vecs, t_tbl.num_rows


def main() -> int:
    n_total = pl.scan_parquet(ENRICHED_PARQUET).select("asin").collect().height
    print(f"  loading payload (enriched + taxonomy) for {n_total:,} products")
    payload = _load_payload()
    if payload.height != n_total:
        print(f"  WARN: payload rows {payload.height:,} != text rows {n_total:,}")
        return 3

    _validate_alignment(payload["asin"])
    # graph.parquet row order != enriched (GNN embed wrote by-category). Reorder
    # once into one contiguous (n, 64) fp16 array = 174MB, the only array held.
    # text (1024-d) + image (512-d) are STREAMED as 512-row morsels, never whole.
    print("  computing graph permutation + loading (n,64) fp16 (~174MB)...")
    perm = _graph_permutation()
    graph = _load_graph_array(perm)
    del perm

    cfg = _shared_yaml()
    client = QdrantClient(
        url=QDRANT_URL,
        grpc_port=6334,
        prefer_grpc=True,
        timeout=120,
    )
    n_partial_image = 0
    try:
        print(f"  creating collection '{COLLECTION}'")
        _create_collection(client, cfg)

        # stream row-group-by-row-group (16 groups of ~84.7K) from text+image,
        # both row-aligned with enriched. graph is pre-reordered to enriched
        # order so each row-group window indexes contiguous graph rows. payload
        # is held as in-memory lists (~150MB) — far below the 4GB text frame that
        # crashed prior runs; the only heavy structure besides the 174MB graph.
        pay = payload.to_dict(as_series=False)
        del payload
        print(
            f"  streaming {n_total:,} points row-group by row-group (batch={BATCH}, wait=True)..."
        )
        t0 = time.time()
        upserted = 0
        offset = 0
        for t_vecs, i_vecs, n_rg in _row_group_iter():
            g_slice = graph[offset : offset + n_rg]
            points = []
            for k in range(n_rg):
                g_k = g_slice[k]
                i_k = i_vecs[k]
                vecs = {
                    "text_dense": t_vecs[k].tolist(),
                    "graph": g_k.tolist(),
                }
                if i_k is not None:
                    vecs["image"] = i_k.tolist()
                else:
                    n_partial_image += 1
                gi = offset + k
                points.append(
                    PointStruct(
                        id=str(uuid.uuid5(uuid.NAMESPACE_URL, pay["asin"][gi])),
                        vector=vecs,
                        payload={
                            "asin": pay["asin"][gi],
                            "title": pay["title"][gi],
                            "imgUrl": pay["imgUrl"][gi],
                            "graph_space": pay["graph_space"][gi],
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
            client.upload_points(
                collection_name=COLLECTION,
                points=points,
                batch_size=BATCH,
                parallel=1,
                max_retries=3,
                wait=True,
            )
            upserted += n_rg
            elapsed = time.time() - t0
            rate = upserted / elapsed if elapsed > 0 else 0
            eta = (n_total - upserted) / rate if rate > 0 else 0
            print(f"    {upserted:,}/{n_total:,} ({rate:.0f} pts/sec, ETA {eta / 60:.1f} min)")
            del points, t_vecs, i_vecs, g_slice
            offset += n_rg
        upload_seconds = time.time() - t0
        # re-enable HNSW indexing (was disabled during bulk upload) and wait
        # until the background optimizer actually completes and reports green.
        print("  re-enabling HNSW index build (post-upload) and waiting for green...")
        opt = cfg["qdrant"]["optimizer"]
        client.update_collection(
            collection_name=COLLECTION,
            optimizers_config=OptimizersConfigDiff(
                indexing_threshold=opt["final_indexing_threshold"],  # triggers HNSW build
                memmap_threshold=opt["memmap_threshold"],  # keep paging to disk
                max_optimization_threads=opt["max_optimization_threads"],  # cap CPU
            ),
        )
        deadline = time.time() + 14400  # 4h ceiling for laptop HNSW build (~2.4h measured)
        indexed_vectors = 0
        col_status = "unknown"
        while time.time() < deadline:
            info = client.get_collection(COLLECTION)
            col_status = str(info.status).split(".")[-1].lower()
            indexed_vectors = int(info.indexed_vectors_count or 0)
            if col_status == "green" and indexed_vectors >= 0.99 * (3 * n_total - n_partial_image):
                print(
                    f"  HNSW index GREEN: {indexed_vectors:,} indexed vectors "
                    f"across {info.segments_count} segments"
                )
                break
            print(
                f"    waiting for HNSW: status={col_status} indexed={indexed_vectors:,} "
                f"segments={info.segments_count} optimizer={info.optimizer_status}",
                flush=True,
            )
            time.sleep(15)
        else:
            raise RuntimeError(
                f"Qdrant collection '{COLLECTION}' did not reach green HNSW state within timeout "
                f"(status={col_status}, indexed_vectors={indexed_vectors:,})"
            )
        wall = time.time() - t0
    except Exception as e:
        print(f"\nERROR during upsert: {type(e).__name__}: {e}")
        print(f"\nIf this is a connection error, ensure the runbook:\n{RUNBOOK}")
        return 3

    # final count + stats
    final_count = client.count(COLLECTION, exact=True).count
    if final_count != n_total:
        raise RuntimeError(f"Incomplete build: expected {n_total}, got {final_count}")
    # estimate raw vector bytes from configured dtype (fp16=2B, fp32=4B)
    vec_bytes = sum(
        v["dims"] * (2 if v.get("dtype") == "fp16" else 4)
        for v in cfg["qdrant"]["vectors"].values()
    )
    est_size_gb = (final_count * vec_bytes) / (1024**3)
    stats = {
        "collection": COLLECTION,
        "qdrant_version": client.info().version,
        "total_points": final_count,
        "indexed_vectors": indexed_vectors,
        "collection_status": col_status,
        "text_coverage": n_total,
        "image_coverage": n_total - n_partial_image,
        "graph_coverage": n_total,
        "partial_image_omitted": n_partial_image,
        "upload_seconds": round(upload_seconds, 1),
        "upload_throughput_pts_sec": round(final_count / upload_seconds, 1),
        "wall_seconds": round(wall, 1),
        "throughput_pts_sec": round(final_count / wall, 1),
        "vector_storage_dtype": "fp16",
        "estimated_raw_vector_gb": round(est_size_gb, 2),
        "hnsw": cfg["qdrant"]["hnsw"],
        "optimizer": cfg["qdrant"]["optimizer"],
        "payload_fields": list(
            dict.fromkeys(
                cfg["qdrant"]["payload_fields"]
                + ["asin", "category_name", "graph_space", "title", "imgUrl"]
            )
        ),
    }
    STATS_OUT.parent.mkdir(parents=True, exist_ok=True)
    STATS_OUT.write_text(json.dumps(stats, indent=2))
    # MLflow log (best-effort; cluster may be down)
    try:
        import mlflow

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
        mlflow.set_experiment("amazan-pipeline")
        with mlflow.start_run(run_name="index-build"):
            mlflow.set_tag("stage", "build_index")
            mlflow.log_metric("total_points", final_count)
            mlflow.log_metric("partial_image_omitted", n_partial_image)
            mlflow.log_metric("wall_seconds", wall)
            mlflow.log_metric("throughput_pts_sec", final_count / wall)
            mlflow.log_metric("estimated_index_size_gb", est_size_gb)
        print("  stats logged to MLflow")
    except Exception:
        print("  MLflow log skipped (cluster down) — stats in index-build.stats.json")

    print(
        f"\nSUMMARY: collection '{COLLECTION}' — {final_count:,} points, "
        f"{n_partial_image:,} partial-image, {wall:.0f}s, "
        f"{final_count / wall:.0f} pts/sec, ~{est_size_gb:.2f}GB"
    )
    print(f"  stats -> {STATS_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
