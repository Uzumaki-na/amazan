"""HNSW ANN recall@10 vs exact brute-force benchmark (NFR: recall@10 >= 0.95).

Compares live Qdrant HNSW search against exact GPU/CPU cosine brute-force over
all 1.36M text_dense vectors and writes JSON results to
Data(amazan)/eval/hnsw_recall_bench.json.

Run (ML venv, Qdrant port-forward on 6333+6334):
    .venv-ml/Scripts/python.exe -m core.tests.bench_hnsw_recall --queries 50
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from qdrant_client import QdrantClient
from qdrant_client.models import SearchParams

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data(amazan)"
TEXT_PATH = DATA / "embeddings" / "text.parquet"
OUT_PATH = DATA / "eval" / "hnsw_recall_bench.json"
COLLECTION = "amazan-products"
NFR_RECALL_AT_10 = 0.95


def _pct(values: list[float], p: float) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, int(round(p / 100.0 * (len(s) - 1))))
    return round(s[idx], 2)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Qdrant HNSW recall@10 vs brute-force")
    parser.add_argument("--queries", type=int, default=50, help="Number of random corpus queries")
    parser.add_argument("--ef", type=int, default=256, help="HNSW ef_search parameter")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    client = QdrantClient(url=args.qdrant_url, grpc_port=6334, prefer_grpc=True, timeout=60)
    info = client.get_collection(COLLECTION)
    status = str(info.status).split(".")[-1].lower()
    indexed = int(info.indexed_vectors_count or 0)
    print(f"Collection '{COLLECTION}': status={status} points={info.points_count:,} "
          f"indexed={indexed:,} segments={info.segments_count}")
    if indexed == 0:
        print("FAIL: collection has 0 indexed vectors (plain brute-force, not HNSW).")
        client.close()
        return 1

    df = pl.read_parquet(TEXT_PATH, columns=["asin", "embedding"])
    all_asins = df["asin"].to_list()
    blobs = df["embedding"].to_list()
    n = len(all_asins)
    mat = np.empty((n, 1024), dtype=np.float16)
    for i, b in enumerate(blobs):
        mat[i] = np.frombuffer(b, dtype=np.float16)
    del df, blobs

    rng = np.random.default_rng(args.seed)
    q_indices = rng.choice(n, size=args.queries, replace=False)
    q_vecs = mat[q_indices].astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    if device.type == "cuda":
        m_gpu = torch.from_numpy(mat).to(device)
        q_gpu = torch.from_numpy(q_vecs).half().to(device)
        bf_top = (q_gpu @ m_gpu.T).topk(10, dim=1).indices.cpu().numpy()
        del m_gpu, q_gpu
        torch.cuda.empty_cache()
    else:
        sims = q_vecs @ mat.astype(np.float32).T
        bf_top = np.argpartition(-sims, 10, axis=1)[:, :10]
    bf_sets = [{all_asins[int(i)] for i in row} for row in bf_top]
    print(f"Exact top-10 for {args.queries} queries computed in {time.perf_counter()-t0:.2f}s "
          f"({device})")
    del mat

    recalls: list[float] = []
    cold_ms: list[float] = []
    warm_ms: list[float] = []
    for qv, exact in zip(q_vecs, bf_sets, strict=True):
        t_q = time.perf_counter()
        res = client.query_points(
            collection_name=COLLECTION,
            query=qv.tolist(),
            using="text_dense",
            limit=10,
            with_payload=["asin"],
            search_params=SearchParams(hnsw_ef=args.ef),
        )
        cold_ms.append((time.perf_counter() - t_q) * 1000.0)
        got = {str((p.payload or {}).get("asin")) for p in res.points}
        recalls.append(len(got & exact) / 10.0)

    for qv in q_vecs:
        t_q = time.perf_counter()
        client.query_points(
            collection_name=COLLECTION,
            query=qv.tolist(),
            using="text_dense",
            limit=10,
            with_payload=["asin"],
            search_params=SearchParams(hnsw_ef=args.ef),
        )
        warm_ms.append((time.perf_counter() - t_q) * 1000.0)
    client.close()

    mean_recall = float(np.mean(recalls))
    report = {
        "collection": COLLECTION,
        "status": status,
        "points_count": int(info.points_count or 0),
        "indexed_vectors_count": indexed,
        "segments_count": int(info.segments_count or 0),
        "queries": args.queries,
        "hnsw_ef": args.ef,
        "seed": args.seed,
        "recall_at_10": {
            "mean": round(mean_recall, 4),
            "min": round(float(np.min(recalls)), 4),
            "p10": round(float(np.percentile(recalls, 10)), 4),
            "nfr_target": NFR_RECALL_AT_10,
            "passed": mean_recall >= NFR_RECALL_AT_10,
        },
        "qdrant_latency_ms": {
            "cold": {
                "min": round(min(cold_ms), 2),
                "p50": _pct(cold_ms, 50),
                "p95": _pct(cold_ms, 95),
                "p99": _pct(cold_ms, 99),
                "max": round(max(cold_ms), 2),
            },
            "warm": {
                "min": round(min(warm_ms), 2),
                "p50": _pct(warm_ms, 50),
                "p95": _pct(warm_ms, 95),
                "p99": _pct(warm_ms, 99),
                "max": round(max(warm_ms), 2),
            },
        },
        "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"HNSW recall@10 mean={mean_recall:.4f} (NFR >= {NFR_RECALL_AT_10}) -> "
          f"{'PASS' if report['recall_at_10']['passed'] else 'FAIL'}")
    print(f"Qdrant cold: {report['qdrant_latency_ms']['cold']}")
    print(f"Qdrant warm: {report['qdrant_latency_ms']['warm']}")
    print(f"Saved -> {args.out}")
    return 0 if report["recall_at_10"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
