"""Exact retrieval benchmark for the online complementary ranking policy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch

from core.neighbors import Neighbors
from core.recommendations import POOL, rank
from offline.stages.neighbors import DATA, EDGES
from offline.stages.partner_metrics import METRICS, ci, metrics, sample

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
TEXT = DATA / "embeddings/text.parquet"
GRAPH = DATA / "embeddings/graph_train_only.parquet"
ADJ = DATA / "graph/neighbors-train.npz"


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def matrix(path, positions, dim):
    """Stream vectors to the accelerator without a second full host copy."""
    result = torch.empty((len(positions), dim), device=DEVICE, dtype=DTYPE)
    seen = np.zeros(len(positions), dtype=bool)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16384, columns=["asin", "embedding"]):
        index = np.fromiter((positions[a] for a in batch.column(0).to_pylist()), dtype=np.int64)
        vecs = np.frombuffer(b"".join(batch.column(1).to_pylist()), dtype=np.float16).reshape(
            len(index), dim
        )
        seen[index] = True
        result[torch.from_numpy(index).to(DEVICE)] = torch.from_numpy(vecs.copy()).to(
            DEVICE, dtype=DTYPE
        )
    if not seen.all() or pq.ParquetFile(path).metadata.num_rows != len(positions):
        raise ValueError(f"Incomplete or duplicate vectors in {path}")
    return result


@torch.inference_mode()
def run(samples, split, observe=None):
    neighbors = Neighbors(ADJ, split="train")
    ids = pl.read_parquet(DATA / "features/enriched.parquet", columns=["asin"])["asin"].to_list()
    positions = {a: i for i, a in enumerate(ids)}
    truth = {}
    edges = EDGES if split == "legacy" else EDGES.with_name("edges-v2.parquet")
    target = "test" if split == "legacy" else split
    for a, b in (
        pl.read_parquet(edges)
        .filter(pl.col("split") == target)
        .select("asin_a", "asin_b")
        .iter_rows()
    ):
        truth.setdefault(a, set()).add(b)
        truth.setdefault(b, set()).add(a)
    pool = [a for a in truth if a in positions]
    queries = sample(pool, samples)
    truth = {a: truth[a] for a in queries}
    print("Loading train-only vectors on", DEVICE, flush=True)
    text = matrix(TEXT, positions, 1024)
    graph = matrix(GRAPH, positions, 64)
    scores = {k: [] for k in ("dense", "two_hop", "hybrid", "without_gnn")}
    warm = []
    for start in range(0, samples, 64):
        batch = queries[start : start + 64]
        idx = torch.tensor([positions[a] for a in batch], device=DEVICE)
        sims = text[idx] @ text.T
        sims[torch.arange(len(batch), device=DEVICE), idx] = -torch.inf
        dense = sims.topk(POOL).indices.cpu().tolist()
        hh = [neighbors.lookup(a, POOL) for a in batch]
        # Gather the union in one transfer per batch.
        pools = [
            list(dict.fromkeys(row + [positions[b] for b in h]))
            for row, h in zip(dense, hh, strict=True)
        ]
        cols = torch.tensor([row + [0] * (2 * POOL - len(row)) for row in pools], device=DEVICE)
        tv = sims.gather(1, cols).float().cpu().tolist()
        gv = torch.bmm(graph[cols], graph[idx, :, None]).squeeze(-1).float().cpu().tolist()
        del sims
        for a, indices, h, t, g in zip(batch, pools, hh, tv, gv, strict=True):
            keys = [ids[i] for i in indices]
            space = neighbors.space(a)
            warm.append(space is not None)
            comparable = {b: s for b, s in zip(keys, g) if space and neighbors.space(b) == space}
            rows = rank(dict(zip(keys, t)), comparable, h)
            if observe is not None:
                observe(a, rows, truth[a], neighbors)
            baseline = rank(dict(zip(keys, t)), {}, h)
            for name, order in [
                ("dense", keys[:POOL]),
                ("two_hop", list(h)),
                ("hybrid", [r.asin for r in rows]),
                ("without_gnn", [r.asin for r in baseline]),
            ]:
                scores[name].append(metrics(order, truth[a]))
    report = {}
    for name, raw in scores.items():
        vals = np.array(raw)
        report[name] = dict(zip(METRICS, vals.mean(0).tolist(), strict=True))
        report[name]["ndcg_ci95"] = ci(vals[:, 0])
        for label, mask in [("warm", np.array(warm)), ("cold", ~np.array(warm))]:
            if mask.any():
                report[name][label + "_ndcg@10"] = float(vals[mask, 0].mean())
    diff = np.subtract(scores["hybrid"], scores["two_hop"])[:, 0]
    return {
        "split": split,
        "protocol": (
            "Exact text top 100 + bounded train two-hop top 100, "
            "directed partner relevance, query bootstrap, seed 42"
        ),
        "device": DEVICE,
        "dtype": str(DTYPE),
        "queries": samples,
        "cold": warm.count(False),
        "corpus": len(ids),
        "sha256": {p.name: fingerprint(p) for p in [TEXT, GRAPH, edges, ADJ]},
        "query_sha256": hashlib.sha256(chr(10).join(queries).encode()).hexdigest(),
        "results": report,
        "hybrid_minus_two_hop_ndcg_ci95": ci(diff),
        "hybrid_minus_without_gnn_ndcg_ci95": ci(
            np.subtract(scores["hybrid"], scores["without_gnn"])[:, 0]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["legacy", "validation", "test"], default="validation")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.out = args.out or Path(f"benchmarks/{args.split}.json")
    result = json.dumps(run(args.samples, args.split), indent=2, allow_nan=False)
    print(result)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(result + chr(10), encoding="utf8")
