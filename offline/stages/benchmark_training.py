"""Train a real category in memory and check validation recall against edge-wise scoring."""

import argparse
import json
import statistics
import time
from pathlib import Path

import polars as pl
import torch
import torch.nn.functional as F

from offline.stages import train_gnn as train


@torch.inference_mode()
def reference(emb, edges):
    # Small bounded chunks also work on the largest product partitions.
    x = emb.half() if emb.is_cuda else emb.float()
    queries, targets = train._symmetrize(edges)
    hits = 0
    for start in range(0, len(queries), 512):
        q = queries[start : start + 512]
        sim = x[q] @ x.T
        sim.scatter_(1, q[:, None], -torch.inf)
        matches = sim.topk(10, dim=1).indices == targets[start : start + len(q), None]
        hits += matches.any(1).sum().item()
    return hits / len(queries)


def measure(fn, x, edges):
    fn(x, edges)
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        score = fn(x, edges)
        samples.append(1000 * (time.perf_counter() - start))
    return score, round(statistics.median(samples), 3)


def run(category):
    products, edges = train.load_partition()
    products = products.filter(pl.col("cat") == category)
    edges = edges.filter(pl.col("category_id") == category)
    if not len(products) or not edges.filter(pl.col("split") == "validation").height:
        raise ValueError("Choose a category with validation partners")
    text = (
        pl.scan_parquet(train.TEXT)
        .filter(pl.col("asin").is_in(products["asin"].implode()))
        .collect()
    )
    metrics, state = train.train_category(category, products, edges, text)
    metrics.pop("per_epoch_loss")
    _, x, tr, val = train.build_graph(category, products, edges, text, train.DEVICE)
    model = train.GraphSAGE().to(train.DEVICE).eval()
    model.load_state_dict(state)
    with (
        torch.inference_mode(),
        torch.amp.autocast(
            device_type=train.DEVICE.type, dtype=torch.bfloat16, enabled=train.USE_BF16
        ),
    ):
        emb = F.normalize(
            model(x.bfloat16() if train.USE_BF16 else x.float(), train._symmetrize(tr)).float(),
            dim=-1,
        )
    score, ms = measure(reference, emb, val)
    actual, optimized_ms = measure(train.recall_at_k, emb, val)
    if score != actual:
        raise RuntimeError(f"Recall parity failed: {score} vs {actual}")
    return {
        "category": category,
        "device": torch.cuda.get_device_name() if train.DEVICE.type == "cuda" else "cpu",
        "epochs": train.EPOCHS,
        "metrics": metrics,
        "directed_queries": 2 * val.shape[1],
        "unique_queries": val.unique().numel(),
        "reference_recall": score,
        "optimized_recall": actual,
        "reference_median_ms": ms,
        "optimized_median_ms": optimized_ms,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="1140")
    args = parser.parse_args()
    result = run(args.category)
    print(result)
    path = Path("benchmarks/training.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(result, indent=2) + chr(10), encoding="utf8")
