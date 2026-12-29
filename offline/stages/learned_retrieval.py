"""Offline first-stage partner retrieval. Fit only to training adjacency."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from core.partners import checksum, cold_rank
from offline.stages.benchmark_partners import exact_dense
from offline.stages.partner_graph import vectors
from offline.stages.partner_metrics import compare_policies, manifest, metrics, sample
from offline.stages.partner_pipeline import DATA, DEVICE, IMAGE, OUTPUT, TEXT, adjacency
from offline.stages.partner_tuning import labels

ROOT = Path("benchmarks")


def fit(x, graph, width, batch=4096):
    """Ridge prediction of mean partner text. Each anchor has equal weight."""
    if graph.split != "train" or len(x) != len(graph.ids):
        raise ValueError("Expected aligned training nodes")
    edges = torch.as_tensor(graph.edges.astype(np.int64), device=x.device)
    offsets = torch.as_tensor(graph.offsets, dtype=torch.long, device=x.device)
    text = x[:, :width].contiguous()
    center = x.mean(0, dtype=torch.float32)
    gram = 10 * torch.eye(x.shape[1], device=x.device)
    cross = torch.zeros(x.shape[1], width, device=x.device)
    for i in range(0, len(x), batch):
        end = min(len(x), i + batch)
        lo, hi = map(int, graph.offsets[[i, end]])
        targets = F.embedding_bag(
            edges[lo:hi], text, offsets[i : end + 1] - lo, include_last_offset=True, mode="mean"
        )
        features = x[i:end].float() - center
        gram.addmm_(features.T, features)
        cross.addmm_(features.T, targets.float() - center[:width])
    return center, torch.linalg.solve(gram, cross)


def evaluate(graph, train, q, queries, truth, model, wide, weights):
    center, w = model
    degrees = np.diff(graph.offsets)
    prior = torch.tensor(0.015 * np.log1p(degrees), device=q.device, dtype=torch.float32)
    text = train[:, :1024].contiguous()
    image = train[:, 1024:].contiguous()
    partner = F.normalize(text.float() - center[:1024]).to(q.dtype)
    raw = {k: [] for k in ["wide", "text", "visual", *weights]}
    elapsed = []
    for start in range(0, len(q), 64):
        keys = queries[start : start + 64]
        query = q[start : start + 64]
        mask = []
        for i, a in enumerate(keys):
            direct = graph.direct(a)
            known = direct | {a}
            if known & truth[a]:
                raise ValueError("Training overlap")
            mask.extend((i, j) for j in graph.ids.searchsorted(np.array(list(direct), dtype="S")))
            if direct:
                mask.append((i, graph.ids.searchsorted(a.encode())))
            pool = {k: v for k, v in wide[a].items() if k not in known}
            raw["wide"].append(metrics([r.asin for r in cold_rank(pool, graph)], truth[a]))
        before = perf_counter()
        base = (query[:, :1024] @ text.T).float() + prior
        if mask:
            rows, cols = zip(*mask, strict=True)
            base[list(rows), list(cols)] = -torch.inf
        visual = base + 0.2 * (query[:, 1024:] @ image.T)
        prediction = F.normalize((query.float() - center) @ w).to(q.dtype)
        learned = prediction @ partner.T
        orders = {}
        for key in raw:
            if key == "wide":
                continue
            score = base if key == "text" else visual
            if key in weights:
                score = visual + weights[key] * learned
            orders[key] = score.topk(100).indices.cpu().numpy()
        elapsed.append(perf_counter() - before)
        for key, order in orders.items():
            for a, idx in zip(keys, order, strict=True):
                raw[key].append(metrics(graph.ids[idx].astype(str).tolist(), truth[a]))
    return raw, float(np.percentile(elapsed, 95) * 1000)


@torch.inference_mode()
def main():
    graph = adjacency("train")
    folder = ROOT / "samples"
    excluded = set()
    for path in folder.glob("*.txt"):
        if not path.stem.startswith("retrieval-"):
            excluded.update(path.read_text().splitlines())
    cohorts = {}
    for split in ("validation", "test"):
        truth = labels(split)
        pool = sorted(set(truth) - excluded)
        cold = [a for a in pool if not graph.degree(a)]
        warm = [a for a in pool if graph.degree(a)]
        keys = sorted(sample(cold, 1000, seed=303) + sample(warm, 1000, seed=304))
        excluded.update(keys)
        cohorts[split] = keys, {a: truth[a] for a in keys}
        del truth
    query_ids = [a for keys, _ in cohorts.values() for a in keys]
    ids = np.union1d(graph.ids, np.array(query_ids, dtype="S"))
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    x = torch.cat(
        [
            torch.as_tensor(vectors(path, ids, d, allow_null=d == 512), device=DEVICE, dtype=dtype)
            for path, d in [(TEXT, 1024), (IMAGE, 512)]
        ],
        dim=1,
    )
    train = x[ids.searchsorted(graph.ids)]
    start = perf_counter()
    model = fit(train, graph, 1024)
    if not torch.isfinite(model[1]).all().item():
        raise ValueError("Nonfinite partner projection")
    report = dict(
        fit_seconds=perf_counter() - start,
        train_nodes=len(train),
        device=DEVICE,
        sha256={
            p.name: checksum(p) for p in [TEXT, IMAGE, OUTPUT, DATA / "graph/neighbors-train.npz"]
        },
    )
    weights = {"ridge_low": 0.1, "ridge_mid": 0.25, "ridge_high": 0.5}
    for split, (keys, truth) in cohorts.items():
        q = x[ids.searchsorted(np.array(keys, dtype="S"))]
        wide = exact_dense(TEXT, keys, q[:, :1024], device=DEVICE, limit=400)
        raw, ms = evaluate(graph, train, q, keys, truth, model, wide, weights)
        if split == "validation":
            chosen = max(weights, key=lambda k: np.mean(raw[k], axis=0)[3])
            weights = {chosen: weights[chosen]}
        report[split] = compare_policies(raw, [graph.degree(a) for a in keys], chosen)
        report[split]["query_sha256"] = manifest(folder / f"retrieval-{split}.txt", keys)
        report[split]["joint_scoring_batch_p95_ms"] = ms
        print(split, report[split]["results"], flush=True)
    if DEVICE == "cuda":
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    (ROOT / "learned-retrieval.json").write_text(json.dumps(report, indent=2) + chr(10))


if __name__ == "__main__":
    main()
