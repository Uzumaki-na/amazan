"""Paired discovery benchmark with independent anchor resampling and a cold-start slice."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch

from core.learned import load_weights, rerank
from core.partners import checksum, cold_rank, graph_id, unpack
from core.recommendations import POOL, rank
from offline.stages.benchmark_hybrid import GRAPH
from offline.stages.neighbors import DATA
from offline.stages.partner_graph import vectors
from offline.stages.partner_metrics import compare_policies, manifest, metrics, sample
from offline.stages.partner_pipeline import (
    DEVICE,
    MODEL,
    OUTPUT,
    TEXT,
    adjacency,
    compile_rows,
    input_hashes,
)


@torch.inference_mode()
def exact_dense(path, queries, embeddings, *, device, limit=POOL, block=65536, batch=256):
    """Exact top-k by merging disjoint tiles without loading the full catalog on GPU."""
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    q = torch.as_tensor(embeddings, dtype=dtype, device=device)
    scores = torch.full((len(q), limit), -torch.inf, dtype=dtype, device=device)
    best = torch.zeros_like(scores, dtype=torch.long)
    keys = []
    query_index = {a: i for i, a in enumerate(queries)}
    for group in pq.ParquetFile(path).iter_batches(batch_size=block, columns=["asin", "embedding"]):
        ids = group.column(0).to_pylist()
        data = np.frombuffer(b"".join(group.column(1).to_pylist()), dtype=np.float16)
        items = torch.as_tensor(
            data.reshape(len(ids), q.shape[1]).copy(), device=device, dtype=dtype
        )
        self_ids = [(query_index[a], i) for i, a in enumerate(ids) if a in query_index]
        for start in range(0, len(q), batch):
            sub = slice(start, start + batch)
            sim = q[sub] @ items.T
            own = [(i - start, j) for i, j in self_ids if start <= i < start + batch]
            if own:
                rows, cols = zip(*own, strict=True)
                sim[list(rows), list(cols)] = -torch.inf
            s, indices = sim.topk(min(limit, len(ids)))
            joined = torch.cat([best[sub], indices + len(keys)], dim=1)
            vals, chosen = torch.cat([scores[sub], s], dim=1).topk(limit)
            best[sub] = joined.gather(1, chosen)
            scores[sub] = vals
        keys.extend(ids)
    if not scores.isfinite().all() or len(set(keys)) != len(keys) or not set(queries) <= set(keys):
        raise ValueError("Incomplete or duplicate text catalog")
    return {
        a: {keys[i]: v for i, v in zip(ii, ss, strict=True)}
        for a, ii, ss in zip(
            queries, best.cpu().tolist(), scores.float().cpu().tolist(), strict=True
        )
    }


def cohorts(truth, *, reference=2000, replication=8000):
    first = sample(truth, reference)
    return {
        "reference": first,
        "replication": sample(truth, replication, seed=20261229, excluded=first),
    }


def relevance():
    edges = (
        pl.scan_parquet(OUTPUT)
        .filter(pl.col("split") == "test")
        .select("asin_a", "asin_b")
        .collect()
    )
    truth = {}
    for a, b in edges.iter_rows():
        truth.setdefault(a, set()).add(b)
        truth.setdefault(b, set()).add(a)
    return truth


def profiles(queries, graph, state, device):
    if graph.split != "train" or graph_id(graph) != state["graph_sha256"]:
        raise ValueError("Evaluation requires the model's training graph")
    which = [a for a in queries if graph.degree(a)]
    indices = graph.ids.searchsorted(np.asarray(which, dtype="S"))
    table = compile_rows(graph, indices, state, device)
    return dict(zip(which, table, strict=True))


def baselines(queries, graph, dense, device):
    """Score dense and path candidates in the same learned spaces as the live policy."""
    ids = graph.ids
    index = {a.decode(): i for i, a in enumerate(ids)}
    text = torch.as_tensor(vectors(TEXT, ids, 1024), device=device)
    gnn = torch.as_tensor(vectors(GRAPH, ids, 64), device=device)
    if device == "cpu":
        text, gnn = text.float(), gnn.float()
    weights = load_weights()
    for start in range(0, len(queries), 128):
        batch = queries[start : start + 128]
        paths = [graph.lookup(a, POOL) for a in batch]
        pools = [list(dict.fromkeys([*dense[a], *p])) for a, p in zip(batch, paths, strict=True)]
        anchors = torch.tensor([index.get(a, 0) for a in batch], device=device)
        targets = torch.tensor(
            [[index.get(b, 0) for b in row] + [0] * (2 * POOL - len(row)) for row in pools],
            device=device,
        )

        def cosine(x):
            return torch.bmm(x[targets], x[anchors, :, None]).squeeze(-1).float().cpu().tolist()

        ts, gs = cosine(text), cosine(gnn)
        for a, path, pool, t, g in zip(batch, paths, pools, ts, gs, strict=True):
            direct = graph.direct(a)
            space = graph.space(a)
            scores = {b: dense[a].get(b, v) for b, v in zip(pool, t) if b not in direct}
            comparable = {
                b: v for b, v in zip(pool, g) if b in scores and space and graph.space(b) == space
            }
            rows = rerank(rank(scores, comparable, path), graph, weights)
            yield a, list(path), [r.asin for r in rows]


def compare(queries, truth, graph, dense, compiled, device):
    raw = {k: [] for k in ["dense", "two_hop", "pairwise_unseen", "listwise"]}
    degrees = []
    for a, path, previous in baselines(queries, graph, dense, device):
        degrees.append(graph.degree(a))
        if a in compiled:
            ranked = unpack(compiled[a], graph.ids)
        else:
            ranked = cold_rank(dense[a], graph)
        proposed = [r.asin for r in ranked]
        observed = graph.direct(a) | {a}
        if observed & truth[a] or observed.intersection(proposed):
            raise ValueError("Known edge or self-match in discovery evaluation")
        for name, order in [
            ("dense", list(dense[a])),
            ("two_hop", path),
            ("pairwise_unseen", previous),
            ("listwise", proposed),
        ]:
            raw[name].append(metrics(order, truth[a]))
    return compare_policies(raw, degrees, "listwise")


def run(device=DEVICE):
    graph = adjacency("train")
    state = json.loads(MODEL.read_text())
    fingerprints = input_hashes()
    if fingerprints != state["inputs"] or state["fit_split"] != "validation":
        raise ValueError("Model training inputs changed")
    truth = relevance()
    samples = cohorts(truth)
    queries = sorted(samples["reference"] + samples["replication"])
    truth = {a: truth[a] for a in queries}
    print("Compiling train-only recommendations", flush=True)
    compiled = profiles(queries, graph, state, device)
    print("Exact tiled text search", flush=True)
    q = vectors(TEXT, np.array(queries, dtype="S"), 1024)
    dense = exact_dense(TEXT, queries, q, device=device)
    report = {
        "protocol": (
            "Unobserved test partners. Training-only graph, exact dense top 100, "
            "2,000 query bootstrap resamples."
        ),
        "device": device,
        "split": "test",
        "sha256": {
            **fingerprints,
            GRAPH.name: checksum(GRAPH),
            MODEL.name: checksum(MODEL),
            "training_graph": graph_id(graph),
        },
    }
    fit_manifest = DATA / "eval/listwise-fit.txt"
    if fit_manifest.exists() and checksum(fit_manifest) == state["query_sha256"]:
        fitting = set(fit_manifest.read_text().splitlines())
    else:
        fitting = None
    for key, cohort in samples.items():
        print("Scoring", key, flush=True)
        result = compare(cohort, truth, graph, dense, compiled, device)
        result.update(
            queries=len(cohort),
            seed=42 if key == "reference" else 20261229,
            query_sha256=manifest(Path(f"benchmarks/samples/{key}.txt"), cohort),
        )
        if fitting is not None:
            result["fit_anchor_overlap"] = len(fitting.intersection(cohort))
        report[key] = result
        print(
            key, result["results"]["listwise"], result["ndcg_delta"]["pairwise_unseen"], flush=True
        )
    if device == "cuda":
        report["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    Path("benchmarks/partners.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + chr(10)
    )


if __name__ == "__main__":
    run()
