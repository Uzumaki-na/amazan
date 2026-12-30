"""Freeze the ranker, refresh history with validation reviewers and predict unseen test pairs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from core.neighbors import Neighbors
from core.partners import checksum, cold_rank, graph_id, unpack
from offline.stages.benchmark_partners import cohorts, exact_dense, profiles, relevance
from offline.stages.neighbors import build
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


def orders(queries, graph, rows, dense):
    for a in queries:
        ranked = unpack(rows[a], graph.ids) if a in rows else cold_rank(dense[a], graph)
        order = [item.asin for item in ranked]
        if graph.direct(a).intersection(order) or a in order:
            raise ValueError("Observed edge in discovery list")
        yield order


def score(queries, truth, train, observed, baseline, refreshed):
    raw = {k: [] for k in ("frozen", "filter_only", "refreshed", "oracle_at_100")}
    for a, old, new in zip(queries, baseline, refreshed, strict=True):
        seen = observed.direct(a)
        if not train.direct(a) <= seen or seen & (truth[a] | set(new)) or a in new:
            raise ValueError("Inconsistent history or leakage")
        filtered = [b for b in old if b not in seen]
        ideal = sorted(new[:100], key=lambda b: b not in truth[a])
        for key, order in zip(raw, (old, filtered, new, ideal), strict=True):
            raw[key].append(metrics(order, truth[a]))
    return compare_policies(raw, [train.degree(a) for a in queries], "refreshed")


def run(device=DEVICE):
    state = json.loads(MODEL.read_text())
    if state["inputs"] != input_hashes() or state["fit_split"] != "validation":
        raise ValueError("Training inputs changed")
    truth = relevance()
    excluded = cohorts(truth)
    queries = sample(
        truth, 10000, seed=731, excluded=excluded["reference"] + excluded["replication"]
    )
    truth = {a: truth[a] for a in queries}
    train = adjacency("train")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "history.npz"
        build(pl.read_parquet(OUTPUT), path, "observed")
        observed = Neighbors(path, split="observed")
    frozen = profiles(queries, train, state, device)
    warm = [a for a in queries if observed.degree(a)]
    rows = compile_rows(
        observed, observed.ids.searchsorted(np.asarray(warm, dtype="S")), state, device
    )
    updated = dict(zip(warm, rows, strict=True))
    cold = [a for a in queries if a not in frozen]
    dense = (
        exact_dense(TEXT, cold, vectors(TEXT, np.asarray(cold, dtype="S"), 1024), device=device)
        if cold
        else {}
    )
    report = score(
        queries,
        truth,
        train,
        observed,
        orders(queries, train, frozen, dense),
        orders(queries, observed, updated, dense),
    )
    report.update(
        protocol="Test edges, frozen validation-fitted weights. Refreshed uses train + "
        "validation reviewers. Slices use original training degree. "
        "Oracle sorts retrieved 100 by test label for diagnosis only.",
        seed=731,
        queries=len(queries),
        query_sha256=manifest(Path("benchmarks/samples/history.txt"), queries),
        model_sha256=checksum(MODEL),
        history_sha256=graph_id(observed),
        edges_sha256=checksum(OUTPUT),
        newly_warm=len(warm) - len(frozen),
        device=device,
    )
    print(report["results"])
    Path("benchmarks/history.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + chr(10)
    )


if __name__ == "__main__":
    run()
