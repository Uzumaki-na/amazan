"""Select discovery policies on validation, then evaluate locked choices on new anchors."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from core.partners import checksum, graph_id
from offline.stages.benchmark_partners import exact_dense
from offline.stages.partner_graph import vectors
from offline.stages.partner_metrics import compare_policies, manifest, metrics, sample
from offline.stages.partner_model import FEATURES, Ranker
from offline.stages.partner_pipeline import (
    DATA,
    DEVICE,
    MODEL,
    OUTPUT,
    TEXT,
    adjacency,
    input_hashes,
    profile_batches,
)

ROOT = Path("benchmarks")
POLICY = ROOT / "partner-policy.json"
WIDTH = 800
# Coefficients for log reviewer mass, cosine similarity and log common-neighbor evidence.
ADJUSTMENTS = (
    (0, 0, 0),
    (0.2, 0, 0),
    (-0.2, 0, 0),
    (0, 2, 0),
    (0, -2, 0),
    (0, 0, 0.4),
    (0, 0, -0.4),
)
COLD = (
    (100, 0.1, 0.015),
    (400, 0.1, 0.015),
    (400, 0.1, 0.03),
    (400, 0.1, 0.05),
    (400, 0.2, 0.02),
    (400, 0.05, 0.01),
)


def labels(split):
    if split not in ("validation", "test"):
        raise ValueError("Invalid evaluation split")
    edges = (
        pl.scan_parquet(OUTPUT)
        .filter(pl.col("split") == split)
        .select("asin_a", "asin_b")
        .collect()
    )
    truth = {}
    for a, b in edges.iter_rows():
        truth.setdefault(a, set()).add(b)
        truth.setdefault(b, set()).add(a)
    return truth


def adjusted(base, batch, weights):
    for key, weight in zip(("users", "text", "aa"), weights, strict=True):
        if weight:
            base = base + weight * batch.x[:, :, FEATURES.index(key)]
    return base


def partition_scores(batch, ranker):
    base = ranker(batch.x, batch.valid)
    return [adjusted(base, batch, w) for w in ADJUSTMENTS]


def top(scores, ids, width):
    scores = scores[:, :width]
    order = scores.argsort(dim=1, descending=True, stable=True)[:, :100]
    return ids.gather(1, order).masked_fill(~scores.gather(1, order).isfinite(), -1).cpu().numpy()


def warm_orders(graph, anchors, state, device):
    ranker = Ranker(state, device)
    queries = graph.ids.searchsorted(np.asarray(anchors, dtype="S"))
    for slots, index, batch in profile_batches(graph, queries, device, limit=WIDTH):
        scores = partition_scores(batch, ranker)
        tables = [top(scores[0], batch.ids, 200)] + [top(x, batch.ids, WIDTH) for x in scores]
        keys = graph.ids[index]
        for i, slot in enumerate(slots):
            yield anchors[slot], [[k.decode() for k in keys[row[i][row[i] >= 0]]] for row in tables]


def cold_orders(graph, anchors, device):
    q = vectors(TEXT, np.asarray(anchors, dtype="S"), 1024)
    dense = exact_dense(TEXT, anchors, q, device=device, limit=400)
    for a in anchors:
        keys = list(dense[a])
        values = np.array(list(dense[a].values()))
        degree = np.array([graph.degree(k) for k in keys])
        options = []
        for width, bonus, weight in COLD:
            score = values + bonus * (degree > 0) + weight * np.log1p(degree)
            order = np.lexsort((keys[:width], -score[:width]))[:100]
            options.append([keys[j] for j in order])
        yield a, options


def choose(values, minimum=300):
    """Prefer the incumbent unless a paired improvement exceeds one standard error."""
    x = np.asarray(values, dtype=float)
    if len(x) < minimum:
        return 0
    delta = x - x[:, 0:1]
    gain = delta.mean(0) - delta.std(0) / np.sqrt(len(x))
    return int(gain.argmax())


def evaluate(graph, state, anchors, truth, device, policy=None):
    warm = [a for a in anchors if graph.degree(a)]
    cold = [a for a in anchors if not graph.degree(a)]
    data = {}
    for group, stream in [
        (warm, warm_orders(graph, warm, state, device)),
        (cold, cold_orders(graph, cold, device)),
    ]:
        if not group:
            continue
        for a, orders in stream:
            known = graph.direct(a) | {a}
            if known.intersection(truth[a]) or any(known.intersection(order) for order in orders):
                raise ValueError("Known pair in discovery benchmark")
            data[a] = [metrics(order, truth[a]) for order in orders]
    if policy is None:
        scores = np.array([[r[0] for r in data[a]] for a in warm])
        spaces = np.array([graph.space(a) for a in warm])
        cold_scores = np.array([[r[0] for r in data[a]] for a in cold])
        choice = choose(cold_scores)
        print("warm", scores.mean(0), "cold", cold_scores.mean(0), flush=True)
        return dict(
            by_space={str(k): choose(scores[spaces == k]) for k in np.unique(spaces)},
            cold=choice,
            validation_warm=scores.mean(0).tolist(),
            validation_cold=cold_scores.mean(0).tolist(),
            warm_count=len(warm),
            cold_count=len(cold),
            adjustments=ADJUSTMENTS,
            cold_grid=COLD,
            width=WIDTH,
        )
    raw = {name: [] for name in ("baseline", "expanded", "adaptive")}
    for a in anchors:
        rows = data[a]
        space = graph.space(a)
        idx = policy["by_space"].get(space, 0) if space else policy["cold"]
        raw["baseline"].append(rows[0])
        raw["expanded"].append(rows[1])
        raw["adaptive"].append(rows[idx])
    return compare_policies(raw, [graph.degree(a) for a in anchors], "adaptive")


def load_policy(digest):
    policy = json.loads(POLICY.read_text())
    if (
        policy["model_sha256"] != digest
        or policy["split"] != "validation"
        or policy["width"] != WIDTH
        or policy["adjustments"] != list(map(list, ADJUSTMENTS))
        or policy["cold_grid"] != list(map(list, COLD))
    ):
        raise ValueError("Policy or model mismatch")
    if (
        type(policy["cold"]) is not int
        or not 0 <= policy["cold"] < len(COLD)
        or any(
            type(i) is not int or not 0 <= i <= len(ADJUSTMENTS)
            for i in policy["by_space"].values()
        )
    ):
        raise ValueError("Invalid policy choice")
    return policy


def selected_batch(batch, ranker, choice):
    if choice == 0:
        from offline.stages.partner_model import Batch

        batch = Batch(batch.ids[:, :200], batch.x[:, :200], batch.valid[:, :200])
    return batch, adjusted(ranker(batch.x, batch.valid), batch, ADJUSTMENTS[max(choice - 1, 0)])


def build(device=DEVICE):
    from core.partners import WIDE_ROW, PartnerIndex
    from core.recommendations import POOL
    from offline.stages.partner_artifact import publish
    from offline.stages.partner_pipeline import pack

    digest = checksum(MODEL)
    pinned = checksum(POLICY)
    policy = load_policy(digest)
    state = json.loads(MODEL.read_text())
    if state["inputs"] != input_hashes() or state["fit_split"] != "validation":
        raise ValueError("Training data mismatch")
    graph = adjacency("full")
    ranker = Ranker(state, device)
    rows = np.empty((len(graph.ids), POOL), dtype=WIDE_ROW)
    for slots, index, batch in profile_batches(graph, np.arange(len(rows)), device, limit=WIDTH):
        space = graph.spaces[slots[0]].decode()
        batch, scores = selected_batch(batch, ranker, policy["by_space"].get(space, 0))
        rows[slots] = pack(batch, scores, index, layout=WIDE_ROW)
    if checksum(MODEL) != digest or checksum(POLICY) != pinned:
        raise ValueError("Model or policy changed during compilation")
    path = publish(
        DATA / "graph/partners-adaptive",
        graph,
        rows,
        dict(model_sha256=digest, policy_sha256=pinned, cold=COLD[policy["cold"]]),
    )
    check = PartnerIndex(path, graph, model=MODEL)
    print(path, check.rows.shape, flush=True)


def run(split, device=DEVICE):
    state = json.loads(MODEL.read_text())
    graph = adjacency("train")
    if (
        graph_id(graph) != state["graph_sha256"]
        or state["inputs"] != input_hashes()
        or state["fit_split"] != "validation"
    ):
        raise ValueError("Mismatched training snapshot")
    digest = checksum(MODEL)
    if split == "validation":
        fit = DATA / "eval/listwise-fit.txt"
        if checksum(fit) != state["query_sha256"]:
            raise ValueError("Invalid fitting manifest")
        excluded = fit.read_text().splitlines()
        count, seed = 20000, 833
        dest = POLICY
        policy = None
    else:
        policy = load_policy(digest)
        excluded = set()
        for name in ("reference", "replication", "history", "tune"):
            excluded.update((ROOT / f"samples/{name}.txt").read_text().splitlines())
        count, seed = 15000, 834
        dest = ROOT / "adaptive.json"
    truth = labels(split)
    anchors = sample(truth, count, seed=seed, excluded=excluded)
    result = evaluate(graph, state, anchors, {a: truth[a] for a in anchors}, device, policy)
    name = "tune" if policy is None else "adaptive"
    result.update(
        queries=count,
        seed=seed,
        split=split,
        model_sha256=digest,
        query_sha256=manifest(ROOT / f"samples/{name}.txt", anchors),
    )
    if policy:
        result["policy_sha256"] = checksum(POLICY)
        print(result["results"], result["ndcg_delta"], flush=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes((json.dumps(result, allow_nan=False, indent=2) + chr(10)).encode("utf8"))
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["validation", "test", "build"])
    action = parser.parse_args().split
    if action == "build":
        build()
    else:
        run(action)
