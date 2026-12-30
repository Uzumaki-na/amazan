"""Measure unseen partner discovery and the coverage of a popularity source."""

import json
from pathlib import Path

import numpy as np

from core.learned import load_weights, rerank
from core.recommendations import rank
from offline.stages.benchmark_hybrid import ci, metrics, run


def popularity(neighbors):
    order = np.argsort(-np.diff(neighbors.offsets), kind="stable")
    groups = {}
    for i in order:
        group = groups.setdefault(neighbors.spaces[i], [])
        if len(group) < 100:
            group.append(neighbors.ids[i].decode())
    return groups


def unseen(rows, direct):
    keep = [r for r in rows if r.asin not in direct]
    return rank(
        {r.asin: r.evidence["text"] for r in keep},
        {r.asin: r.evidence["graph"] for r in keep if "graph" in r.evidence},
        {r.asin: r.evidence["adamic_adar"] for r in keep if "adamic_adar" in r.evidence},
    )


def compare(split):
    weights = load_weights()
    groups = None
    raw = {"pairwise": [], "unseen": []}
    coverage = []

    def collect(a, rows, truth, neighbors):
        nonlocal groups
        if groups is None:
            groups = popularity(neighbors)
        direct = neighbors.direct(a)
        if truth & direct:
            raise ValueError("Observed edge leaked into relevance labels")
        novel = unseen(rows, direct)
        for name, pool in [("pairwise", rows), ("unseen", novel)]:
            order = rerank(pool, neighbors, weights)
            raw[name].append(metrics([r.asin for r in order], truth))
        hits = truth.intersection(r.asin for r in novel)
        extra = set(groups.get((neighbors.space(a) or "").encode(), [])) - direct - {a}
        expanded = hits | (truth & extra)
        coverage.append(
            [
                len(rows) - len(novel),
                bool(hits),
                bool(expanded),
                len(hits) / len(truth),
                len(expanded) / len(truth),
            ]
        )

    report = run(2000, split, collect)
    for name, values in raw.items():
        report["results"][name] = dict(
            zip(
                ["ndcg@10", "recall@10", "recall@50", "recall@100", "mrr@10"],
                np.mean(values, axis=0).tolist(),
                strict=True,
            )
        )
    report["pool"] = dict(
        zip(
            ["mean_removed", "hit_rate", "expanded_hit_rate", "recall", "expanded_recall"],
            np.mean(coverage, axis=0).tolist(),
            strict=True,
        )
    )
    report["unseen_minus_pairwise_ndcg_ci95"] = ci(
        np.subtract(raw["unseen"], raw["pairwise"])[:, 0]
    )
    Path(f"benchmarks/novel-{split}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + chr(10)
    )
    print(
        report["results"]["unseen"],
        report["pool"],
        report["unseen_minus_pairwise_ndcg_ci95"],
        flush=True,
    )


if __name__ == "__main__":
    compare("validation")
    compare("test")
