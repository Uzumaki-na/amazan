"""Fit on validation partner labels only. Compare to the fixed policy on test."""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from core.learned import FEATURES, MODEL, features, rerank
from offline.stages.benchmark_hybrid import ci, metrics, run


def train():
    rng = np.random.default_rng(42)
    differences = []

    def collect(a, rows, truth, neighbors):
        if not any("two_hop_rank" in r.evidence for r in rows):
            return
        positives = [r for r in rows if r.asin in truth]
        negatives = [r for r in rows if r.asin not in truth]
        if not positives or not negatives:
            return
        for _ in range(24):
            pos = positives[rng.integers(len(positives))]
            neg = negatives[rng.integers(len(negatives))]
            differences.append(
                np.subtract(
                    features(pos, neighbors.degree(pos.asin)),
                    features(neg, neighbors.degree(neg.asin)),
                )
            )

    report = run(6000, "validation", collect)
    x = np.array(differences)
    scale = np.maximum(x.std(0), 1e-6)
    model = LogisticRegression(C=0.01, fit_intercept=False, max_iter=500)
    model.fit(np.vstack([x, -x]) / scale, np.repeat([1, 0], len(x)))
    weights = (model.coef_[0] / scale).tolist()
    MODEL.write_text(
        json.dumps(
            {
                "features": FEATURES,
                "weights": weights,
                "pairs": len(x),
                "fit_split": "validation",
                "queries": report["queries"],
                "query_sha256": report["query_sha256"],
            },
            indent=2,
        )
        + chr(10)
    )
    return weights


def compare(weights):
    learned = []
    baseline = []

    def score(a, rows, truth, neighbors):
        order = rerank(rows, neighbors, weights)
        learned.append(metrics([r.asin for r in order], truth))
        baseline.append(metrics([r.asin for r in rows], truth))

    report = run(2000, "test", score)
    result = report["results"]
    result["pairwise"] = dict(
        zip(
            ["ndcg@10", "recall@10", "recall@50", "recall@100", "mrr@10"],
            np.mean(learned, 0).tolist(),
            strict=True,
        )
    )
    report["pairwise_minus_hybrid_ndcg_ci95"] = ci(np.subtract(learned, baseline)[:, 0])
    print(result["pairwise"], report["pairwise_minus_hybrid_ndcg_ci95"])
    Path("benchmarks/ranking.json").write_text(json.dumps(report, indent=2) + chr(10))


if __name__ == "__main__":
    compare(train())
