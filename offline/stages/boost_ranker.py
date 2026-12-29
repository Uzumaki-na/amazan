"""Learn a compact tree ensemble on validation queries and audit retrieval on test."""

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from core.learned import load_weights
from core.learned import rerank as pairwise
from offline.stages.benchmark_hybrid import ci, metrics, run
from offline.stages.boosted import COLUMNS, MODEL, Ensemble, inputs, load_model, rerank


def train():
    rng = np.random.default_rng(42)
    x, y = [], []

    def collect(a, rows, truth, neighbors):
        if not any("two_hop_rank" in r.evidence for r in rows):
            return
        positives = [r for r in rows if r.asin in truth]
        negatives = [r for r in rows if r.asin not in truth]
        if not positives or not negatives:
            return
        degree = neighbors.degree(a)
        sample = rng.choice(len(negatives), min(len(negatives), 20 * len(positives)), replace=False)
        for row in positives + [negatives[i] for i in sample]:
            x.append(inputs(row, neighbors.degree(row.asin), degree))
            y.append(int(row.asin in truth))

    report = run(6000, "validation", collect)
    model = GradientBoostingClassifier(
        init="zero",
        n_estimators=80,
        max_depth=3,
        min_samples_leaf=40,
        learning_rate=0.1,
        random_state=42,
    )
    model.fit(x, y)
    trees = export(model)
    artifact = dict(
        features=list(COLUMNS),
        fit_split=report["split"],
        queries=report["queries"],
        query_sha256=report["query_sha256"],
        sha256=report["sha256"],
        examples=len(y),
        positives=sum(y),
        trees=trees,
    )
    np.testing.assert_allclose(
        Ensemble(artifact).predict(x[:2048]), model.decision_function(x[:2048]), atol=1e-10
    )
    MODEL.write_text(json.dumps(artifact, allow_nan=False) + chr(10))
    load_model.cache_clear()


def export(model):
    trees = []
    for estimator in model.estimators_[:, 0]:
        tree = estimator.tree_
        trees.append(
            [
                [int(f), float(t), int(left), int(right)]
                if left >= 0
                else [float(v.item() * model.learning_rate)]
                for f, t, left, right, v in zip(
                    tree.feature,
                    tree.threshold,
                    tree.children_left,
                    tree.children_right,
                    tree.value,
                    strict=True,
                )
            ]
        )
    return trees


def audit(rows, truth):
    hits = [r.asin for r in rows if r.asin in truth]
    return [float(bool(hits)), len(hits) / len(truth), metrics(hits, truth)[0]]


def compare():
    weights, model = load_weights(), load_model()
    raw = {"pairwise": [], "boosted": []}
    coverage = []

    def score(a, rows, truth, neighbors):
        coverage.append(audit(rows, truth))
        for name, order in [
            ("pairwise", pairwise(rows, neighbors, weights)),
            ("boosted", rerank(a, rows, neighbors, model)),
        ]:
            raw[name].append(metrics([r.asin for r in order], truth))

    report = run(2000, "test", score)
    if report["sha256"] != json.loads(MODEL.read_text())["sha256"]:
        raise ValueError("Training and evaluation inputs differ")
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
            ["hit_rate", "recall", "oracle_ndcg@10"],
            np.mean(coverage, axis=0).tolist(),
            strict=True,
        )
    )
    report["boosted_minus_pairwise_ndcg_ci95"] = ci(
        np.subtract(raw["boosted"], raw["pairwise"])[:, 0]
    )
    Path("benchmarks/boosted-test.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + chr(10)
    )
    print(report["results"]["boosted"], report["pool"], report["boosted_minus_pairwise_ndcg_ci95"])


if __name__ == "__main__":
    train()
    compare()
