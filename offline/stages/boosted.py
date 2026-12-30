"""Shared features for the experimental tree ranker."""

import json
from dataclasses import replace
from functools import lru_cache
from math import isfinite, log1p
from pathlib import Path

import numpy as np

from core.learned import FEATURES, features

COLUMNS = (*FEATURES, "log_anchor_degree", "normalized_aa")


def inputs(row, degree, anchor_degree):
    aa = row.evidence.get("adamic_adar", 0)
    return (
        *features(row, degree),
        log1p(anchor_degree),
        aa / max(1, degree * anchor_degree) ** 0.5,
    )


MODEL = Path(__file__).resolve().parents[2] / "benchmarks/boosted.json"


class Ensemble:
    """Pack depth-three trees into flat arrays for batched scoring."""

    def __init__(self, data):
        if not isinstance(data, dict) or data.get("features") != list(COLUMNS):
            raise ValueError("Ranker feature mismatch")
        trees = data["trees"]
        if not isinstance(trees, list) or not 1 <= len(trees) <= 256:
            raise ValueError("Invalid ensemble")
        size = 15 * len(trees)
        self.roots = np.arange(0, size, 15)
        self.feature = np.zeros(size, dtype=np.int32)
        self.value = np.zeros(size)
        self.left = np.arange(size)
        self.right = np.arange(size)
        for root, tree in zip(self.roots, trees, strict=True):
            if not isinstance(tree, list) or not 1 <= len(tree) <= 15:
                raise ValueError("Invalid tree")
            pending = [(0, 0)]
            seen = set()
            while pending:
                i, depth = pending.pop()
                if type(i) is not int or i in seen or not 0 <= i < len(tree) or depth > 3:
                    raise ValueError("Invalid tree structure")
                seen.add(i)
                node = tree[i]
                if not isinstance(node, list) or len(node) not in (1, 4):
                    raise ValueError("Invalid node")
                value = node[0] if len(node) == 1 else node[1]
                if type(value) not in (int, float) or not isfinite(value):
                    raise ValueError("Invalid node value")
                self.value[root + i] = value
                if len(node) == 4:
                    feature, _, left, right = node
                    if type(feature) is not int or not 0 <= feature < len(COLUMNS):
                        raise ValueError("Invalid feature")
                    if type(left) is not int or type(right) is not int:
                        raise ValueError("Invalid branch")
                    self.feature[root + i] = feature
                    self.left[root + i], self.right[root + i] = root + left, root + right
                    pending.extend([(left, depth + 1), (right, depth + 1)])
            if len(seen) != len(tree):
                raise ValueError("Unreachable node")

    def predict(self, x):
        # sklearn casts inputs to float32 before comparing to double thresholds.
        x = np.asarray(x, dtype=np.float32)
        rows = np.arange(len(x))[:, None]
        nodes = self.roots
        for _ in range(3):
            go_left = x[rows, self.feature[nodes]] <= self.value[nodes]
            nodes = np.where(go_left, self.left[nodes], self.right[nodes])
        return self.value[nodes].sum(axis=1)


@lru_cache(maxsize=1)
def load_model(path=MODEL):
    return Ensemble(json.loads(path.read_text(encoding="utf8")))


def rerank(anchor, rows, neighbors, model):
    if not any("two_hop_rank" in r.evidence for r in rows):
        return rows
    degree = neighbors.degree(anchor)
    scores = model.predict([inputs(r, neighbors.degree(r.asin), degree) for r in rows])
    result = [
        replace(
            row,
            score=float(score),
            evidence={**row.evidence, "base_score": row.score, "boosted_score": float(score)},
        )
        for row, score in zip(rows, scores, strict=True)
    ]
    return sorted(result, key=lambda r: (-r.score, r.asin))
