"""Linear pairwise ranking model with JSON weights and shared feature extraction."""

import json
from dataclasses import replace
from math import fsum, isfinite, log1p
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1] / "benchmarks/pairwise.json"
FEATURES = (
    "text",
    "graph",
    "has_graph",
    "log_aa",
    "has_aa",
    "reciprocal_aa",
    "reciprocal_dense",
    "log_degree",
    "degree_aa",
    "text_aa",
)


def features(row, degree):
    e = row.evidence
    aa = log1p(e.get("adamic_adar", 0))
    return (
        e["text"],
        e.get("graph", 0),
        float("graph" in e),
        aa,
        float(aa > 0),
        1 / (1 + e["two_hop_rank"]) if aa else 0,
        1 / (1 + e["dense_rank"]),
        log1p(degree),
        log1p(degree) * aa,
        e["text"] * aa,
    )


def load_weights(path=MODEL):
    data = json.loads(path.read_text(encoding="utf8"))
    if data["features"] != list(FEATURES):
        raise ValueError("Ranker feature mismatch")
    weights = data["weights"]
    if (
        not isinstance(weights, list)
        or len(weights) != len(FEATURES)
        or not all(isinstance(w, (int, float)) and isfinite(w) for w in weights)
    ):
        raise ValueError("Invalid ranker weights")
    return weights


def rerank(rows, neighbors, weights):
    if not any("two_hop_rank" in r.evidence for r in rows):
        return rows
    result = []
    for row in rows:
        x = features(row, neighbors.degree(row.asin))
        score = fsum(v * w for v, w in zip(x, weights, strict=True))
        result.append(
            replace(
                row,
                score=score,
                evidence={**row.evidence, "base_score": row.score, "learned_score": score},
            )
        )
    return sorted(result, key=lambda r: (-r.score, r.asin))
