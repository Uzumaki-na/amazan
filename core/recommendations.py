"""Shared retrieval policy. Scores are ranking signals, never probabilities."""

from dataclasses import dataclass
from math import fsum

POOL = 100
GRAPH_WEIGHT = 0.35


def cosine(a, b):
    """Named vectors returned by the cosine index are unit length."""
    if not a or not b:
        return None
    return max(-1.0, min(1.0, fsum(x * y for x, y in zip(a, b, strict=True))))


def comparable(left, right):
    space = left.get("graph_space")
    return bool(space and space == right.get("graph_space"))


@dataclass(frozen=True)
class Ranking:
    asin: str
    score: float
    evidence: dict[str, float]


def rank(text: dict[str, float], graph: dict[str, float], two_hop: dict[str, float]):
    """Fuse comparable graph scores and text, then merge with two-hop evidence.

    A candidate outside the model partition has no graph contribution.
    When no learned graph signal exists, keep the original dense scale.
    """
    alpha = GRAPH_WEIGHT if graph else 0.0
    dense = {a: (1 - alpha) * v + alpha * graph.get(a, 0.0) for a, v in text.items()}
    ordered = sorted(text, key=lambda a: (-dense[a], a))
    neighbors = sorted(two_hop.keys() & text.keys(), key=lambda a: (-two_hop[a], a))
    positions = {a: i for i, a in enumerate(neighbors, 1)}
    rows = []
    for i, a in enumerate(ordered, 1):
        signals = {"text": text[a], "dense_fused": dense[a], "dense_rank": i}
        if a in graph:
            signals["graph"] = graph[a]
        score = dense[a]
        if positions:
            # Weighted reciprocal rank fusion. Preserve the stronger two-hop head.
            score = 1 / (10 + i)
            if a in positions:
                signals.update(adamic_adar=two_hop[a], two_hop_rank=positions[a])
                score += 2 / (10 + positions[a])
        rows.append(Ranking(a, score, signals))
    return sorted(rows, key=lambda r: (-r.score, r.asin))
