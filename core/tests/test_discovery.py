from itertools import combinations
from random import Random

from core.discovery import bundle, diversify
from core.ports.ann import ScoredCandidate


def test_bundle_matches_exhaustive_optimum():
    rng = Random(42)
    for _ in range(100):
        pool = [
            ScoredCandidate(
                str(i),
                1.0,
                {"category_id": rng.randrange(5), "price_normalized": rng.randrange(1, 30)},
            )
            for i in range(9)
        ]
        budget = rng.randrange(1, 80) * 100
        spent, items = bundle(pool, budget, 4, 0)
        valid = []
        for size in range(5):
            for indices in combinations(range(len(pool)), size):
                cats = {pool[i].payload["category_id"] for i in indices}
                cost = sum(pool[i].payload["price_normalized"] * 100 for i in indices)
                if 0 not in cats and len(cats) == size and cost <= budget:
                    valid.append((-size, sum(indices), cost))
        assert (-len(items), sum(int(c.asin) for c, _ in items), spent) == min(valid)


def test_rounding_and_diversity():
    pool = [
        ScoredCandidate(str(i), 1.0, {"category_id": str(i // 2), "price_normalized": p})
        for i, p in enumerate([1.005, None, 0, float("nan")])
    ]
    assert bundle(pool, 100, 2, None) == (0, [])
    assert bundle(pool, 101, 2, None)[0] == 101
    assert diversify(pool, 1, 2) == [pool[0], pool[2]]
    assert diversify(pool, 0, 3) == pool[:3]


def test_model_contract_and_cold_start(tmp_path):
    import json

    import pytest

    from core.learned import FEATURES, load_weights, rerank
    from core.recommendations import rank

    weights = load_weights()
    rows = rank({"a": 0.2, "b": 0.8}, {}, {})
    assert rerank(rows, None, weights) == rows
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"features": FEATURES, "weights": [1]}))
    with pytest.raises(ValueError):
        load_weights(path)
