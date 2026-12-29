import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from sklearn.ensemble import GradientBoostingClassifier

from core.recommendations import rank
from offline.stages.boost_ranker import audit, export
from offline.stages.boosted import COLUMNS, Ensemble


def test_export_matches_reference():
    x = np.random.default_rng(5).normal(size=(400, len(COLUMNS)))
    y = x[:, 0] + x[:, 3] ** 2 > 1
    model = GradientBoostingClassifier(init="zero", random_state=42, n_estimators=15, max_depth=3)
    model.fit(x[:300], y[:300])
    actual = Ensemble(dict(features=list(COLUMNS), trees=export(model))).predict(x)
    np.testing.assert_allclose(actual, model.decision_function(x), atol=1e-12)


def test_pool_ceiling_counts_missed_truth():
    rows = rank({"a": 1, "b": 0.5}, {}, {})
    assert audit(rows, {"c"}) == [0, 0, 0]
    assert audit(rows, {"b", "c"}) == pytest.approx([1, 0.5, 1 / (1 + 1 / np.log2(3))])


def test_unseen_recomputes_ranks_and_graph_fallback():
    from offline.stages.benchmark_novel import unseen

    rows = rank({"a": 1, "b": 0.5}, {"a": 1}, {})
    novel = unseen(rows, {"a"})
    assert novel == rank({"b": 0.5}, {}, {})
    assert unseen(rows, {"a", "b"}) == []


def test_popularity_partition_and_ties():
    from types import SimpleNamespace

    from offline.stages.benchmark_novel import popularity

    graph = SimpleNamespace(
        offsets=np.array([0, 1, 3, 4, 6]),
        ids=np.array([b"a", b"b", b"c", b"d"]),
        spaces=np.array([b"2", b"2", b"1", b"2"]),
    )
    assert popularity(graph) == {b"1": ["c"], b"2": ["b", "d", "a"]}
