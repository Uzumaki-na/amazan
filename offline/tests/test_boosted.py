import pytest

from core.recommendations import rank
from offline.stages.boosted import COLUMNS, Ensemble, load_model, rerank


@pytest.mark.parametrize(
    "tree",
    [
        [[0, 0, 0, 1], [0]],
        [[0, 0, 1, 5], [0]],
        [[len(COLUMNS), 0, 1, 2], [0], [1]],
        [[float("nan")]],
        [[0], [1]],
        [[0, 0, 1, 2], [0], [0, 0, 3, 4], [1], [0, 0, 5, 6], [1], [0, 0, 7, 8], [1], [2]],
    ],
)
def test_invalid_tree(tree):
    with pytest.raises(ValueError):
        Ensemble(dict(features=list(COLUMNS), trees=[tree]))


def test_threshold_and_early_leaf():
    model = Ensemble(dict(features=list(COLUMNS), trees=[[[0, 0.25, 1, 2], [1], [-1]], [[2]]]))
    assert model.predict([[0.25], [0.26]]).tolist() == [3, 1]


def test_no_paths_preserves_original_order():
    rows = rank({"a": 0.9, "b": 0.5}, {}, {})
    assert rerank("c", rows, None, load_model()) is rows
