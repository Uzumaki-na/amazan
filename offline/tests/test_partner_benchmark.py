import numpy as np
import polars as pl
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("torch")

from offline.stages.benchmark_partners import cohorts, exact_dense  # noqa: E402


def test_tiled_search_matches_full_matrix_and_excludes_anchor(tmp_path):
    path = tmp_path / "text.parquet"
    values = np.random.default_rng(222).normal(size=(17, 8)).astype(np.float16)
    ids = [str(i) for i in range(len(values))]
    pl.DataFrame({"asin": ids, "embedding": [v.tobytes() for v in values]}).write_parquet(path)
    selected = [2, 7, 0, 16]
    anchors = [ids[i] for i in selected]
    actual = exact_dense(path, anchors, values[selected], device="cpu", limit=5, block=3, batch=3)
    expected = values[selected].astype(np.float32) @ values.astype(np.float32).T
    expected[np.arange(4), selected] = -np.inf
    for i, a in enumerate(anchors):
        assert list(actual[a]) == [ids[j] for j in np.argsort(-expected[i])[:5]]
        assert list(actual[a].values()) == pytest.approx(np.sort(expected[i])[::-1][:5], abs=1e-5)


def test_cohorts_are_repeatable_and_disjoint():
    truth = {str(i): {str(i + 1)} for i in range(500)}
    first = cohorts(truth, reference=12, replication=100)
    assert first == cohorts(truth, reference=12, replication=100)
    assert len(set(first["reference"]) | set(first["replication"])) == 112
