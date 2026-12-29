import hashlib

import numpy as np
import pytest

from offline.stages.partner_metrics import (
    ci,
    compare_policies,
    manifest,
    metrics,
    sample,
)


def test_metrics_include_unretrieved_partners_and_short_lists():
    assert metrics([], {"x"}) == [0] * 5
    assert metrics(["a", "b"], {"b", "c"}) == pytest.approx(
        [1 / (1 + np.log2(3)), 0.5, 0.5, 0.5, 0.5]
    )
    with pytest.raises(ValueError):
        metrics(["x", "x"], {"x"})
    with pytest.raises(ValueError):
        metrics(["x"], set())


def test_sample_preserves_reference_order_and_disjoint_replication():
    pool = ["z", "c", "m", "a", "k", "b", "n", "t"]
    baseline = sample(pool, 3)
    assert baseline == sorted(np.random.RandomState(42).choice(pool, 3, replace=False).tolist())
    extra = sample(pool, 4, seed=20261229, excluded=baseline)
    assert set(extra).isdisjoint(baseline)
    assert extra == sample(pool, 4, seed=20261229, excluded=baseline)
    with pytest.raises(ValueError):
        sample(pool, 6, excluded=baseline)
    with pytest.raises(ValueError):
        sample(["b", "b"], 2)


def test_manifest_uses_portable_utf8_bytes(tmp_path):
    path = tmp_path / "samples" / "test.txt"
    assert manifest(path, ["a", "b"]) == hashlib.sha256(b"a\nb").hexdigest()
    assert path.read_bytes() == b"a\nb"
    with pytest.raises(ValueError):
        manifest(path, ["a", "b\nc"])
    with pytest.raises(ValueError):
        manifest(path, ["a", "a"])


def test_comparison_reports_degree_slices_and_paired_uncertainty():
    new = np.ones((8, 5))
    old = new * 0.75
    results = compare_policies({"new": new, "old": old}, [0, 1, 5, 6, 30, 31, 32, 0], "new")
    assert results["results"]["new"]["ndcg@10"] == 1
    assert results["ndcg_delta"]["old"]["ci95"] == [0.25, 0.25]
    assert results["ndcg_delta"]["old"]["mean"] == 0.25
    slices = results["degree_slices"]
    assert {k: v["queries"] for k, v in slices.items()} == {"0": 2, "1-5": 2, "6-30": 2, "31+": 2}
    assert slices["0"]["old"]["recall@10"] == 0.75
    assert ci(np.array([1.0])) == [1.0, 1.0]
    with pytest.raises(ValueError):
        compare_policies({"new": new, "old": old[:-1]}, [1] * 8, "new")
    new[1, 2] = np.nan
    with pytest.raises(ValueError):
        compare_policies({"new": new}, [1] * 8, "new")
