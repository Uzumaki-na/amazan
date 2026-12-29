import polars as pl
import pytest

from core.neighbors import Neighbors
from offline.stages.bought_together_edges import edges_split_for_file
from offline.stages.neighbors import build
from offline.stages.partner_graph import align_weights, contributions
from offline.stages.validation_split import partition


def test_history_excludes_test_reviewers_and_their_weight(tmp_path):
    data = pl.DataFrame(
        [(str(i), a) for i in range(50) for a in ("a", "b", f"x{i}")],
        schema=["user_id", "parent_asin"],
        orient="row",
    )
    raw = tmp_path / "Electronics.parquet"
    data.write_parquet(raw)
    edges, _ = edges_split_for_file(raw)
    split = partition(data, edges, "1044")
    for mode in ("train", "observed"):
        build(split, tmp_path / f"{mode}.npz", mode)
    observed = Neighbors(tmp_path / "observed.npz", split="observed")
    _, _, _, weights = align_weights(observed, "1044", contributions(data, split="observed"))
    assert weights.sum() == pytest.approx(45 * 3)
    assert observed.degree("a") == 46
    for a, b in split.filter(pl.col("split") == "test").select("asin_a", "asin_b").iter_rows():
        assert b not in observed.direct(a)


def test_oracle_and_observed_filter():
    pytest.importorskip("torch")
    from offline.stages.benchmark_history import score

    class Graph:
        def __init__(self, known):
            self.known = known

        def direct(self, a):
            return self.known

        def degree(self, a):
            return len(self.known)

    args = (["a"], {"a": {"c"}}, Graph(set()), Graph({"b"}), [["b", "c"]])
    results = score(*args, [["d", "c"]])["results"]
    assert results["filter_only"]["ndcg@10"] == results["oracle_at_100"]["ndcg@10"] == 1
    assert results["refreshed"]["ndcg@10"] < 1
    with pytest.raises(ValueError, match="leakage"):
        score(*args, [["b", "c"]])
