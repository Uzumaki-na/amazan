import polars as pl
import pytest

from offline.stages.bought_together_edges import edges_split_for_file
from offline.stages.validation_split import partition


def test_refinement_preserves_train_and_all_pairs(tmp_path):
    reviews = pl.DataFrame(
        [(str(i), a) for i in range(30) for a in ("a", "b", f"x{i}")],
        schema=["user_id", "parent_asin"],
        orient="row",
    )
    path = tmp_path / "Electronics.parquet"
    reviews.write_parquet(path)
    old, _ = edges_split_for_file(path)
    new = partition(reviews, old, "1044")
    assert set(new["split"]) == {"train", "validation", "test"}
    assert new.drop("split").unique().height == old.height
    assert new.filter(pl.col("split") == "train").equals(old.filter(pl.col("split") == "train"))
    with pytest.raises(ValueError, match="drift"):
        partition(reviews, old.head(5), "1044")
