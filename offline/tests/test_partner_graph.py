import numpy as np
import polars as pl
import pytest

from core.neighbors import Neighbors
from offline.stages.bought_together_edges import edges_split_for_file
from offline.stages.neighbors import build
from offline.stages.partner_graph import align_weights, contributions, load_catalog, vectors


def test_each_reviewer_contributes_unit_mass_per_anchor():
    data = pl.DataFrame(
        {
            "user_id": ["u"] * 4 + ["v", "v", "single"],
            "parent_asin": ["a", "b", "b", "c", "a", "b", "c"],
        }
    )
    edges = contributions(data, split="full")
    assert edges.columns == ["src", "dst", "mass"]
    assert edges.rows() == [
        ("a", "b", 1.5),
        ("a", "c", 0.5),
        ("b", "a", 1.5),
        ("b", "c", 0.5),
        ("c", "a", 0.5),
        ("c", "b", 0.5),
    ]
    with pytest.raises(ValueError):
        contributions(data, split="test")


def test_train_uses_existing_split_without_heldout_reviewers(tmp_path):
    data = pl.DataFrame(
        [(str(i), a) for i in range(50) for a in ("a", "b", f"x{i}")],
        schema=["user_id", "parent_asin"],
        orient="row",
    )
    raw = tmp_path / "Electronics.parquet"
    data.write_parquet(raw)
    edges, _ = edges_split_for_file(raw)
    path = tmp_path / "graph.npz"
    build(edges, path, "train")
    graph = Neighbors(path, split="train")
    train = contributions(data, split="train")
    index, offsets, cols, weights = align_weights(graph, "1044", train)
    assert weights.sum() == pytest.approx(40 * 3)
    assert np.array_equal(index, np.arange(len(graph.ids)))
    assert np.array_equal(offsets, graph.offsets)
    assert np.array_equal(cols, graph.edges)
    assert not train.equals(contributions(data, split="full"))
    with pytest.raises(ValueError, match="mismatch"):
        align_weights(graph, "1044", contributions(data, split="full"))
    corrupt = train.with_columns(
        pl.when(pl.col("src") == "a").then(pl.lit("z")).otherwise(pl.col("src")).alias("src")
    )
    with pytest.raises(ValueError, match="mismatch"):
        align_weights(graph, "1044", corrupt)


def test_metadata_aligned_by_id_with_missing_values(tmp_path):
    path = tmp_path / "catalog.parquet"
    pl.DataFrame(
        {
            "asin": ["b", "a", "x"],
            "category_id": ["5", "5", "7"],
            "store": ["Acme", None, "Other"],
            "price_normalized": [2.0, None, 20.0],
        }
    ).write_parquet(path)
    data = load_catalog(path, np.array([b"a", b"b"]))
    assert data["store"][0] == 0 and data["store"][1] > 0
    assert data["price"].tolist() == [0.0, 2.0]
    assert data["category"][0] == data["category"][1]
    with pytest.raises(ValueError):
        load_catalog(path, np.array([b"unknown"]))


def test_vector_loader_validates_missing_duplicates_and_corrupt_rows(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "v.parquet"
    ids = np.array([b"a", b"b"])
    vec = np.array([1.0, 0], np.float16).tobytes()

    def save(keys, values):
        pl.DataFrame({"asin": keys, "embedding": values}).write_parquet(path)

    save(["b", "other", "a"], [vec, vec, None])
    assert vectors(path, ids, 2, allow_null=True).tolist() == [[0, 0], [1, 0]]
    with pytest.raises(ValueError):
        vectors(path, ids, 2)
    for keys, values in [
        (["b", "b"], [vec, vec]),
        (["b"], [vec]),
        (["a", "b"], [vec, b"x"]),
        (["a", "b"], [vec, np.array([np.nan, 1], np.float16).tobytes()]),
    ]:
        save(keys, values)
        with pytest.raises(ValueError):
            vectors(path, ids, 2)
