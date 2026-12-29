"""Align aggregate reviewer contributions and catalog features to a graph snapshot."""

import numpy as np
import polars as pl

from offline.stages.validation_split import reviewer_split


def contributions(reviews, *, split):
    """Each reviewer spreads unit mass from each product over their other products."""
    if split not in ("train", "observed", "full"):
        raise ValueError("Unknown graph split")
    data, training, held = reviewer_split(reviews)
    if split == "observed":
        held = held.head(len(held) // 2)
    users = training if split == "train" else pl.concat([training, held])
    products = data.join(users, on="user_id", how="semi").rename({"parent_asin": "src"})
    return (
        products.with_columns(pl.len().over("user_id").alias("size"))
        .join(products.rename({"src": "dst"}), on="user_id")
        .filter(pl.col("src") != pl.col("dst"))
        .group_by("src", "dst")
        .agg((1 / (pl.col("size") - 1)).sum().cast(pl.Float32).alias("mass"))
        .sort("src", "dst")
    )


def align_weights(graph, space, pairs):
    """Check every directed pair against the corresponding CSR rows before using weights."""
    index = np.flatnonzero(graph.spaces == space.encode())
    lengths = graph.offsets[index + 1] - graph.offsets[index]
    offsets = np.r_[0, lengths.cumsum()]
    if not len(index) or offsets[-1] != len(pairs):
        raise ValueError(f"Graph size mismatch for {space}")
    slots = np.arange(len(pairs)) + np.repeat(graph.offsets[index] - offsets[:-1], lengths)
    targets = graph.edges[slots]
    local = graph.ids[index]
    if (
        not np.array_equal(np.asarray(pairs["src"].to_list(), dtype="S"), np.repeat(local, lengths))
        or not np.array_equal(np.asarray(pairs["dst"].to_list(), dtype="S"), graph.ids[targets])
        or not np.all(graph.spaces[targets] == space.encode())
    ):
        raise ValueError(f"Graph pair mismatch for {space}")
    mass = pairs["mass"].to_numpy()
    if not np.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError("Invalid reviewer weights")
    return index, offsets, np.searchsorted(index, targets), mass


def load_catalog(path, ids):
    """Zero is reserved for missing store, category or price."""
    data = pl.read_parquet(path, columns=["asin", "store", "category_id", "price_normalized"])
    selected = pl.DataFrame({"asin": ids.astype("U")}).join(
        data, on="asin", how="inner", maintain_order="left", validate="1:1"
    )
    if len(selected) != len(ids):
        raise ValueError("Incomplete partner catalog")

    def code(name):
        return selected[name].rank("dense").fill_null(0).to_numpy().astype(np.int32)

    price = selected["price_normalized"].fill_null(0).to_numpy().astype(np.float32)
    return {
        "store": code("store"),
        "category": code("category_id"),
        "price": np.where(np.isfinite(price) & (price > 0), price, 0),
    }


def vectors(path, ids, dim, *, allow_null=False):
    """Stream a sorted subset of binary float16 vectors. Missing images become zeros."""
    import pyarrow.parquet as pq

    if len(ids) == 0 or not (ids[:-1] < ids[1:]).all():
        raise ValueError("Expected sorted, distinct product IDs")
    output = np.empty((len(ids), dim), dtype=np.float16)
    seen = np.zeros(len(ids), dtype=bool)
    missing = bytes(2 * dim)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16384, columns=["asin", "embedding"]):
        keys = np.asarray(batch.column(0).to_pylist(), dtype="S")
        where = np.minimum(ids.searchsorted(keys), len(ids) - 1)
        selected = ids[where] == keys
        indices = where[selected]
        if not len(indices):
            continue
        if seen[indices].any() or len(np.unique(indices)) != len(indices):
            raise ValueError(f"Duplicate product vectors in {path.name}")
        values = batch.column(1).filter(selected).to_pylist()
        if allow_null:
            values = [v if v is not None else missing for v in values]
        if any(v is None or len(v) != 2 * dim for v in values):
            raise ValueError(f"Invalid vector width or missing value in {path.name}")
        vec = np.frombuffer(b"".join(values), dtype=np.float16).reshape(-1, dim)
        if not np.isfinite(vec).all():
            raise ValueError(f"Non-finite vector in {path.name}")
        output[indices] = vec
        seen[indices] = True
    if not seen.all():
        raise ValueError(f"Incomplete vector table in {path.name}")
    return output
