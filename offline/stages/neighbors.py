"""Build deterministic, non-pickled adjacency for serving or offline evaluation."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path(__file__).resolve().parents[2] / "Data(amazan)"
EDGES = DATA / "graph/bought-together-edges.parquet"


def graph_spaces(edges):
    endpoints = pl.concat(
        [
            edges.select(
                pl.col(c).alias("asin"), pl.col("category_id").cast(pl.String).alias("graph_space")
            )
            for c in ("asin_a", "asin_b")
        ]
    ).unique()
    if endpoints["asin"].n_unique() != endpoints.height:
        raise ValueError("Multiple GraphSAGE spaces for one product")
    return endpoints


def build(edges, path, split):
    if split not in ("train", "observed", "full"):
        raise ValueError(split)
    if split == "train":
        edges = edges.filter(pl.col("split") == "train")
    elif split == "observed":
        edges = edges.filter(pl.col("split").is_in(["train", "validation"]))
    spaces = graph_spaces(edges).sort("asin")["graph_space"].to_numpy().astype("S")
    pairs = edges.select("asin_a", "asin_b")
    if pairs.filter(pl.col("asin_a") >= pl.col("asin_b")).height or pairs.is_duplicated().any():
        raise ValueError("Expected unique canonical pairs")
    directed = pl.concat(
        [pairs, pairs.select(pl.col("asin_b").alias("asin_a"), pl.col("asin_a").alias("asin_b"))]
    ).sort("asin_a", "asin_b")
    counts = directed.group_by("asin_a", maintain_order=True).len()
    ids = np.asarray(counts["asin_a"].to_list(), dtype="S")
    offsets = np.r_[0, counts["len"].to_numpy().astype(np.int64).cumsum()]
    mapping = counts.select(pl.col("asin_a").alias("asin_b")).with_row_index("id")
    targets = directed.join(mapping, on="asin_b", maintain_order="left")["id"].to_numpy()
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, version=2, spaces=spaces, split=split, ids=ids, offsets=offsets, edges=targets)
    tmp.replace(path)
    print(split, len(ids), "products", len(targets) // 2, "edges")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "full"], required=True)
    split = parser.parse_args().split
    build(pl.read_parquet(EDGES), DATA / f"graph/neighbors-{split}.npz", split)
