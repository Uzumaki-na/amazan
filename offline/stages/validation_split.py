"""Refine the existing held-out users into validation and test within each category.

Training and serving edge sets must remain identical to the original artifacts.
A pair observed on both sides is assigned only to validation.
"""

import polars as pl

from offline.stages.bought_together_edges import (
    EDGES_PATH,
    REVIEWS_DIR,
    SPLIT_SEED,
    TRAIN_FRAC,
    _edges_from_pairs,
    _topo_id_for_file,
)

OUTPUT = EDGES_PATH.with_name("edges-v2.parquet")
PAIR = ["asin_a", "asin_b"]


def reviewer_split(reviews):
    """Recreate the category's seeded user split before projecting any pairs."""
    data = reviews.select("user_id", "parent_asin").unique()
    users = (
        data.group_by("user_id")
        .len()
        .filter(pl.col("len") >= 2)
        .sort("user_id")
        .select("user_id")
        .sample(fraction=1.0, shuffle=True, seed=SPLIT_SEED)
    )
    n = len(users)
    n_train = min(max(1, round(TRAIN_FRAC * n)), max(1, n - 1))
    return data, users.head(n_train), users.tail(n - n_train)


def partition(reviews, original, cat):
    data, training, held_users = reviewer_split(reviews)
    train = original.filter(pl.col("split") == "train")
    held = original.filter(pl.col("split") == "test")

    def pairs(group):
        return _edges_from_pairs(data.join(group, on="user_id", how="semi"), cat)

    regenerated = pairs(training)
    if len(regenerated) != len(train) or regenerated.join(train, on=PAIR, how="anti").height:
        raise ValueError(f"Training split drift in {cat}. Rebuild base edges first.")
    mid = len(held_users) // 2
    val = pairs(held_users.head(mid)).join(train, on=PAIR, how="anti")
    test = (
        pairs(held_users.slice(mid)).join(train, on=PAIR, how="anti").join(val, on=PAIR, how="anti")
    )
    combined = pl.concat([val, test])
    if len(combined) != len(held) or combined.join(held, on=PAIR, how="anti").height:
        raise ValueError(f"Held-out split drift in {cat}")
    return pl.concat(
        [
            train,
            val.with_columns(pl.lit("validation").alias("split")),
            test.with_columns(pl.lit("test").alias("split")),
        ]
    )


def main():
    original = pl.read_parquet(EDGES_PATH)
    frames = []
    for path in sorted(REVIEWS_DIR.glob("*.parquet")):
        cat = _topo_id_for_file(path.stem)
        existing = original.filter(pl.col("category_id") == cat)
        reviews = pl.read_parquet(path, columns=["user_id", "parent_asin"])
        frames.append(partition(reviews, existing, cat))
    result = pl.concat(frames).sort("category_id", *PAIR)
    if len(result) != len(original):
        raise ValueError("Incomplete review files")
    print(result.group_by("split").len().to_dicts())
    tmp = OUTPUT.with_suffix(".tmp.parquet")
    result.write_parquet(tmp)
    tmp.replace(OUTPUT)


if __name__ == "__main__":
    main()
