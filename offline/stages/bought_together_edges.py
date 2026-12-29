"""Story 2.3 — Bought-together edges & eval split (DVC stage).

Reads the 19 McAuley review parquets (verified-purchase (user_id, parent_asin)
rows, already filtered to corpus during acquisition), and turns them into
co-purchase edges: every pair of products the same verified user bought.

Reality (2026-08-02):
- `bought_together` is 0% populated in the 2023 meta, so co-purchase edges
  come from review co-occurrence: same user verified-purchased both products.
- Each review file IS one McAuley top-level category. 378,370 unique products
  appear in EXACTLY ONE file (0 cross-file overlap), so every edge belongs to
  one category unambiguously.
- Category mapping is by review FILENAME -> depth-1 taxonomy id via a
  normalization rule ("&" -> "and", strip non-alphanumerics). NOT by product
  fine-cid roll-up: e.g. Patio_Lawn_and_Garden's products roll up to Tools
  (1212) at 40.9% but the file is Patio (1312). Name mapping resolves all 19
  files with no collisions.
- Edge generation: dedup (user, product), keep users with >=2 products,
  self-join on user -> C(n,2) pairs, canonicalize asin_a < asin_b, dedup.
  Home_and_Kitchen worst case: 1.5M self-join rows -> 468k edges. Vectorized,
  no Python pair loops.
- Split: USER-HELD-OUT per-category seeded 80/20 (train_users / test_users).
  Review parquets contain no timestamps, so holding out users eliminates
  per-user C(n,2) complete-clique leakage where random edge splits leave
  common neighbors from the same user's basket in the train graph. Any test
  edge that also appears in train (co-purchased by another user) is removed
  via anti-join so train and test edge sets remain strictly disjoint.

Output: Data(amazan)/graph/bought-together-edges.parquet
  columns: asin_a, asin_b, category_id (top-level id, string), split
  (train|test). schema.json records rows, edges, per-category counts,
  min/mean/max edges per category (AC requirement).
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data(amazan)"
REVIEWS_DIR = DATA / "mcauley" / "reviews"
TAXONOMY = DATA / "taxonomy" / "category_labels.parquet"
OUT_DIR = DATA / "graph"
EDGES_PATH = OUT_DIR / "bought-together-edges.parquet"
SCHEMA_PATH = OUT_DIR / "bought-together.schema.json"
SPLIT_SEED = 42
TRAIN_FRAC = 0.8

TOPO_IDS = {
    "Appliances": "1331",
    "Arts_Crafts_and_Sewing": "1000",
    "Automotive": "1023",
    "Baby_Products": "1054",
    "Beauty_and_Personal_Care": "1082",
    "Cell_Phones_and_Accessories": "1112",
    "Clothing_Shoes_and_Jewelry": "1071",
    "Electronics": "1044",
    "Gift_Cards": "1192",
    "Health_and_Household": "1017",
    "Home_and_Kitchen": "1020",
    "Industrial_and_Scientific": "1215",
    "Office_Products": "1121",
    "Patio_Lawn_and_Garden": "1312",
    "Pet_Supplies": "1288",
    "Sports_and_Outdoors": "1321",
    "Tools_and_Home_Improvement": "1212",
    "Toys_and_Games": "1163",
    "Video_Games": "1140",
}


def _topo_id_for_file(stem: str) -> str:
    """Map a review filename (McAuley top-level) to its taxonomy depth-1 id.
    Verified: all 19 resolve, no collisions after normalization."""
    if stem in TOPO_IDS:
        return TOPO_IDS[stem]

    # Fallback: match against taxonomy depth-1 names via same normalization.
    def norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.replace("&", " and ").lower())

    t1 = (
        pl.read_parquet(TAXONOMY)
        .filter(pl.col("depth") == 1)
        .select(["category_id", "category_name"])
    )
    for r in t1.iter_rows(named=True):
        if norm(r["category_name"]) == norm(stem):
            return r["category_id"]
    raise KeyError(f"no depth-1 taxonomy match for review file {stem}")


def _edges_from_pairs(pairs: pl.DataFrame, cat_id: str) -> pl.DataFrame:
    """(user_id, parent_asin) for multi-item users -> canonical deduped edges."""
    if pairs.height == 0:
        return pl.DataFrame(
            schema={"asin_a": pl.String, "asin_b": pl.String, "category_id": pl.String}
        )
    p = pairs.rename({"parent_asin": "a"})
    joined = p.join(p, on="user_id", how="inner", suffix="_b")
    # C(n,2): keep a < a_b -> canonical undirected edge; self rows excluded.
    return (
        joined.filter(pl.col("a") < pl.col("a_b"))
        .select(
            pl.col("a").alias("asin_a"),
            pl.col("a_b").alias("asin_b"),
            pl.lit(cat_id).alias("category_id"),
        )
        .unique()
    )


def edges_for_file(path: Path) -> pl.DataFrame | None:
    """(user, product) rows -> (asin_a, asin_b) co-purchase pairs, deduped."""
    stem = path.stem
    df = pl.read_parquet(path, columns=["user_id", "parent_asin"]).unique()
    counts = df.group_by("user_id").agg(pl.col("parent_asin").count().alias("n"))
    multi = counts.filter(pl.col("n") >= 2)
    if multi.height == 0:
        return None
    pairs = df.filter(pl.col("user_id").is_in(multi["user_id"]))
    edges = _edges_from_pairs(pairs, _topo_id_for_file(stem))
    return edges if edges.height > 0 else None


def edges_split_for_file(
    path: Path, *, train_frac: float = TRAIN_FRAC, seed: int = SPLIT_SEED
) -> tuple[pl.DataFrame | None, dict[str, int]]:
    """Build strictly disjoint train/test edges using a user-held-out 80/20 split."""
    stem = path.stem
    cat_id = _topo_id_for_file(stem)
    df = pl.read_parquet(path, columns=["user_id", "parent_asin"]).unique()
    counts = df.group_by("user_id").agg(pl.col("parent_asin").count().alias("n"))
    multi_users = counts.filter(pl.col("n") >= 2).sort("user_id")
    n_users = multi_users.height
    if n_users == 0:
        return None, {"train_users": 0, "test_users": 0, "test_overlap_dropped": 0}

    shuffled = multi_users.select("user_id").sample(fraction=1.0, shuffle=True, seed=seed)
    n_train = max(1, int(round(n_users * train_frac)))
    if n_users >= 2 and n_train >= n_users:
        n_train = n_users - 1
    train_users = shuffled.head(n_train)["user_id"]
    test_users = shuffled.tail(n_users - n_train)["user_id"]

    train_pairs = df.filter(pl.col("user_id").is_in(train_users.implode()))
    test_pairs = df.filter(pl.col("user_id").is_in(test_users.implode()))

    train_edges = _edges_from_pairs(train_pairs, cat_id)
    raw_test_edges = _edges_from_pairs(test_pairs, cat_id)
    # Remove any test edge that also occurred in a training user's basket
    test_edges = (
        raw_test_edges.join(train_edges, on=["asin_a", "asin_b", "category_id"], how="anti")
        if raw_test_edges.height > 0 and train_edges.height > 0
        else raw_test_edges
    )
    dropped = raw_test_edges.height - test_edges.height

    combined = train_edges.with_columns(pl.lit("train").alias("split")).vstack(
        test_edges.with_columns(pl.lit("test").alias("split"))
    )
    stats = {
        "train_users": int(n_train),
        "test_users": int(n_users - n_train),
        "test_overlap_dropped": int(dropped),
    }
    return combined if combined.height > 0 else None, stats


def main() -> int:
    files = sorted(REVIEWS_DIR.glob("*.parquet"))
    print(f"  {len(files)} review files -> co-purchase edges (user-held-out 80/20)", flush=True)
    per_cat: dict[str, int] = {}
    total_train_users = 0
    total_test_users = 0
    total_overlap_dropped = 0
    frames = []
    for path in files:
        t0 = time.time()
        split_df, ustats = edges_split_for_file(path)
        if split_df is None or split_df.height == 0:
            print(f"  {path.stem:28s} 0 edges", flush=True)
            continue
        n = split_df.height
        n_tr = split_df.filter(pl.col("split") == "train").height
        n_te = n - n_tr
        per_cat[path.stem] = n
        total_train_users += ustats["train_users"]
        total_test_users += ustats["test_users"]
        total_overlap_dropped += ustats["test_overlap_dropped"]
        frames.append(split_df)
        print(
            f"  {path.stem:28s} {n:>10,} edges "
            f"(tr={n_tr:,} te={n_te:,} overlap_drop={ustats['test_overlap_dropped']:,}) "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )
    if not frames:
        raise RuntimeError("no edges produced from any review file")
    result = pl.concat(frames).sort(["category_id", "asin_a", "asin_b"])
    result = result.select(["asin_a", "asin_b", "category_id", "split"])

    OUT_DIR.mkdir(exist_ok=True)
    result.write_parquet(EDGES_PATH)
    counts = pl.Series(sorted(per_cat.values()), dtype=pl.Int64)
    schema = {
        "file": "bought-together-edges.parquet",
        "columns": ["asin_a", "asin_b", "category_id", "split"],
        "rows": result.height,
        "categories": len(per_cat),
        "edges_per_category": {
            "min": int(counts.min()),
            "mean": int(counts.mean()),
            "max": int(counts.max()),
        },
        "train_rows": int(result.filter(pl.col("split") == "train").height),
        "test_rows": int(result.filter(pl.col("split") == "test").height),
        "split": {
            "method": "user_held_out",
            "seed": SPLIT_SEED,
            "train_frac": TRAIN_FRAC,
            "train_users": total_train_users,
            "test_users": total_test_users,
            "test_overlap_dropped": total_overlap_dropped,
        },
    }
    SCHEMA_PATH.write_text(json.dumps(schema, indent=2))

    train = schema["train_rows"]
    test = schema["test_rows"]
    print(f"\n  edges written: {EDGES_PATH} ({result.height:,} rows, {len(per_cat)} categories)")
    print(
        f"  per-category edges: min={schema['edges_per_category']['min']:,} "
        f"mean={schema['edges_per_category']['mean']:,} max={schema['edges_per_category']['max']:,}"
    )
    print(
        f"  split: train={train:,} ({train / (train + test):.1%}) test={test:,} "
        f"({test / (train + test):.1%})  seed={SPLIT_SEED}"
    )
    print(
        f"SUMMARY: {result.height:,} edges across {len(per_cat)} categories, deduped, split 80/20"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
