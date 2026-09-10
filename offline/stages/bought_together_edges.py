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
- Split: per-category seeded 80/20 (train/test) -> deterministic across runs,
  so `dvc repro` is reproducible. Stratified per category by construction.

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


def edges_for_file(path: Path) -> pl.DataFrame | None:
    """(user, product) rows -> (asin_a, asin_b) co-purchase pairs, deduped."""
    stem = path.stem
    df = pl.read_parquet(path, columns=["user_id", "parent_asin"]).unique()
    counts = df.group_by("user_id").agg(pl.col("parent_asin").count().alias("n"))
    multi = counts.filter(pl.col("n") >= 2)
    if multi.height == 0:
        return None
    multi_users = multi["user_id"]
    pairs = df.filter(pl.col("user_id").is_in(multi_users)).rename({"parent_asin": "a"})
    joined = pairs.join(pairs, on="user_id", how="inner", suffix="_b")
    # C(n,2): keep a < a_b -> canonical undirected edge; self rows excluded.
    edges = (
        joined.filter(pl.col("a") < pl.col("a_b"))
        .select(
            pl.col("a").alias("asin_a"),
            pl.col("a_b").alias("asin_b"),
            pl.lit(_topo_id_for_file(stem)).alias("category_id"),
        )
        .unique()
    )
    return edges


def main() -> int:
    files = sorted(REVIEWS_DIR.glob("*.parquet"))
    print(f"  {len(files)} review files -> co-purchase edges", flush=True)
    per_cat: dict[str, int] = {}
    frames = []
    for path in files:
        t0 = time.time()
        edges = edges_for_file(path)
        if edges is None or edges.height == 0:
            print(f"  {path.stem:28s} 0 edges", flush=True)
            continue
        n = edges.height
        per_cat[path.stem] = n
        frames.append(edges)
        print(f"  {path.stem:28s} {n:>10,} edges  ({time.time() - t0:.1f}s)", flush=True)
    if not frames:
        raise RuntimeError("no edges produced from any review file")
    all_edges = pl.concat(frames)

    # Per-category seeded 80/20 split (deterministic for DVC reproducibility).
    split_frames = []
    for stem in sorted(per_cat):
        cat = _topo_id_for_file(stem)
        sub = all_edges.filter(pl.col("category_id") == cat)
        train = sub.sample(fraction=TRAIN_FRAC, shuffle=True, seed=SPLIT_SEED)
        test = sub.join(train, on=["asin_a", "asin_b", "category_id"], how="anti")
        split_frames.append(
            train.with_columns(pl.lit("train").alias("split")).vstack(
                test.with_columns(pl.lit("test").alias("split"))
            )
        )
    result = pl.concat(split_frames).sort(["category_id", "asin_a", "asin_b"])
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
        "split": {"seed": SPLIT_SEED, "train_frac": TRAIN_FRAC},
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
