"""Story 2.2 — Feature Normalization Pipeline.

Reads the raw corpus (metadata.parquet) and writes two artifacts:

1. features/features.parquet — one typed row per product (the Qdrant payload +
   filter source): asin, price_normalized, stars, reviews, isBestSeller,
   boughtInLastMonth, category_id.
2. features/enriched.parquet  — features + display columns (title, imgUrl,
   productURL, raw price/listPrice) + McAuley enrichment (main_category,
   categories, store, average_rating, rating_number) via LEFT JOIN on asin.
   NULL enrichment on the 71.5% of rows that don't overlap McAuley. This is the
   single file the GNN node features and API display/explain payloads read.

Rules (per Story 2.2 ACs):
- price_normalized  = coalesce(price, listPrice * 0.85); non-positive/missing
  counts as missing; NULL only when both are non-positive (ambiguous, ~2.3%).
- stars             clamped to [0.0, 5.0]; out-of-range rows logged.
- reviews           Int32, negatives -> 0, nulls -> 0 (no reviews = 0).
- isBestSeller      Boolean (raw already boolean).
- boughtInLastMonth Int32, nulls -> 0.
- Ambiguous-price rows are COUNTED in the quality log, never silently dropped.
- schema.json written alongside for downstream consumers.

Runs from `dvc repro` (stage normalize_features). Deps are DVC-tracked; no
network, no cluster needed.
"""

import json
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data(amazan)"
META = DATA / "metadata.parquet"
FILTERED_META = DATA / "mcauley" / "filtered_meta.parquet"
OUT_DIR = DATA / "features"

MC_JOIN_COLS = ["main_category", "categories", "store", "average_rating", "rating_number"]


def _summary(label: str, **counts: object) -> None:
    parts = [f"{k}={v:,}" if isinstance(v, int) else f"{k}={v}" for k, v in counts.items()]
    print(f"  {label}: " + ", ".join(parts))


def main() -> None:
    meta = pl.read_parquet(META)
    n = meta.height

    # ---- price: non-positive/missing counts as missing; fallback to listPrice*0.85 ----
    price_valid = pl.when(pl.col("price").is_not_null() & (pl.col("price") > 0)).then(
        pl.col("price")
    )
    lprice_fallback = pl.when(pl.col("listPrice").is_not_null() & (pl.col("listPrice") > 0)).then(
        pl.col("listPrice") * 0.85
    )
    meta = meta.with_columns(
        pl.coalesce(price_valid, lprice_fallback).cast(pl.Float32).alias("price_normalized"),
        # stars: clamp, then widen back to Float32 (clip preserves dtype)
        pl.col("stars").clip(0.0, 5.0).alias("stars_clamped"),
        # reviews: negatives -> 0, nulls -> 0, downcast Int32
        pl.col("reviews").fill_null(0).clip(lower_bound=0).cast(pl.Int32).alias("reviews_norm"),
        # boughtInLastMonth: nulls -> 0, downcast Int32
        pl.col("boughtInLastMonth").fill_null(0).cast(pl.Int32).alias("bim_norm"),
    )

    # ---- quality stats ----
    price_null = meta["price"].null_count()
    price_zero = (meta["price"] == 0).sum()
    price_missing = price_null + price_zero
    lprice_fallback_used = meta.filter(
        (pl.col("price").is_null() | (pl.col("price") == 0))
        & pl.col("price_normalized").is_not_null()
    ).height
    ambiguous = meta["price_normalized"].null_count()
    stars_oob = meta.filter((pl.col("stars") < 0) | (pl.col("stars") > 5)).height
    reviews_null = meta["reviews"].null_count()
    reviews_neg = (meta["reviews"] < 0).sum()
    bim_null = meta["boughtInLastMonth"].null_count()
    dup_asins = meta.height - meta["asin"].n_unique()

    print("FEATURES SUMMARY:")
    _summary("rows", total=n)
    _summary("price", null=price_null, zero=price_zero, missing=price_missing)
    _summary("listPrice fallback applied", rows=lprice_fallback_used)
    _summary("price_normalized NULL (ambiguous)", rows=ambiguous)
    _summary("stars out-of-range (clamped)", rows=stars_oob)
    _summary("reviews", nulls_to_zero=reviews_null, negatives=reviews_neg)
    _summary("boughtInLastMonth nulls->0", rows=bim_null)
    _summary("duplicate asin", rows=dup_asins)

    # ---- output 1: features.parquet (payload + filter source) ----
    features = meta.select(
        [
            "asin",
            "price_normalized",
            pl.col("stars_clamped").alias("stars"),
            "reviews_norm",
            "isBestSeller",
            "bim_norm",
            "category_id",
        ]
    ).rename({"reviews_norm": "reviews", "bim_norm": "boughtInLastMonth"})

    # ---- output 2: enriched.parquet (display + GNN node features) ----
    enriched = meta.join(
        pl.read_parquet(FILTERED_META).select(["asin", *MC_JOIN_COLS]),
        on="asin",
        how="left",
    )
    enriched = enriched.select(
        [
            "asin",
            "title",
            "imgUrl",
            "productURL",
            "price_normalized",
            "stars_clamped",
            "reviews_norm",
            "isBestSeller",
            "bim_norm",
            "category_id",
            "price",
            "listPrice",
            *MC_JOIN_COLS,
        ]
    ).rename({"stars_clamped": "stars", "reviews_norm": "reviews", "bim_norm": "boughtInLastMonth"})
    enriched_rows = enriched.filter(pl.col("categories").is_not_null()).height

    OUT_DIR.mkdir(exist_ok=True)
    features.write_parquet(OUT_DIR / "features.parquet")
    enriched.write_parquet(OUT_DIR / "enriched.parquet")
    (OUT_DIR / "schema.json").write_text(
        json.dumps(
            {
                "features": {
                    "asin": "string",
                    "price_normalized": "float32",
                    "stars": "float32",
                    "reviews": "int32",
                    "isBestSeller": "boolean",
                    "boughtInLastMonth": "int32",
                    "category_id": "string",
                },
                "enriched": {"columns": enriched.columns, "mcauley_enrichment": MC_JOIN_COLS},
                "rules": {
                    "price_normalized": (
                        "coalesce(price, listPrice*0.85); NULL if both non-positive"
                    ),
                    "stars": "clamped [0,5]",
                    "reviews": "negatives+nulls -> 0",
                    "boughtInLastMonth": "nulls -> 0",
                },
            },
            indent=2,
        )
    )

    _summary(
        "enriched rows with McAuley data", rows=enriched_rows, pct=f"{100 * enriched_rows / n:.1f}%"
    )
    print(
        "SUMMARY: features written: "
        f"{features.height:,} rows, {ambiguous:,} ambiguous-price NULLs, "
        f"{stars_oob} out-of-range, {dup_asins} duplicate asins"
    )


if __name__ == "__main__":
    main()
