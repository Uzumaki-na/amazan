---
title: "Story 2.1: Category Taxonomy Pipeline"
status: done
epic: "2 — Offline Data Pipeline"
---

# Story 2.1: Category Taxonomy Pipeline

**Status:** ✅ Done (DVC stage wired; artifact push to MinIO pending cluster start — see Runbook)

## Acceptance Criteria

All ACs verified against the measured 232-distinct-cid corpus (epic said 231 — the corpus actually has 232):

- **AC1 — Taxonomy table produced with columns `category_id, category_name, parent_id, hierarchy_path, depth`:** ✅ `category_labels.parquet` — 607 nodes, String dtype (matches corpus `category_id` String dtype for drop-in joins)
- **AC2 — All category IDs resolve (zero nulls in `category_name`):** ✅ 232/232 resolved, 0 null names
- **AC3 — Valid tree (no orphan children, single root):** ✅ 1 root ("All Products"), 0 orphan parents, 0 duplicate ids
- **AC4 — Written to `s3://amazan-data/taxonomy/category_labels.parquet` with a DVC stage:** ✅ `dvc.yaml` stage `category_labels` (`dvc repro` verified); MinIO push pending (see Runbook)
- **AC5 — Summary logged:** ✅ `SUMMARY: 232 categories resolved, 7 levels deep, 0 orphan children detected`

## The Data Reality That Drove This Story

Measured, not assumed (see memory `mcauley-2023-data-reality`):

- **28.6% of our 1.36M corpus (387,642 ASINs) exists in McAuley 2023.** The `asin2category.json` per-ASIN top-level map is **accurate** (aggregate counts exactly match direct meta-file scans: Toys 54,251, Tools 45,128, Electronics 44,741, Video_Games 9,321).
- **`bought_together` is 0% populated** in 2023 meta → co-purchase edges for Story 2.3 will come from verified-purchase review co-occurrence (separate story).
- **Top-levels are free** (on-disk `asin2category_matched.parquet`); **sub-paths cost meta downloads** — the meta `categories` field (depth 2–6) holds the hierarchy. User chose the **~72 GB tier**: download all 19 dominant McAuley categories so every cid gets a full sub-path.

## Approach: Two-part resolution

1. **TOP-LEVEL:** authoritative per-cid from `asin2category_matched.parquet` (mode over matched ASINs; 0 download).
2. **SUB-PATHS:** stream each of 19 dominant McAuley meta files (~72 GB), keep our corpus rows, vote each product's full `categories` path under its cid. Per-cid path = **mode** full path sharing the winning top-level (mode, never first-seen — a cid's products can span sub-paths; the mode is most representative).

## Bugs Found & Fixed (important learnings)

| Bug | Symptom | Root cause | Fix |
|-----|---------|-----------|-----|
| `parent_asin` vs `asin` key | every filtered parquet collapsed to 1 row (all-Null asin) | dicts keyed `parent_asin`, schema expected `asin` → polars aligned by name, `.unique()` collapsed nulls | build row with `asin` key explicitly |
| lone `"—"` placeholder | `polars.ComputeError: could not append value "—"` | Amazon meta uses em-dash for missing price | None-out `"—"` in numeric cols (`price`, `average_rating`, `rating_number`) before building DataFrame |
| first-seen-wins resolution | cid 84 resolved to "Jigsaw Puzzles" (a toy-hybrid) though the category is Boys' Clothing | first product's path locked the cid | mode-based `resolve()` |
| **top-level name mismatch** | **152/232 cids stuck at depth-1 (bare top-level)** | `asin2category.json` spells `'Health and Household'`; meta `categories` spells `'Health & Household'` — exact-string match found 0 candidates → fell back to `[top]` | `_norm_top()`: fold `&`→and, strip non-alphanumerics, case-fold, compare normalized |
| shared-path collision in `build_taxonomy` | 144 cids missing from output (88 present) | `if prefix in nodes: continue` dropped a cid whose full path equaled another's | two-pass: claim every cid's path id first, then fill synthetic prefixes; emit one row per cid even when paths collide |
| orphan `parent_id` | 1 orphan (1165) | a proper-prefix that is also a cid's full path got a synthetic id that was never materialized | cid's full path claims its own id; deeper paths reference the cid id |

## What Was Downloaded (72 GB tier)

19 McAuley categories (~72 GB), value-ranked by corpus-match count (max coverage-per-byte if interrupted): Toys_and_Games, Tools_and_Home_Improvement, Electronics, Automotive, Industrial_and_Scientific, Arts_Crafts_and_Sewing, Home_and_Kitchen, Clothing_Shoes_and_Jewelry, Beauty_and_Personal_Care, Health_and_Household, Pet_Supplies, Baby_Products, Video_Games, Office_Products, Sports_and_Outdoors, Cell_Phones_and_Accessories, Appliances, Patio_Lawn_and_Garden, Gift_Cards.

Tail categories (Books, CDs, Kindle, …) deliberately NOT downloaded — no cid is dominated by them.

**Filtered size reality:** 387,642 matched ASINs → **~386k rows / ~0.5–1.5 GB** of filtered parquet (NOT the 2–6 GB the addendum guessed — overlap is 28.6%, not 100%).

## Files

| File | Action | Notes |
|------|--------|-------|
| `offline/stages/category_labels.py` | rewritten | resumable (sha256-verified, `progress.json` checkpoint), mode resolution, normalized top-levels, `--build-only` for DVC |
| `dvc.yaml` | created | stage `category_labels` → `s3://amazan-data/taxonomy/category_labels.parquet` |
| `Data(amazan)/taxonomy/category_labels.parquet` | generated | 607 nodes, 232 cids, String dtype |
| `Data(amazan)/mcauley/` | generated | `progress.json`, `filtered/*.parquet`, `filtered_meta.parquet`, `asin2category_matched.parquet` |

## Verification

```bash
uv run dvc repro     # 232/232 resolved, 0 nulls, valid tree (verified)
```

```
taxonomy written: Data(amazan)/taxonomy/category_labels.parquet
  607 nodes, max depth 7
  0 null names (must be 0)
  SUMMARY: 232 categories resolved, 7 levels deep, 0 orphan children detected
  depth distribution: [{'depth': 0, 'count': 1}, {'depth': 1, 'count': 19}, {'depth': 2, 'count': 134},
   {'depth': 3, 'count': 194}, {'depth': 4, 'count': 174}, {'depth': 5, 'count': 75},
   {'depth': 6, 'count': 9}, {'depth': 7, 'count': 1}]
```

Sample rows (cid → path):

```
84  → Clothing, Shoes & Jewelry > Boys > Clothing > Active > Athletic Socks   (Boys' Clothing, matching the sample-bias diagnosis)
91  → Clothing, Shoes & Jewelry > Girls > Clothing > Dresses > Casual
133 → Health & Household > Medical Supplies & Equipment > Mobility & Daily Living Aids > Visual Impairment Aids > Magnifiers
1   → Arts, Crafts & Sewing > Beading & Jewelry Making > Beads & Bead Assortments
114 → Clothing, Shoes & Jewelry > Men > Shoes > Athletic > Running > Road Running
```

## Runbook: push artifact to MinIO (human-in-the-loop)

Minikube is stopped; the MinIO endpoint is cluster-internal DNS. To push the DVC-tracked artifact:

```powershell
minikube start --driver=docker --gpus nvidia
kubectl -n amazan-infra get pods | Select-String minio
kubectl -n amazan-infra port-forward svc/minio 9000:9000   # keep this window open
# in a second terminal:
cd c:\Users\panav\proj\amazan
$env:AWS_ACCESS_KEY_ID = "minioadmin"; $env:AWS_SECRET_ACCESS_KEY = "minioadmin"
uv run dvc push
```

Verify:

```powershell
uv run dvc list . s3://amazan-data/taxonomy/   # or browse MinIO console http://localhost:9001
```

## Notes / Learnings

- **Never trust head samples.** cid 84's head-8 rows looked like PS4 games; the category is actually Boys' Clothing (10,722 "boys" tokens). Always aggregate.
- **Cross-source name spelling diverges** (`and` vs `&`, commas). Normalize at the comparison boundary.
- **Mode (not first-seen) is the correct aggregation** for many-to-one cid→path resolution.
- **Raw meta (72 GB) was streamed → filtered → deleted** (AD-12 pattern); only filtered parquets + votes persist.