---
title: "Story 2.2: Feature Normalization Pipeline"
status: done
epic: "2 — Offline Data Pipeline"
---

# Story 2.2: Feature Normalization Pipeline

**Status:** ✅ Done (`dvc repro` verified; artifact push to MinIO pending cluster start — see Runbook)

## Acceptance Criteria

- **AC1 — `features.parquet` with typed columns:** ✅ `Data(amazan)/features/features.parquet` — 1,356,431 rows × 7 cols, all dtypes per AC: `asin`(String), `price_normalized`(float32), `stars`(float32), `reviews`(int32), `isBestSeller`(boolean), `boughtInLastMonth`(int32), `category_id`(string)
- **AC2 — `price_normalized` = `coalesce(price, listPrice*0.85)`, NULL only if both missing:** ✅ 31,022 NULL (2.29%) — both price and listPrice non-positive
- **AC3 — stars clamped [0.0, 5.0], out-of-range logged:** ✅ 0 out-of-range (raw already in-range)
- **AC4 — reviews int32 non-negative, negatives → 0:** ✅ 0 negatives; 30,797 nulls → 0
- **AC5 — isBestSeller boolean:** ✅ (raw already boolean)
- **AC6 — boughtInLastMonth int32, NULLs → 0:** ✅ 6,578 nulls → 0
- **AC7 — ambiguous-price rows counted in quality log, not dropped:** ✅ `price_normalized NULL (ambiguous): rows=31,022` logged; 0 rows dropped
- **AC8 — schema metadata written alongside:** ✅ `features/schema.json`
- **Bonus (plan): enriched 17-col table** (features + title/imgUrl/productURL + McAuley) → `enriched.parquet` for GNN node features + API display

## Data Reality Measured (drives the rules)

- **Raw corpus is already typed** (Float32/Int64/Boolean, not strings) — normalization is a typing/coalescing pass, not a parse pass.
- **Zero negatives** in every numeric column. No clamping ever fired.
- **`price=0` is a missing-price signal**: 25,685 zeros + 5,360 nulls = 31,045 rows with no real price.
- **The `listPrice*0.85` fallback is nearly useless**: 984,141 of 1,356,431 rows have `listPrice=0`, so only **23** of the 31,045 price-missing rows had a usable listPrice.
- **AC's "<1% improper-price" estimate is wrong**: actual ambiguous-price NULLs = **31,022 (2.29%)**. Two decimal points off the AC's guess. Downstream (Qdrant payload) must tolerate NULL `price_normalized` on 2.29% of points — price filters simply exclude them, which is correct behavior.

## Files

| File | Action | Notes |
|------|--------|-------|
| `offline/stages/normalize_features.py` | created | polars stage: price fallback + non-positive→missing, casts, quality log, dual outputs, schema.json |
| `dvc.yaml` | modified | stage `normalize_features` → `features/features.parquet`, `features/enriched.parquet`, `features/schema.json` |
| `dvc.lock` | regenerated | by `dvc repro` |
| `Data(amazan)/features/*.parquet` | generated | features 12.2 MB (7 cols) · enriched 90.3 MB (17 cols) |

## Verification

```bash
uv run dvc repro   # category_labels skipped (unchanged); normalize_features ran
```

```
FEATURES SUMMARY:
  rows: total=1,356,431
  price: null=5,360, zero=25,685, missing=31,045
  listPrice fallback applied: rows=23
  price_normalized NULL (ambiguous): rows=31,022
  stars out-of-range (clamped): rows=0
  reviews: nulls_to_zero=30,797, negatives=0
  boughtInLastMonth nulls->0: rows=6,578
  duplicate asin: rows=0
  enriched rows with McAuley data: rows=386,796, pct=28.5%
SUMMARY: features written: 1,356,431 rows, 31,022 ambiguous-price NULLs, 0 out-of-range, 0 duplicate asins
```

`dvc status` → features stage up to date.

## Runbook: push artifacts to MinIO (human-in-the-loop)

Minikube is stopped. To push the new DVC-tracked artifacts:

```powershell
minikube start --driver=docker --gpus nvidia
kubectl -n amazan-infra get pods | Select-String minio
kubectl -n amazan-infra port-forward svc/minio 9000:9000   # keep this window open
# in a second terminal:
cd c:\Users\panav\proj\amazan
$env:AWS_ACCESS_KEY_ID = "minioadmin"; $env:AWS_SECRET_ACCESS_KEY = "minioadmin"
uv run dvc push
```

## Notes / Learnings

- **`price=0` means "no price"** in this dataset — treat non-positive as missing, not as free.
- **Don't trust "<1%" estimates in ACs** — measure. The real ambiguous-price rate (2.29%) is 2× the AC's guess; the API and payload schema must be built null-tolerant regardless.
- **The enriched table is the single file downstream should read** (GNN node features + API display/explain), not a scatter of corpus + McAuley + features files.