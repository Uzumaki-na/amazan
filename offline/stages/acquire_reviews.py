"""Story 2.3 — Review acquisition for co-purchase edges (one-time runbook step).

Streams the McAuley 2023 review files for our 19 dominant categories from HF,
keeps ONLY verified-purchase reviews whose product is in our corpus, and writes
a small per-category parquet of (user_id, parent_asin) pairs. Raw bytes never
touch disk (AD-12 stream->filter->discard).

This is NOT a DVC stage: like the 72GB meta download in 2.1, it's a one-time
acquisition step. The edge-building stage (bought_together_edges.py) reads these
parquets and is what `dvc repro` runs.

Scale reality (2026-08-01): the 19 categories total 186.5 GB wire. Disk has
174 GB free, so full-download-then-verify is impossible; we stream-filter and
accept curl --retry + JSON-parse errors as our integrity check instead of a
file sha256 (impact of a silently corrupted line is one dropped edge, not data
loss). Concurrent streams = one per category (max 19); more connections would
not move more bytes than the home link allows.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data(amazan)"
MC = DATA / "mcauley"
REVIEWS_DIR = MC / "reviews"
PROGRESS = REVIEWS_DIR / "progress.json"

HF_RESOLVE = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main"
    "/raw/review_categories/{cat}.jsonl?download=true"
)

# Same 19 dominant categories as 2.1's taxonomy acquisition (each cid's
# top-level lives in this set, so every co-purchase among corpus products is
# captured). Order = descending review-file size so the big ones start first.
DOWNLOAD_ORDER = [
    "Home_and_Kitchen",          # 31.4 GB
    "Clothing_Shoes_and_Jewelry",# 27.8 GB
    "Electronics",               # 22.6 GB
    "Tools_and_Home_Improvement",# 12.8 GB
    "Health_and_Household",      # 11.4 GB
    "Beauty_and_Personal_Care",  # 11.0 GB
    "Cell_Phones_and_Accessories",# 9.3 GB
    "Sports_and_Outdoors",       # 9.3 GB
    "Automotive",                # 8.7 GB
    "Pet_Supplies",              # 8.4 GB
    "Patio_Lawn_and_Garden",     # 7.7 GB
    "Toys_and_Games",            # 7.3 GB
    "Office_Products",           # 5.8 GB
    "Arts_Crafts_and_Sewing",    # 3.9 GB
    "Baby_Products",             # 2.9 GB
    "Video_Games",               # 2.7 GB
    "Industrial_and_Scientific", # 2.3 GB
    "Appliances",                # 0.9 GB
    "Gift_Cards",                # 0.05 GB
]

SCHEMA = {"user_id": pl.String, "parent_asin": pl.String}

_lock = threading.Lock()


def _is_verified(v: object) -> bool:
    """verified_purchase arrives as JSON bool true OR string "True"/"False"."""
    return str(v).strip().lower() == "true"


def process_category(cat: str, corpus: set[str], attempts: int = 3) -> int:
    """Stream one review file, keep (user_id, parent_asin) for verified corpus
    purchases. Returns kept rows, or -1 if all attempts failed."""
    url = HF_RESOLVE.format(cat=cat)
    dest = REVIEWS_DIR / f"{cat}.parquet"
    tmp = REVIEWS_DIR / f"{cat}.tmp.jsonl"
    for attempt in range(1, attempts + 1):
        kept = 0
        rc = -1
        try:
            with subprocess.Popen(
                ["curl", "-sL", "--retry", "5", "--connect-timeout", "30", url],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            ) as proc:
                assert proc.stdout is not None
                with tmp.open("w", encoding="utf-8") as f:
                    for line in proc.stdout:
                        try:
                            d = json.loads(line)
                        except json.JSONDecodeError:
                            continue  # truncated tail; curl retry handles the rest
                        if not _is_verified(d.get("verified_purchase")):
                            continue
                        a = d.get("parent_asin")
                        u = d.get("user_id")
                        if not a or a not in corpus or not u:
                            continue
                        f.write(json.dumps({"user_id": u, "parent_asin": a}, ensure_ascii=False) + "\n")
                        kept += 1
                rc = proc.wait()
            if rc == 0:
                if kept:
                    pl.read_ndjson(tmp, schema=SCHEMA).write_parquet(dest)
                else:
                    pl.DataFrame(schema=SCHEMA).write_parquet(dest)
                tmp.unlink(missing_ok=True)
                return kept
            print(f"[{cat}] attempt {attempt}: curl rc={rc}, retrying", flush=True)
            tmp.unlink(missing_ok=True)
        except Exception as e:  # noqa: BLE001 — resume regardless of failure mode
            print(f"[{cat}] attempt {attempt}: {e!r}, retrying", flush=True)
            tmp.unlink(missing_ok=True)
    return -1


def main() -> int:
    workers = 19
    if "--workers" in sys.argv:
        workers = int(sys.argv[sys.argv.index("--workers") + 1])

    df = pl.read_parquet(DATA / "metadata.parquet", columns=["asin"])
    corpus = set(df["asin"].to_list())
    print(f"corpus: {len(corpus):,} products")

    REVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    progress = json.loads(PROGRESS.read_text()) if PROGRESS.exists() else {"done": []}
    done = set(progress["done"])
    pending = [c for c in DOWNLOAD_ORDER if c not in done]
    print(f"resume: {len(done)}/{len(DOWNLOAD_ORDER)} categories done, {len(pending)} pending")

    total_kept = 0
    with ThreadPoolExecutor(max_workers=min(workers, len(DOWNLOAD_ORDER))) as pool:
        futs = {pool.submit(process_category, c, corpus): c for c in pending}
        for fut in as_completed(futs):
            cat = futs[fut]
            kept = fut.result()
            if kept < 0:
                print(f"[FAIL] {cat} after retries — leaving pending", flush=True)
                continue
            total_kept += kept
            with _lock:
                done.add(cat)
                PROGRESS.write_text(json.dumps({"done": sorted(done)}, indent=2))
            print(f"[ok ] {cat}: kept {kept:,} verified corpus rows", flush=True)

    print(f"SUMMARY: {len(done)}/{len(DOWNLOAD_ORDER)} categories, {total_kept:,} review rows kept")
    return 0 if len(done) == len(DOWNLOAD_ORDER) else 1


if __name__ == "__main__":
    sys.exit(main())
