"""Story 2.1 — Resolve opaque corpus category_ids to a named taxonomy.

Two-part resolution, both grounded in measured data (2026-07-31):

1. TOP-LEVEL: `asin2category.json` is an accurate per-ASIN McAuley top-level
   map (verified against direct meta scans; 387,642 / 1,356,431 corpus ASINs =
   28.6% overlap). Its per-cid mode gives every one of the 232 category_ids a
   correct top-level — free, on-disk (`asin2category_matched.parquet`).
2. SUB-PATHS: the meta `categories` field (depth 2-6) gives the hierarchy
   under that top-level. We download the 19 McAuley categories that DOMINATE
   the 232 cids (~72 GB, user-approved tier) and scan them for our matched
   ASINs' full paths. Per-cid path = mode full path sharing the winning
   top-level.

Resolution is by MODE, never first-seen (a category_id's products can span
multiple sub-paths; the mode is the most representative).

Sources:
    meta:   https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_{Cat}.jsonl
    sha256: tree API `lfs.oid` per file (verified: Xet-served bytes match)

Outputs (under Data(amazan)/mcauley/):
    filtered/{Cat}.parquet        per-category rows for our corpus ASINs
    filtered_meta.parquet         concatenation (asin, main_category, ...)
    taxonomy/category_labels.parquet  category_id, category_name, ...
    progress.json                 resume checkpoint (done, votes)

Raw meta files are kept on disk until the whole run finishes (resumable across
crashes; Data(amazan) is gitignored), then deleted.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data(amazan)"
MC = DATA / "mcauley"
RAW_DIR = MC / "raw"
FILT_DIR = MC / "filtered"
TAX_DIR = DATA / "taxonomy"
PROGRESS = MC / "progress.json"

HF_TREE = "https://huggingface.co/api/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/main/raw/meta_categories"
HF_RESOLVE = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main"
    "/raw/meta_categories/meta_{cat}.jsonl?download=true"
)

# json.dumps/loads-safe separator for joining a category path into one vote key
# (category names contain ", " but never \x1f).
SEP = "\x1f"

KEEP_COLS = [
    "parent_asin",
    "main_category",
    "categories",
    "title",
    "store",
    "price",
    "average_rating",
    "rating_number",
]
OUT_COLS = [
    "asin",
    "main_category",
    "categories",
    "title",
    "store",
    "price",
    "average_rating",
    "rating_number",
]

# Numeric columns that carry Amazon's lone em-dash "—" as a missing-value
# placeholder (verified: price does). Must be None'd before polars builds
# the typed column, else schema inference blows up on the mixed str/float.
NUMERIC_COLS = {"price", "average_rating", "rating_number"}

# The 19 McAuley categories that dominate our 232 cids (from asin2category mode
# per cid). Every cid's dominant top-level is in this set, so scanning exactly
# these gives every cid a full sub-path. Order = descending corpus-match count
# (maximize coverage-per-byte if the run is ever interrupted).
# Sizes (GB): Toys 2.64, Tools 4.85, Electronics 5.25, Automotive 5.35,
# Industrial 1.13, Arts 2.17, Home 11.79, Clothing 17.96, Beauty 2.84,
# Health 2.47, Pet 1.57, Baby 0.69, Video Games 0.44, Office 2.15,
# Sports 4.13, Cell Phones 4.02, Appliances 0.29, Patio 2.71, Gift Cards 0.00
# Total ~72 GB. Tail categories (Books, CDs, Kindle, ...) are NOT downloaded:
# no cid is dominated by them, so they add nothing to the taxonomy.
DOWNLOAD_ORDER = [
    "Toys_and_Games",
    "Tools_and_Home_Improvement",
    "Electronics",
    "Automotive",
    "Industrial_and_Scientific",
    "Arts_Crafts_and_Sewing",
    "Home_and_Kitchen",
    "Clothing_Shoes_and_Jewelry",
    "Beauty_and_Personal_Care",
    "Health_and_Household",
    "Pet_Supplies",
    "Baby_Products",
    "Video_Games",
    "Office_Products",
    "Sports_and_Outdoors",
    "Cell_Phones_and_Accessories",
    "Appliances",
    "Patio_Lawn_and_Garden",
    "Gift_Cards",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_sha256_map() -> dict[str, str]:
    """category -> expected sha256 from HF tree API (lfs.oid)."""
    import urllib.request

    with urllib.request.urlopen(HF_TREE, timeout=60) as r:
        entries = json.load(r)
    return {
        p["path"].split("/")[-1].removeprefix("meta_").removesuffix(".jsonl"): p["lfs"]["oid"]
        for p in entries
        if p["type"] == "file"
    }


def download(cat: str, dest: Path, expected: str) -> bool:
    """Resumable, verified download. Returns True iff dest matches expected sha256."""
    if dest.exists() and sha256(dest) == expected:
        return True
    url = HF_RESOLVE.format(cat=cat)
    # -C - resumes; -L follows the Xet redirect (fresh signature each attempt);
    # --retry covers transient network errors.
    for _ in range(3):
        subprocess.run(
            ["curl", "-sL", "-C", "-", "--retry", "5", "-o", str(dest), url], check=False
        )
        if dest.exists() and sha256(dest) == expected:
            return True
        dest.unlink(missing_ok=True)  # partial/corrupt -> restart from zero
    return False


def filter_category(
    cat: str,
    src: Path,
    corpus_asins: set[str],
    asin_to_cid: dict[str, str],
    votes: dict[str, Counter],
) -> int:
    """Stream meta JSONL -> keep corpus rows; cast per-cid votes on full paths.

    Each kept row votes for the McAuley path of that product's category_id.
    Returns rows kept.
    """
    kept: list[dict] = []
    with open(src, encoding="utf-8", errors="replace") as f:
        for line in f:
            d = json.loads(line)
            a = d.get("parent_asin")
            if a not in corpus_asins:
                continue
            row = {"asin": d.get("parent_asin")}
            for k in KEEP_COLS[1:]:
                row[k] = d.get(k)
            for k in NUMERIC_COLS:
                if row[k] == "—":
                    row[k] = None
            kept.append(row)
            cid = asin_to_cid.get(a)
            if cid is None:
                continue
            path = d.get("categories") or ([d["main_category"]] if d.get("main_category") else None)
            if path:
                votes.setdefault(cid, Counter())[SEP.join(path)] += 1
    if kept:
        # dict keys must match OUT_COLS: 'asin' not 'parent_asin'
        df = pl.DataFrame(kept, schema=OUT_COLS).unique(subset=["asin"])
        df.write_parquet(FILT_DIR / f"{cat}.parquet")
    return len(kept)


def _norm_top(name: str) -> str:
    """Normalize a top-level name so asin2category and meta categories agree.

    asin2category spells them 'Health and Household', 'Clothing Shoes and
    Jewelry'; the meta categories field uses 'Health & Household',
    'Clothing, Shoes & Jewelry'. Fold & -> and, drop non-alphanumerics, case-fold.
    """
    return "".join(c for c in name.replace("&", "and") if c.isalnum()).lower()


def resolve(
    votes: dict[str, Counter], top_by_cid: dict[str, tuple[str, int]]
) -> dict[str, list[str]]:
    """Final cid -> full McAuley path.

    top_by_cid: cid -> (dominant top-level from asin2category, matched count).
    Winning path = mode full path among the cid's votes whose top-level matches
    the dominant top-level (names compared normalized — the two sources spell
    the same category differently); fallback [top-level] if none.
    """
    resolved: dict[str, list[str]] = {}
    for cid, (top, _n) in top_by_cid.items():
        ctr = votes.get(cid)
        if not ctr:
            resolved[cid] = [top]
            continue
        top_n = _norm_top(top)
        candidates = [k for k in ctr if _norm_top(k.split(SEP)[0]) == top_n]
        if not candidates:
            resolved[cid] = [top]
            continue
        # mode full path, tie-break by longest
        winner = max(candidates, key=lambda k: (ctr[k], len(k.split(SEP))))
        resolved[cid] = winner.split(SEP)
    return resolved


def build_taxonomy(resolved: dict[str, list[str]]) -> pl.DataFrame:
    """Build the node table (single root, no orphans) from resolved category_id -> path.

    Every cid gets its own row even when several share a path. A prefix that is
    some cid's full path carries that cid's id (so deeper paths reference it
    correctly and no synthetic id dangles); unclaimed prefixes get synthetic
    ids from 1000. category_id/parent_id are String to match the corpus metadata
    dtype (drop-in join key).
    """
    next_id = 1000
    node: dict[
        tuple[str, ...], int
    ] = {}  # prefix -> node id (cid id for cid paths, synthetic otherwise)
    # pass 1: every cid's full path claims its own id — must precede synthetic
    # assignment so a path that is also another cid's proper prefix keeps the cid id
    for cid in sorted(resolved, key=int):
        node.setdefault(tuple(resolved[cid]), int(cid))
    # pass 2: fill proper prefixes that aren't any cid's full path with synthetic ids
    for cid in sorted(resolved, key=int):
        path = tuple(resolved[cid])
        for i in range(1, len(path)):
            prefix = path[:i]
            if prefix not in node:
                node[prefix] = next_id
                next_id += 1

    claimed = {tuple(resolved[cid]) for cid in resolved}
    rows = [
        {
            "category_id": "0",
            "category_name": "All Products",
            "parent_id": None,
            "hierarchy_path": "All Products",
            "depth": 0,
        }
    ]
    # every cid is a leaf, even when multiple cids share the same full path
    for cid in sorted(resolved, key=int):
        path = tuple(resolved[cid])
        rows.append(
            {
                "category_id": str(int(cid)),
                "category_name": path[-1],
                "parent_id": str(node.get(path[:-1], 0)),
                "hierarchy_path": " > ".join(path),
                "depth": len(path),
            }
        )
    # internal nodes: proper prefixes not claimed as any cid's full path
    for prefix, nid in sorted(node.items(), key=lambda kv: len(kv[0])):
        if prefix in claimed:
            continue
        rows.append(
            {
                "category_id": str(nid),
                "category_name": prefix[-1],
                "parent_id": str(node.get(prefix[:-1], 0)),
                "hierarchy_path": " > ".join(prefix),
                "depth": len(prefix),
            }
        )
    return pl.DataFrame(
        rows, schema=["category_id", "category_name", "parent_id", "hierarchy_path", "depth"]
    )


def load_corpus() -> tuple[set[str], dict[str, str], dict[str, tuple[str, int]]]:
    """corpus asins, asin->cid, and cid -> (dominant McAuley top-level, matched count)."""
    df = pl.read_parquet(DATA / "metadata.parquet", columns=["asin", "category_id"])
    asins = set(df["asin"].to_list())
    asin_to_cid = dict(zip(df["asin"].to_list(), df["category_id"].to_list()))
    ac = pl.read_parquet(MC / "asin2category_matched.parquet")
    per = df.join(ac, on="asin", how="inner")
    # dominant top-level per cid: most common mcauley_cat among its matched ASINs
    dom = (
        per.group_by(["category_id", "mcauley_cat"])
        .len()
        .sort(["category_id", "len"], descending=[False, True])
        .group_by("category_id")
        .first()
    )
    top_by_cid = {r["category_id"]: (r["mcauley_cat"], r["len"]) for r in dom.iter_rows(named=True)}
    return asins, asin_to_cid, top_by_cid


def build_taxonomy_artifact(resolved: dict[str, list[str]]) -> None:
    """Write category_labels.parquet + log the acceptance summary."""
    taxonomy = build_taxonomy(resolved)
    TAX_DIR.mkdir(exist_ok=True)
    out = TAX_DIR / "category_labels.parquet"
    taxonomy.write_parquet(out)
    nulls = taxonomy["category_name"].null_count()
    cids = len(resolved)
    orphans = taxonomy.filter(
        pl.col("parent_id").is_not_null()
        & ~pl.col("parent_id").is_in(taxonomy["category_id"].to_list())
    ).height
    print(f"taxonomy written: {out}")
    print(f"  {taxonomy.height} nodes, max depth {taxonomy['depth'].max()}")
    print(f"  {nulls} null names (must be 0)")
    print(
        f"  SUMMARY: {cids} categories resolved,"
        f" {taxonomy['depth'].max()} levels deep,"
        f" {orphans} orphan children detected"
    )
    print(f"  depth distribution: {taxonomy['depth'].value_counts().sort('depth').to_dicts()}")


def build_only() -> None:
    """Rebuild taxonomy from persisted acquisition artifacts (no download).

    This is what the DVC stage runs: deps = metadata.parquet,
    asin2category_matched.parquet, progress.json. The 72GB meta acquisition is a
    one-time runbook step (main()), not part of `dvc repro`.
    """
    _, _, top_by_cid = load_corpus()
    progress = json.loads(PROGRESS.read_text()) if PROGRESS.exists() else {"done": [], "votes": {}}
    votes: dict[str, Counter] = {
        cid: Counter(paths) for cid, paths in progress.get("votes", {}).items()
    }
    print(f"votes for {len(votes)}/{len(top_by_cid)} cids")
    resolved = resolve(votes, top_by_cid)
    unresolved = [c for c in top_by_cid if c not in resolved]
    print(
        f"resolved {len(resolved)}/{len(top_by_cid)} category_ids;"
        f" unresolved: {unresolved or 'none'}"
    )
    build_taxonomy_artifact(resolved)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    FILT_DIR.mkdir(parents=True, exist_ok=True)
    TAX_DIR.mkdir(parents=True, exist_ok=True)

    corpus_asins, asin_to_cid, top_by_cid = load_corpus()
    total_cids = len(top_by_cid)
    print(
        f"corpus: {len(corpus_asins):,} products, {total_cids} category_ids, "
        f"{sum(1 for t, n in top_by_cid.values() if n)} with >=1 McAuley match"
    )

    progress = json.loads(PROGRESS.read_text()) if PROGRESS.exists() else {"done": [], "votes": {}}
    done = set(progress["done"])
    votes: dict[str, Counter] = {
        cid: Counter(paths) for cid, paths in progress.get("votes", {}).items()
    }
    expected = fetch_sha256_map()
    print(
        f"resume: {len(done)}/{len(DOWNLOAD_ORDER)} categories scanned, votes for {len(votes)} cids"
    )

    for cat in DOWNLOAD_ORDER:
        if cat in done:
            continue
        raw = RAW_DIR / f"meta_{cat}.jsonl"
        exp = expected.get(cat)
        if exp is None:
            print(f"[skip] no sha256 for {cat}")
            continue
        print(f"[dl ] {cat}", flush=True)
        if not download(cat, raw, exp):
            print(f"[FAIL] {cat} download/verify failed after retries — stopping.")
            break
        kept = filter_category(cat, raw, corpus_asins, asin_to_cid, votes)
        done.add(cat)
        progress = {"done": sorted(done), "votes": {cid: dict(ctr) for cid, ctr in votes.items()}}
        PROGRESS.write_text(json.dumps(progress, indent=2))
        print(
            f"[ok ] {cat}: kept {kept:,} corpus rows | votes for {len(votes)}/{total_cids} cids",
            flush=True,
        )

    # Resolve every cid to its dominant-top-level mode path
    resolved = resolve(votes, top_by_cid)
    unresolved = [c for c in top_by_cid if c not in resolved]
    print(f"resolved {len(resolved)}/{total_cids} category_ids; unresolved: {unresolved or 'none'}")

    # Concatenate filtered parquets (only categories actually processed)
    parts = sorted(FILT_DIR.glob("*.parquet"))
    if parts:
        pl.concat([pl.read_parquet(p) for p in parts]).write_parquet(MC / "filtered_meta.parquet")
        print(
            f"filtered_meta.parquet: {pl.read_parquet(MC / 'filtered_meta.parquet').height:,} rows"
        )

    build_taxonomy_artifact(resolved)

    # Run finished: drop the raw meta files (streamed -> filtered -> discarded).
    for raw in RAW_DIR.glob("meta_*.jsonl"):
        raw.unlink(missing_ok=True)
    print("raw meta files deleted.")


if __name__ == "__main__":
    sys.exit(main() if "--build-only" not in sys.argv else build_only())
