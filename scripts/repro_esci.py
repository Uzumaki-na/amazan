"""Reproduce human-judged shopping ranking results on CPU using Amazon ESCI (Apache-2.0).

Zero GPU, zero Minikube, zero local Amazan corpus required.
Downloads the official Apache-2.0 ESCI examples + products parquets directly from
amazon-science/esci-data (cached under .cache/esci/), evaluates the checked-in
66 KB numeric tree model (core/title_trees.json) against word-coverage baseline,
and prints verified nDCG@10, Exact@1, and paired bootstrap 95% confidence interval.

Modes:
  python scripts/repro_esci.py            # Public US ESCI test pools (standalone)
  python scripts/repro_esci.py --catalog  # Match local Data(amazan) catalog & verify
                                          # against benchmarks/esci-rank.json
  python scripts/repro_esci.py --train    # Refit CPU title model from scratch & compare
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.title_rank import MODEL, features, load, predict, tokens  # noqa: E402
from offline.stages.esci import GAIN, SHA, evaluate, extract  # noqa: E402

EXAMPLES_URL = "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/shopping_queries_dataset_examples.parquet"
PRODUCTS_URL = "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/shopping_queries_dataset_products.parquet"
LOCAL_EXAMPLES = ROOT / "Data(amazan)/eval/esci.parquet"
LOCAL_CATALOG = ROOT / "Data(amazan)/features/enriched.parquet"
CACHE_DIR = ROOT / ".cache/esci"
EXPECTED_REPORT = ROOT / "benchmarks/esci-rank.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, expected_sha: str | None = None) -> Path:
    if dest.exists():
        if expected_sha and _sha256(dest) != expected_sha:
            raise ValueError(f"Cached file checksum mismatch: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} ...", flush=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        with urlopen(url, timeout=180) as resp, tmp.open("wb") as f:
            copyfileobj(resp, f)
        if expected_sha and _sha256(tmp) != expected_sha:
            raise ValueError(f"Checksum mismatch for {url}")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def _load_examples(cache_dir: Path) -> Path:
    if LOCAL_EXAMPLES.exists() and _sha256(LOCAL_EXAMPLES) == SHA:
        return LOCAL_EXAMPLES
    return _download(EXAMPLES_URL, cache_dir / "examples.parquet", expected_sha=SHA)


def _load_public_products(cache_dir: Path) -> pl.DataFrame:
    path = _download(PRODUCTS_URL, cache_dir / "products.parquet")
    return (
        pl.read_parquet(
            path, columns=["product_locale", "product_id", "product_title"]
        )
        .filter(pl.col("product_locale") == "us")
        .select(
            pl.col("product_id").alias("asin"),
            pl.col("product_title").fill_null("").alias("title"),
        )
        .unique(subset=["asin"])
    )


def _score_matrix(frame: pl.DataFrame) -> np.ndarray:
    return np.asarray([features(q, t) for q, t in frame.select("query", "title").iter_rows()])


def _refit_and_score(
    train_df: pl.DataFrame, test_df: pl.DataFrame, x_test: np.ndarray
) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingRegressor

    held = {" ".join(tokens(q)) for q in test_df["query"].unique()}
    keep = [q for q in train_df["query"].unique() if " ".join(tokens(q)) not in held]
    clean_train = train_df.filter(pl.col("query").is_in(keep))
    print(
        f"Refitting HistGradientBoostingRegressor on {len(clean_train):,} pairs "
        f"({clean_train['query_id'].n_unique():,} queries) ...",
        flush=True,
    )
    model = HistGradientBoostingRegressor(
        max_leaf_nodes=15,
        max_iter=100,
        l2_regularization=1,
        random_state=42,
        early_stopping=False,
    )
    model.fit(_score_matrix(clean_train), [GAIN[k] for k in clean_train["esci_label"]])
    return np.asarray(model.predict(x_test), dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        action="store_true",
        help=(
            "Match against local Data(amazan) catalog and assert parity "
            "with benchmarks/esci-rank.json"
        ),
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=0,
        help="Optional cap on test queries for a quick smoke check (0 = all pools)",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Refit the CPU title ranker from scratch (requires scikit-learn) and compare",
    )
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = parser.parse_args()

    examples_path = _load_examples(args.cache_dir)
    examples = pl.read_parquet(examples_path)
    if args.catalog:
        if not LOCAL_CATALOG.exists():
            raise FileNotFoundError(f"Missing local catalog: {LOCAL_CATALOG}")
        products = pl.read_parquet(LOCAL_CATALOG, columns=["asin", "title"])
        mode = "local-catalog"
    else:
        products = _load_public_products(args.cache_dir)
        mode = "public-us-esci"

    pools, counts = extract(examples, products, split="test")
    if args.max_queries > 0:
        keep_ids = pools["query_id"].unique().sort().head(args.max_queries)
        pools = pools.filter(pl.col("query_id").is_in(keep_ids))
        print(f"Quick subset: {keep_ids.len():,} queries ({len(pools):,} pairs)", flush=True)

    print(
        f"Mode={mode} | US test pools={pools['query_id'].n_unique():,} | "
        f"pairs={len(pools):,} | model={MODEL.name} ({MODEL.stat().st_size:,} B)",
        flush=True,
    )
    model = load()
    x_test = _score_matrix(pools)
    scores = np.array([predict(row, model) for row in x_test], dtype=float)
    result = evaluate(pools, scores, policy="title_model")

    cov = result["token_coverage"]
    mod = result["title_model"]
    print("\n=== Reproduced Conditional Ranking Results (Amazon ESCI, Apache-2.0) ===")
    print(
        f"  Word coverage : nDCG@10 = {cov['ndcg@10']:.5f} | exact@1 = {100 * cov['exact@1']:.2f}%"
    )
    print(
        f"  Title trees   : nDCG@10 = {mod['ndcg@10']:.5f} | exact@1 = {100 * mod['exact@1']:.2f}%"
    )
    print(
        f"  Paired delta  : nDCG@10 = +{result['paired_ndcg_delta']:.5f} "
        f"(95% CI [{result['ci95'][0]:+.5f}, {result['ci95'][1]:+.5f}])"
    )
    print(
        "  Scope note    : Conditional ranking on judged pools only; "
        "does not measure full-catalog retrieval recall."
    )

    if args.catalog and args.max_queries == 0 and EXPECTED_REPORT.exists():
        expected = json.loads(EXPECTED_REPORT.read_text(encoding="utf8"))
        assert counts == expected["counts"], "Pool counts mismatch!"
        np.testing.assert_allclose(
            mod["ndcg@10"], expected["results"]["title_model"]["ndcg@10"], rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(
            mod["exact@1"], expected["results"]["title_model"]["exact@1"], rtol=0, atol=1e-9
        )
        print("  Parity check  : PASS (exact match with benchmarks/esci-rank.json)")

    if args.train:
        train_df, _ = extract(examples, products, split="train")
        refit_scores = _refit_and_score(train_df, pools, x_test)
        refit_res = evaluate(pools, refit_scores, policy="refit_title_model")
        rm = refit_res["refit_title_model"]
        print(
            f"\n  Refit (fresh) : nDCG@10 = {rm['ndcg@10']:.5f} | "
            f"exact@1 = {100 * rm['exact@1']:.2f}% "
            f"(max |diff| vs checked-in trees = {np.max(np.abs(refit_scores - scores)):.3e})"
        )


if __name__ == "__main__":
    main()
