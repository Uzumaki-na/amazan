"""Reproduce human-judged shopping ranking results on CPU using Amazon ESCI (Apache-2.0).

Zero GPU, zero Minikube, zero local Amazan corpus required.
Downloads the official Apache-2.0 ESCI examples + products parquets directly from
amazon-science/esci-data (cached under .cache/esci/), verifies SHA-256 digests for
BOTH files (fail-closed), evaluates the checked-in 66 KB numeric tree model
(core/title_trees.json) against the word-coverage baseline, and checks exact parity
with the committed report in benchmarks/esci-public.json.

Modes:
  python scripts/repro_esci.py            # Public US ESCI test pools (standalone, verified)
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

EXAMPLES_URL = (
    "https://media.githubusercontent.com/media/amazon-science/esci-data/main/"
    "shopping_queries_dataset/shopping_queries_dataset_examples.parquet"
)
PRODUCTS_URL = (
    "https://media.githubusercontent.com/media/amazon-science/esci-data/main/"
    "shopping_queries_dataset/shopping_queries_dataset_products.parquet"
)
PRODUCTS_SHA = "25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265"
LOCAL_EXAMPLES = ROOT / "Data(amazan)/eval/esci.parquet"
LOCAL_CATALOG = ROOT / "Data(amazan)/features/enriched.parquet"
CACHE_DIR = ROOT / ".cache/esci"
EXPECTED_REPORT = ROOT / "benchmarks/esci-rank.json"
PUBLIC_REPORT = ROOT / "benchmarks/esci-public.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, expected_sha: str) -> Path:
    """Fail-closed download: always verify SHA-256 on both cached and fresh files."""
    if not expected_sha or len(expected_sha) != 64:
        raise ValueError(f"Pinned SHA-256 required for {url}")
    if dest.exists():
        actual = _sha256(dest)
        if actual != expected_sha:
            raise ValueError(
                f"Cached file checksum mismatch for {dest}: expected {expected_sha}, got {actual}"
            )
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} ...", flush=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        with urlopen(url, timeout=180) as resp, tmp.open("wb") as f:
            copyfileobj(resp, f)
        actual = _sha256(tmp)
        if actual != expected_sha:
            raise ValueError(
                f"Checksum mismatch for {url}: expected {expected_sha}, got {actual}"
            )
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def _load_examples(cache_dir: Path) -> Path:
    if LOCAL_EXAMPLES.exists():
        actual = _sha256(LOCAL_EXAMPLES)
        if actual != SHA:
            raise ValueError(
                f"Local ESCI examples checksum mismatch: expected {SHA}, got {actual}"
            )
        return LOCAL_EXAMPLES
    return _download(EXAMPLES_URL, cache_dir / "examples.parquet", expected_sha=SHA)


def _load_public_products(cache_dir: Path) -> pl.DataFrame:
    path = _download(PRODUCTS_URL, cache_dir / "products.parquet", expected_sha=PRODUCTS_SHA)
    return (
        pl.read_parquet(path, columns=["product_locale", "product_id", "product_title"])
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


def _verify_report(
    actual_counts: dict, actual_results: dict, model_sha: str, report_path: Path
) -> None:
    expected = json.loads(report_path.read_text(encoding="utf8"))
    if expected["model_sha256"] != model_sha:
        raise ValueError(f"Model hash mismatch against {report_path}")
    if expected["counts"] != actual_counts:
        raise ValueError(f"Pool counts mismatch against {report_path}")
    for key in ("token_coverage", "title_model"):
        for metric in ("ndcg@10", "exact@1"):
            np.testing.assert_allclose(
                actual_results[key][metric],
                expected["results"][key][metric],
                rtol=0,
                atol=1e-9,
            )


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
    parser.add_argument(
        "--write-report",
        type=Path,
        default=None,
        help="Write the full standalone public ESCI result JSON to this path",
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

    model_sha = _sha256(MODEL)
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

    if args.write_report is not None:
        if args.catalog or args.max_queries > 0:
            raise ValueError("--write-report requires full public-us-esci mode")
        report = {
            "examples_url": EXAMPLES_URL,
            "examples_sha256": SHA,
            "products_url": PRODUCTS_URL,
            "products_sha256": PRODUCTS_SHA,
            "model_sha256": model_sha,
            "protocol": (
                "Public US ESCI test split (Apache-2.0), at least one E and one non-E per pool, "
                "non-empty product titles. Conditional ranking on judged pools only; "
                "does not measure full-catalog retrieval recall."
            ),
            "gains": GAIN,
            "counts": counts,
            "results": result,
        }
        args.write_report.parent.mkdir(parents=True, exist_ok=True)
        args.write_report.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        print(f"  Saved report  : {args.write_report}")
    elif args.catalog and args.max_queries == 0 and EXPECTED_REPORT.exists():
        _verify_report(counts, result, model_sha, EXPECTED_REPORT)
        print("  Parity check  : PASS (exact match with benchmarks/esci-rank.json)")
    elif not args.catalog and args.max_queries == 0 and PUBLIC_REPORT.exists():
        expected = json.loads(PUBLIC_REPORT.read_text(encoding="utf8"))
        if expected["examples_sha256"] != SHA or expected["products_sha256"] != PRODUCTS_SHA:
            raise ValueError(f"Pinned dataset hash mismatch against {PUBLIC_REPORT}")
        _verify_report(counts, result, model_sha, PUBLIC_REPORT)
        print("  Parity check  : PASS (exact match with benchmarks/esci-public.json)")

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
