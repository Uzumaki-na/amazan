"""Fit a small shopping title scorer on ESCI train using only query and title features."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from core.partners import checksum
from core.title_rank import MODEL, features, predict, tokens
from offline.stages.esci import CATALOG, EXAMPLES, GAIN, SHA, evaluate, extract, verify


def export(model):
    """Convert numeric trees, then check all test predictions against sklearn before publishing."""
    trees = []
    for (predictor,) in model._predictors:
        trees.append(
            [
                [float(node["value"])]
                if node["is_leaf"]
                else [
                    int(node["feature_idx"]),
                    float(node["num_threshold"]),
                    int(node["left"]),
                    int(node["right"]),
                ]
                for node in predictor.nodes
            ]
        )
    return {"base": float(model._baseline_prediction.item()), "trees": trees}


def separate(train, test):
    # Exclude spelling/case/punctuation variants that normalize to a test query.
    held = {" ".join(tokens(q)) for q in test["query"].unique()}
    keep = [q for q in train["query"].unique() if " ".join(tokens(q)) not in held]
    return train.filter(pl.col("query").is_in(keep))


def matrix(frame):
    return np.asarray([features(q, t) for q, t in frame.select("query", "title").iter_rows()])


def run():
    import sklearn
    from sklearn.ensemble import HistGradientBoostingRegressor

    verify(EXAMPLES)
    examples = pl.read_parquet(EXAMPLES)
    products = pl.read_parquet(CATALOG, columns=["asin", "title"])
    train, _ = extract(examples, products, split="train")
    test, counts = extract(examples, products)
    del examples, products
    train = separate(train, test)
    model = HistGradientBoostingRegressor(
        max_leaf_nodes=15, max_iter=100, l2_regularization=1, random_state=42, early_stopping=False
    )
    model.fit(matrix(train), [GAIN[k] for k in train["esci_label"]])
    x = matrix(test)
    portable = export(model)
    scores = np.array([predict(row, portable) for row in x])
    np.testing.assert_allclose(scores, model.predict(x), rtol=0, atol=1e-12)
    tmp = MODEL.with_suffix(".tmp")
    tmp.write_bytes(
        (json.dumps(portable, allow_nan=False, separators=(",", ":")) + chr(10)).encode()
    )
    tmp.replace(MODEL)
    report = dict(
        source_sha256=SHA,
        model_sha256=checksum(MODEL),
        catalog_sha256=checksum(CATALOG),
        sklearn=sklearn.__version__,
        protocol="ESCI train, disjoint normalized queries. Judged pools only.",
        training_pairs=len(train),
        training_queries=train["query_id"].n_unique(),
        counts=counts,
        results=evaluate(test, scores, policy="title_model"),
    )
    print(report["results"])
    Path("benchmarks/esci-rank.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + chr(10)
    )


if __name__ == "__main__":
    run()
