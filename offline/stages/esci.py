"""Re-score judged US shopping pools with local titles. Amazon ESCI, Apache-2.0."""

import argparse
import asyncio
import json
import re
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import polars as pl

from core.partners import checksum
from offline.stages.neighbors import DATA
from offline.stages.partner_metrics import DISCOUNTS, ci

SOURCE = "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/shopping_queries_dataset_examples.parquet"
SHA = "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a"
EXAMPLES = DATA / "eval/esci.parquet"
CATALOG = DATA / "features/enriched.parquet"
GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def verify(path, fetch=False):
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
        try:
            with urlopen(SOURCE, timeout=120) as response, tmp.open("wb") as dest:
                copyfileobj(response, dest)
            verify(tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    elif checksum(path) != SHA:
        raise ValueError("Unexpected ESCI source checksum")


def extract(examples, products, *, split="test"):
    us = (
        examples.filter(pl.col("product_locale") == "us")
        .select("split", "query_id", "query", "product_id", "esci_label")
        .unique()
    )
    if (
        sum(us.null_count().row(0))
        or not set(us["esci_label"]) <= GAIN.keys()
        or us.select("query_id", "product_id").is_duplicated().any()
    ):
        raise ValueError("Ambiguous judgments or split")
    joined = us.join(products, left_on="product_id", right_on="asin", validate="m:1")
    ambiguous = (
        us.select("query_id", "query", "split")
        .unique()
        .group_by("query_id")
        .len()
        .filter(pl.col("len") > 1)
    )
    if split not in {"train", "test"}:
        raise ValueError("Invalid ESCI split")
    test = joined.join(ambiguous, on="query_id", how="anti").filter(
        (pl.col("split") == split) & (pl.col("title").str.strip_chars() != "")
    )
    exact = pl.col("esci_label") == "E"
    pools = test.filter(exact.any().over("query_id") & (~exact).any().over("query_id")).sort(
        "query_id", "product_id"
    )
    if not pools.height:
        raise ValueError("No discriminative test pools")
    return pools, dict(
        excluded_ambiguous_ids=len(ambiguous),
        us_pairs=len(us),
        matched_pairs=len(joined),
        **{f"matched_{split}_with_title": len(test)},
        scored_pairs=len(pools),
        queries=pools["query_id"].n_unique(),
        labels=pools["esci_label"].value_counts().sort("esci_label").to_dicts(),
    )


def overlap(query, title):
    terms = set(re.findall(r"\w+", query.casefold()))
    return len(terms.intersection(re.findall(r"\w+", title.casefold()))) / max(1, len(terms))


def evaluate(pools, scores, *, policy="bge"):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(pools),) or not np.isfinite(scores).all():
        raise ValueError("Invalid reranker output")
    values = {"token_coverage": [], policy: []}
    for group in pools.with_columns(score=scores).partition_by("query_id"):
        gains = np.array([GAIN[k] for k in group["esci_label"]])
        dc = DISCOUNTS[: len(group)]
        ideal = np.sort(gains)[::-1][:10] @ dc
        coverage = [overlap(q, t) for q, t in group.select("query", "title").iter_rows()]
        for key, logits in [("token_coverage", coverage), (policy, group["score"])]:
            order = np.argsort(-np.asarray(logits), kind="stable")
            values[key].append([gains[order[:10]] @ dc / ideal, float(gains[order[0]] == 1)])
    delta = np.array(values[policy]) - np.array(values["token_coverage"])
    return {
        **{
            k: dict(zip(("ndcg@10", "exact@1"), np.mean(v, axis=0).tolist(), strict=True))
            for k, v in values.items()
        },
        "paired_ndcg_delta": float(delta[:, 0].mean()),
        "ci95": ci(delta[:, 0]),
    }


def run(fetch):
    import torch

    from core.adapters.reranker import BGERerankerAdapter
    from core.config import SharedConfig

    verify(EXAMPLES, fetch)
    pools, counts = extract(
        pl.read_parquet(EXAMPLES), pl.read_parquet(CATALOG, columns=["asin", "title"])
    )
    print(counts, flush=True)
    config = SharedConfig.create()
    gpu = torch.cuda.is_available() and config.serving_backend != "onnx"
    model = BGERerankerAdapter(
        config, device="cuda" if gpu else "cpu", dtype="fp16" if gpu else "fp32"
    )
    asyncio.run(model.warmup())
    pairs = pools.select("query", "title").rows()
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
    scores = np.empty(len(pairs))
    scores[order] = model._score([pairs[i] for i in order])
    report = dict(
        source=SOURCE,
        sha256=SHA,
        catalog_sha256=checksum(CATALOG),
        model=config.reranker,
        checkpoint_sha256=model.checkpoint_sha256,
        dtype=model.dtype,
        protocol="US test, exact ASIN, local titles, at least one E and one non-E per pool. "
        "ASIN tie break. Conditional reranking only.",
        gains=GAIN,
        counts=counts,
        results=evaluate(pools, scores),
    )
    print(report["results"])
    Path("benchmarks/esci.json").write_text(json.dumps(report, indent=2, allow_nan=False) + chr(10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    run(parser.parse_args().fetch)
