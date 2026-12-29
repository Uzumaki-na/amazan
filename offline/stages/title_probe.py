"""Known-item proxy and shuffled judgment pool. Never infer relevance for other items."""

import json
import random
import re
from math import log2
from pathlib import Path

import httpx
import polars as pl

from offline.stages.review_pool import QUERIES, collect

DATA = Path(__file__).resolve().parents[2] / "Data(amazan)"


def sample(catalog, n=280):
    rng = random.Random(42)
    selected = {}
    for i in rng.sample(range(len(catalog)), min(len(catalog), n * 5)):
        asin, title = catalog.row(i)
        terms = re.findall(r"[a-z0-9]+", (title or "").lower())
        if len(terms) < 10:
            continue
        query = " ".join(terms[:5])
        if query not in QUERIES:
            selected.setdefault(query, asin)
        if len(selected) == n:
            return selected
    raise ValueError("Insufficient unique titles")


def probe(client, targets, budgets=(8, 50)):
    totals = {k: [] for k in budgets}

    def observe(q, budget, items):
        if q in targets:
            rank = next((i for i, p in enumerate(items, 1) if p["asin"] == targets[q]), 0)
            totals[budget].append(rank)

    cases = list(collect(client, [*QUERIES, *targets], observe, budgets=budgets))
    report = {
        "protocol": "First five alphanumeric title tokens, seed 42, source ASIN only",
        "queries": len(targets),
        "review_queries": len(cases),
        "candidates": sum(len(c["items"]) for c in cases),
    }
    for k, ranks in totals.items():
        report[str(k)] = {
            "hit@1": ranks.count(1) / len(ranks),
            "hit@10": sum(bool(r) for r in ranks) / len(ranks),
            "ndcg@10": sum(1 / log2(1 + r) for r in ranks if r) / len(ranks),
        }
    return cases, report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--lookup", action="store_true")
    lookup = parser.parse_args().lookup
    path = DATA / "eval" / ("lookup-queue.json" if lookup else "review-queue.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError("Preserve completed reviews before regenerating the pool")
    targets = sample(pl.read_parquet(DATA / "features/enriched.parquet", columns=["asin", "title"]))
    with httpx.Client(base_url="http://127.0.0.1:8765", timeout=60, trust_env=False) as client:
        cases, report = probe(client, targets, (0, "lexical") if lookup else (8, 50))
    with path.open("x", encoding="utf8") as f:
        json.dump(cases, f, indent=2)
    output = Path("benchmarks/title-lookup.json" if lookup else "benchmarks/title-probe.json")
    output.write_text(json.dumps(report, indent=2) + chr(10))
    print(report)
