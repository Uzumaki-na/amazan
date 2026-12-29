"""Compare title policies on unseen ASINs and query strings using the live API."""

import hashlib
import json
import random
import re
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from offline.stages.title_probe import DATA, QUERIES, sample

POLICIES = {
    "dense": {"rerank_k": 0},
    "bm25": {"lexical": True, "rerank_k": 0},
    "phrase": {"title_lookup": True},
}


def fresh(catalog, n=120):
    previous = sample(catalog)
    excluded = set(previous.values())
    seen = set(previous) | set(QUERIES)
    rng = random.Random(2027)
    cases = []
    for i in rng.sample(range(len(catalog)), min(len(catalog), n * 10)):
        asin, title = catalog.row(i)
        tokens = re.findall(r"[a-z0-9]+", (title or "").lower())
        if asin in excluded or len(tokens) < 12:
            continue
        start = 0 if len(cases) % 2 == 0 else rng.randint(2, len(tokens) - 6)
        q = " ".join(tokens[start : start + 5])
        if q in seen:
            continue
        seen.add(q)
        cases.append(("prefix" if start == 0 else "interior", q, asin))
        if len(cases) == 2 * n:
            return cases
    raise ValueError("Insufficient fresh titles")


def compare(client, cases):
    rows = []
    for kind, q, asin in cases:
        scores = {}
        for policy, opts in POLICIES.items():
            body = (
                client.post("/api/v1/search", json={"query": q, **opts}).raise_for_status().json()
            )
            items = ([body["found"]] if body["found"] else []) + body["similar"]
            if policy == "phrase" and (not items or "title_match" not in items[0]["evidence"]):
                raise ValueError("Start the updated API")
            pos = next((i for i, p in enumerate(items[:10], 1) if p["asin"] == asin), 0)
            scores[policy] = [int(pos == 1), int(pos > 0), 1 / np.log2(pos + 1) if pos else 0]
        rows.append((kind, scores))
    report = {
        "protocol": "Five tokens from distinct titles, seed 2027. Source ASIN only.",
        "queries": len(cases),
        "sample_sha256": hashlib.sha256(json.dumps(cases).encode()).hexdigest(),
    }
    for group in ("prefix", "interior", "all"):
        subset = [s for k, s in rows if group == "all" or group == k]
        result = {}
        for policy in POLICIES:
            result[policy] = dict(
                zip(
                    ["hit@1", "hit@10", "ndcg@10"],
                    np.mean([s[policy] for s in subset], 0).tolist(),
                    strict=True,
                )
            )
        diff = [s["phrase"][2] - s["bm25"][2] for s in subset]
        means = np.random.default_rng(42).choice(diff, (2000, len(diff))).mean(1)
        result["paired_ndcg_gain_ci95"] = np.percentile(means, [2.5, 97.5]).tolist()
        report[group] = result
    return report


if __name__ == "__main__":
    cases = fresh(pl.read_parquet(DATA / "features/enriched.parquet", columns=["asin", "title"]))
    with httpx.Client(base_url="http://127.0.0.1:8765", timeout=60, trust_env=False) as client:
        report = compare(client, cases)
    print(report)
    Path("benchmarks/fresh-lookup.json").write_text(json.dumps(report, indent=2) + chr(10))
