"""Build a blinded review queue, then export completed judgments for evaluation."""

import argparse
import json
import random
from pathlib import Path

import httpx

from core.tests._bench_p95_3_10 import QUERIES


def options(query, budget):
    if budget == "lexical":
        return {"query": query, "lexical": True, "rerank_k": 0}
    return {"query": query, "rerank_k": int(budget)}


def collect(client, queries, observe=None, *, budgets=(8, 50)):
    rng = random.Random(42)
    for i, q in enumerate(queries):
        pool = {}
        for budget in budgets:
            data = client.post("/api/v1/search", json=options(q, budget)).raise_for_status().json()
            results = ([data["found"]] if data["found"] else []) + data["similar"]
            if observe is not None:
                observe(q, budget, results[:10])
            for item in results[:10]:
                pool[item["asin"]] = {
                    "asin": item["asin"],
                    "title": item["title"],
                    "relevant": None,
                }
        items = list(pool.values())
        rng.shuffle(items)
        yield {"id": f"text-{i:03d}", "query": q, "items": items}


def export(cases, budget):
    rows = []
    for case in cases:
        if not case["items"] or any(type(p["relevant"]) is not bool for p in case["items"]):
            raise ValueError(f"Unfinished review: {case['id']}")
        relevant = [p["asin"] for p in case["items"] if p["relevant"]]
        rows.append(
            {
                "id": case["id"],
                "request": options(case["query"], budget),
                "relevant": relevant,
                "judged_empty": not relevant,
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--reviewed", type=Path)
    parser.add_argument("--budget", choices=["0", "8", "50", "lexical"], default="50")
    parser.add_argument("--queries", type=Path)
    args = parser.parse_args()
    if args.reviewed:
        data = export(json.loads(args.reviewed.read_text(encoding="utf8")), args.budget)
        content = "".join(json.dumps(row) + chr(10) for row in data)
    else:
        queries = args.queries.read_text(encoding="utf8").splitlines() if args.queries else QUERIES
        with httpx.Client(base_url="http://127.0.0.1:8765", timeout=60, trust_env=False) as client:
            content = json.dumps(list(collect(client, queries)), indent=2)
    with args.output.open("x", encoding="utf8") as f:
        f.write(content)
