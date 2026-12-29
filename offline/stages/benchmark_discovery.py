"""Evaluate category coverage and budget compliance via the live API."""

import json
from pathlib import Path
from statistics import mean

import httpx
import numpy as np

from core.neighbors import Neighbors
from offline.stages.neighbors import DATA


def measure(client, anchors):
    categories = [[], []]
    counts = []
    costs = []
    for a in anchors:
        for i, strength in enumerate((0, 1)):
            params = {
                "axis": "bought-together",
                "learned": True,
                "limit": 10,
                "diversity": strength,
            }
            results = (
                client.get(f"/api/v1/similar/{a}", params=params)
                .raise_for_status()
                .json()["results"]
            )
            if len(results) != 10 or len({p["asin"] for p in results}) != 10:
                raise ValueError("Expected ten unique results")
            categories[i].append(
                len({p["category_id"] for p in results if p["category_id"] is not None})
            )
        kit = (
            client.get(f"/api/v1/bundle/{a}", params={"budget_cents": 10000})
            .raise_for_status()
            .json()
        )
        items = kit["items"]
        if (
            len(items) > 3
            or len({p["category_id"] for p in items}) != len(items)
            or any(p["asin"] == a for p in items)
        ):
            raise ValueError("Invalid bundle")
        total = sum(round(p["price"] * 100) for p in items)
        if total > 10000 or total != kit["estimated_total_cents"]:
            raise ValueError("Budget violation")
        counts.append(len(items))
        costs.append(total)
    return {
        "protocol": "Live full graph, seed 42, learned top 10, fixed-policy add-ons under USD 100",
        "anchors": len(counts),
        "categories_default": mean(categories[0]),
        "categories_diverse": mean(categories[1]),
        "three_item_bundles": counts.count(3),
        "empty_bundles": counts.count(0),
        "mean_items": mean(counts),
        "max_total_cents": max(costs),
    }


if __name__ == "__main__":
    graph = Neighbors(DATA / "graph/neighbors-full.npz", split="full")
    anchors = np.random.default_rng(42).choice(graph.ids, 50, replace=False).astype(str)
    with httpx.Client(base_url="http://127.0.0.1:8765", timeout=60, trust_env=False) as client:
        result = measure(client, anchors)
    print(result)
    Path("benchmarks/discovery.json").write_text(json.dumps(result, indent=2) + chr(10))
