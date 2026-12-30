"""Measure judged search relevance and confidence coverage on a local JSONL set."""

import argparse
import base64
import json
from collections import defaultdict
from math import log2
from pathlib import Path

import httpx


def evaluate(rows, client, root, *, observations=None):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        if row["id"] in seen:
            raise ValueError("Duplicate case ID")
        seen.add(row["id"])
        req = dict(row["request"])
        if "image_file" in row:
            image = (root / row["image_file"]).resolve()
            if not image.is_relative_to(root.resolve()):
                raise ValueError("Image must be in the dataset directory")
            req["image"] = base64.b64encode(image.read_bytes()).decode()
        if req.get("sort", "similarity") != "similarity":
            raise ValueError("Evaluate relevance order only")
        mode = "text" if req.get("query") else "image"
        if req.get("query") and (req.get("image") or req.get("image_url")):
            mode = "joint"
        truth = set(row["relevant"])
        if not truth and not row.get("judged_empty"):
            raise ValueError("Supply at least one judged relevant ASIN")
        body = client.post("/api/v1/search", json=req).raise_for_status().json()
        ranking = ([body["found"]] if body["found"] else []) + body["similar"]
        hits = [p["asin"] in truth for p in ranking[:10]]
        dcg = sum(int(hit) / log2(i + 2) for i, hit in enumerate(hits))
        ideal = sum(1 / log2(i + 2) for i in range(min(10, len(truth))))
        if observations is not None and hits:
            observations[mode].append((body["confidence"], int(hits[0])))
        groups[mode].append(
            (
                dcg / ideal if ideal else 0.0,
                bool(hits and hits[0]),
                body["confidence"] if hits else -1,
            )
        )
    if not groups:
        raise ValueError("No judgments supplied")
    result = {}
    for mode, cases in groups.items():
        curve = []
        for cut in range(0, 101, 5):
            accepted = [hit for _, hit, score in cases if score >= cut / 100]
            curve.append(
                {
                    "threshold": cut / 100,
                    "coverage": len(accepted) / len(cases),
                    "precision": sum(accepted) / len(accepted) if accepted else None,
                }
            )
        result[mode] = {
            "queries": len(cases),
            "ndcg@10": sum(c[0] for c in cases) / len(cases),
            "hit@1": sum(c[1] for c in cases) / len(cases),
            "confidence_curve": curve,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", type=Path)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.cases.read_text(encoding="utf8").splitlines()
        if line.strip()
    ]
    with httpx.Client(base_url="http://127.0.0.1:8765", timeout=60, trust_env=False) as client:
        print(json.dumps(evaluate(rows, client, args.cases.parent), indent=2))
