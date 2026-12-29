"""Frozen case studies. Scores and graph features are observations, not causal attributions."""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/showcase", tags=["Precomputed listwise recommendations"])
data = json.loads(Path(__file__).with_suffix(".json").read_bytes())
cases = data["cases"]
categories = sorted({row["category"] for row in cases.values()})


@router.get("")
def overview():
    """Start here for reproducible examples from the trained model."""
    return {
        "mode": "Precomputed full-graph predictions. No live inference or product identifiers.",
        "anchors": len(cases),
        "categories": categories,
        "example": f"/showcase/{next(iter(cases))}?budget_cents=9000",
        "provenance": {k: v for k, v in data.items() if k != "cases"},
        "method": "Up to 32 anchors per graph category with at least ten unseen candidates. "
        "Text baseline sorts the retained pool by text similarity. Scores are not probabilities.",
        "evidence": "Text and image similarity, Adamic-Adar and proposal rank. "
        "Features describe the pair, not the contribution of each feature to the score.",
        "budget": "Synthetic USD prices. Up to three items in model order.",
    }


@router.get("/anchors")
def anchors(
    category: str | None = Query(None, max_length=80),
    offset: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=50),
):
    """Browse by exact category from the overview."""
    matches = [
        {"anchor": k, "category": r["category"]}
        for k, r in cases.items()
        if category is None or r["category"].casefold() == category.casefold()
    ]
    return {"total": len(matches), "items": matches[offset : offset + limit]}


@router.get("/{anchor}")
def recommendations(anchor: str, budget_cents: int = Query(9000, ge=0, le=1000000)):
    """Compare the trained list with text order and try a synthetic budget."""
    if anchor not in cases:
        raise HTTPException(404, "Unknown anchor. Browse /showcase/anchors.")
    case = cases[anchor]
    ranked = []
    bundle = []
    spent = 0
    for row in case["ranked"]:
        price = 500 + (int(row["product"][1:]) * 7919) % 5500
        ranked.append({**row, "illustrative_cents": price})
        if len(bundle) < 3 and spent + price <= budget_cents:
            spent += price
            bundle.append(row["product"])
    return {
        "anchor": anchor,
        "precomputed": True,
        **case,
        "ranked": ranked,
        "illustrative_bundle": {
            "items": bundle,
            "total_cents": spent,
            "budget_cents": budget_cents,
        },
    }
