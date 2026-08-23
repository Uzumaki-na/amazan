"""GET /api/v1/explain/{asin} — per-candidate rationale (Story 3.9, FR-3.x).

Structured, axis-aware, human-legible explanation of why a candidate was
recommended relative to an anchor product (the UI panel's data source).

Honest data-gap notes (nulls, never invented values):
  - same_brand is always null — the corpus has no brand column (2.5 rescope)
  - bought_together_frequency is the GRAPH-vector cosine: the GraphSAGE
    embedding is the system's learned co-purchase signal; true edge counts
    are not queryable online
  - category_match is leaf-level (same/different); hierarchy paths and
    graded adjacency would need the taxonomy tree online (same rescope as
    3.8's "adjacent" narrowing)
  - any signal whose underlying vector/field is missing (e.g. the 226
    partial-image products) is null, per the AC

Axis-aware summary (FR-3.2): the active axis leads the sentence — visual
axis leads with visual similarity, bought-together with the co-purchase
signal, textual with the textual match.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from api.deps import get_ann_port, get_config, get_reranker_port
from api.schemas import (
    AXIS_VECTOR_NAME,
    BudgetFit,
    CategoryMatch,
    ExplainResponse,
    ExplainSignals,
    PriceRange,
    SimilarAxis,
)
from core.config import SharedConfig
from core.ports.ann import ANNPort, ScoredCandidate
from core.ports.reranker import RerankerPort

router = APIRouter(prefix="/api/v1", tags=["explain"])


def _payload_price(point: ScoredCandidate) -> float | None:
    value = point.payload.get("price_normalized")
    return float(value) if isinstance(value, (int, float)) else None


async def _axis_cosine(
    ann: ANNPort, anchor_asin: str, cand_asin: str, vector_name: str
) -> float | None:
    """Cosine between two products' named vectors; None if either is missing."""
    a = await ann.get_vector(anchor_asin, vector_name=vector_name)
    c = await ann.get_vector(cand_asin, vector_name=vector_name)
    if not a or not c:
        return None
    dot = sum(x * y for x, y in zip(a, c, strict=True))
    return max(0.0, min(1.0, dot))  # cosine of unit vectors; clamp display noise


def _summary(
    axis: SimilarAxis,
    category_match: CategoryMatch,
    signals: ExplainSignals,
) -> str:
    """Human-legible one-liner, axis-led (FR-3.2/3.3)."""
    parts: list[str] = []
    if axis == SimilarAxis.visual:
        if signals.visual_similarity is not None:
            parts.append(f"Visually similar ({signals.visual_similarity:.0%})")
        else:
            parts.append("Visual similarity unavailable")
    elif axis == SimilarAxis.bought_together:
        if signals.bought_together_frequency is not None:
            parts.append(f"Frequently bought together ({signals.bought_together_frequency:.0%})")
        else:
            parts.append("No co-purchase signal")
    else:
        parts.append(
            "Textually similar"
            + (
                f" (relevance {signals.rerank_score:.1f})"
                if signals.rerank_score is not None
                else ""
            )
        )
    if signals.same_category:
        parts.append(f"same category ({category_match.name})")
    if signals.budget_fit is not None and signals.budget_fit.percent_under > 0:
        parts.append(f"{signals.budget_fit.percent_under}% under the anchor's price")
    return ", ".join(parts) + "."


@router.get("/explain/{asin}", response_model=ExplainResponse)
async def explain(
    asin: str,
    anchor_asin: str,
    axis: SimilarAxis | None = None,
    cfg: SharedConfig = Depends(get_config),
    ann: ANNPort = Depends(get_ann_port),
    reranker: RerankerPort = Depends(get_reranker_port),
) -> ExplainResponse:
    active_axis = axis or SimilarAxis(cfg.default_axis)

    candidate = await ann.get_point(asin)
    anchor = await ann.get_point(anchor_asin)
    if candidate is None:
        raise HTTPException(status_code=404, detail=f"unknown candidate ASIN {asin!r}")
    if anchor is None:
        raise HTTPException(status_code=404, detail=f"unknown anchor ASIN {anchor_asin!r}")

    same_category = candidate.payload.get("category_id") == anchor.payload.get("category_id")
    category_match = CategoryMatch(
        name=candidate.payload.get("category_name"),
        score=1.0 if same_category else 0.0,
    )

    anchor_price, cand_price = _payload_price(anchor), _payload_price(candidate)
    budget_fit = None
    if anchor_price is not None and cand_price is not None and anchor_price > 0:
        budget_fit = BudgetFit(
            percent_under=int(round((anchor_price - cand_price) / anchor_price * 100))
        )

    graph_cos = await _axis_cosine(
        ann, anchor_asin, asin, AXIS_VECTOR_NAME[SimilarAxis.bought_together]
    )
    visual_cos = await _axis_cosine(ann, anchor_asin, asin, AXIS_VECTOR_NAME[SimilarAxis.visual])

    rerank_score: float | None = None
    anchor_title = str(anchor.payload.get("title") or "").strip()
    cand_title = str(candidate.payload.get("title") or "").strip()
    if anchor_title and cand_title:
        reranked = await reranker.rerank(
            anchor_title,
            [ScoredCandidate(asin=asin, score=0.0, payload={"asin": asin, "title": cand_title})],
        )
        rerank_score = round(reranked[0].score, 4) if reranked else None

    signals = ExplainSignals(
        same_brand=None,  # no brand data in this corpus (documented)
        same_category=same_category,
        price_range=PriceRange(anchor=anchor_price, candidate=cand_price),
        budget_fit=budget_fit,
        bought_together_frequency=round(graph_cos, 4) if graph_cos is not None else None,
        visual_similarity=round(visual_cos, 4) if visual_cos is not None else None,
        rerank_score=rerank_score,
    )
    return ExplainResponse(
        asin=asin,
        anchor_asin=anchor_asin,
        axis=active_axis,
        category_match=category_match,
        signals=signals,
        summary=_summary(active_axis, category_match, signals),
    )
