"""GET /api/v1/explain/{asin} — per-candidate rationale (Story 3.9, FR-3.x).

Structured, axis-aware, human-legible explanation of why a candidate was
recommended relative to an anchor product (the UI panel's data source).

Honest data-gap notes (nulls, never invented values):
  - same_brand is always null — the corpus has no brand column (2.5 rescope)
  - graph_similarity is the GRAPH-vector cosine: the GraphSAGE embedding is
    the system's learned co-purchase signal; empirical edge counts are not
    queryable online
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

from fastapi import APIRouter, Depends, HTTPException, Request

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
from core.recommendations import comparable, cosine

router = APIRouter(prefix="/api/v1", tags=["explain"])


def _payload_price(point: ScoredCandidate) -> float | None:
    value = point.payload.get("price_normalized")
    return float(value) if isinstance(value, (int, float)) else None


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
        if signals.graph_similarity is not None:
            parts.append(f"Graph co-purchase similarity ({signals.graph_similarity:.0%})")
        else:
            parts.append("No co-purchase signal")
    else:
        parts.append(
            "Textually similar"
            + (
                f" (cosine {signals.text_similarity:.3f})"
                if signals.text_similarity is not None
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
    request: Request,
    axis: SimilarAxis | None = None,
    cfg: SharedConfig = Depends(get_config),
    ann: ANNPort = Depends(get_ann_port),
    reranker: RerankerPort = Depends(get_reranker_port),
) -> ExplainResponse:
    active_axis = axis or SimilarAxis(cfg.default_axis)

    graph_vec_name = AXIS_VECTOR_NAME[SimilarAxis.bought_together]
    visual_vec_name = AXIS_VECTOR_NAME[SimilarAxis.visual]
    batch = await ann.get_points(
        [asin, anchor_asin],
        with_payload=True,
        with_vectors=True,
        vector_names=(graph_vec_name, visual_vec_name, "text_dense"),
    )
    cand_entry = batch.get(asin)
    anchor_entry = batch.get(anchor_asin)
    if cand_entry is None:
        raise HTTPException(status_code=404, detail=f"unknown candidate ASIN {asin!r}")
    if anchor_entry is None:
        raise HTTPException(status_code=404, detail=f"unknown anchor ASIN {anchor_asin!r}")
    candidate, cand_vecs = cand_entry
    anchor, anchor_vecs = anchor_entry

    same_category = anchor.payload.get("category_id") is not None and candidate.payload.get(
        "category_id"
    ) == anchor.payload.get("category_id")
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

    neighbors = request.app.state.neighbors
    if neighbors:
        for point in (anchor, candidate):
            if not point.payload.get("graph_space"):
                point.payload["graph_space"] = neighbors.space(point.asin)
    graph_cos = (
        cosine(anchor_vecs.get(graph_vec_name), cand_vecs.get(graph_vec_name))
        if comparable(anchor.payload, candidate.payload)
        else None
    )
    visual_cos = cosine(anchor_vecs.get(visual_vec_name), cand_vecs.get(visual_vec_name))

    # Only invoke the text cross-encoder when the active axis is textual.
    rerank_score: float | None = None
    if active_axis == SimilarAxis.textual:
        anchor_title = str(anchor.payload.get("title") or "").strip()
        cand_title = str(candidate.payload.get("title") or "").strip()
        if anchor_title and cand_title:
            reranked = await reranker.rerank(
                anchor_title,
                [
                    ScoredCandidate(
                        asin=asin, score=0.0, payload={"asin": asin, "title": cand_title}
                    )
                ],
            )
            rerank_score = round(reranked[0].score, 4) if reranked else None

    signals = ExplainSignals(
        text_similarity=cosine(anchor_vecs.get("text_dense"), cand_vecs.get("text_dense")),
        same_brand=None,  # no brand data in this corpus (documented)
        same_category=same_category,
        price_range=PriceRange(anchor=anchor_price, candidate=cand_price),
        budget_fit=budget_fit,
        graph_similarity=round(graph_cos, 4) if graph_cos is not None else None,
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
