"""POST /api/v1/search — text-query search (Story 3.6, FR-1.1/1.3/4.x).

Flow (AC): free text → BGE-M3 encode → ANN search text_dense (filters
pre-rerank) → rerank top-k → confidence gate → sorted response.

Confidence semantics: the top-1 ANN cosine similarity clamped to [0, 1] —
a bounded, calibrated retrieval signal. When it is below
`search.confidence_threshold` (shared.yaml), `found` is replaced by a
`shortlist` for disambiguation (FR-1.3). Note the reranker reorders the
final list (relevance logit, unbounded); confidence stays an ANN-space
measure by design.

Reranking here follows the Story 2.7 finding: the relevance reranker
belongs on text /search; /similar (3.8) bypasses it — it demotes
complementary products (−23% nDCG).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from api.deps import get_ann_port, get_config, get_encoder_port, get_reranker_port
from api.schemas import ProductOut, SearchRequest, SearchResponse, SortKey
from core.config import SharedConfig
from core.ports.ann import ANNPort, ScoredCandidate
from core.ports.encoder import EncoderPort
from core.ports.reranker import RerankerPort

router = APIRouter(prefix="/api/v1", tags=["search"])

SHORTLIST_SIZE = 8  # disambiguation candidates when below the confidence gate


def _ann_filters(req: SearchRequest) -> dict | None:
    """Translate request filters into an ANN filter_dict (AND-ed).

    category_id is stringified: taxonomy category ids are stored as keyword
    strings in the Qdrant payload ('104', not 104).
    """
    filters: dict = {}
    if req.category_id is not None:
        ids = req.category_id if isinstance(req.category_id, list) else [req.category_id]
        filters["category_id"] = [str(i) for i in ids]
    price: dict = {}
    if req.price_min is not None:
        price["gte"] = req.price_min
    if req.price_max is not None:
        price["lte"] = req.price_max
    if price:
        filters["price_normalized"] = price
    if req.min_stars is not None:
        filters["stars"] = {"gte": req.min_stars}
    if req.isBestSeller is not None:
        filters["isBestSeller"] = req.isBestSeller
    return filters or None


def _payload_number(candidate: ScoredCandidate, key: str) -> float | None:
    value = candidate.payload.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _sort_candidates(candidates: list[ScoredCandidate], sort: SortKey) -> list[ScoredCandidate]:
    """Sort the final ranked list (FR-4.4); None values always sort last."""

    def none_last(key: str, descending: bool) -> list[ScoredCandidate]:
        return sorted(
            candidates,
            key=lambda c: (
                _payload_number(c, key) is None,
                -(_payload_number(c, key) or 0.0)
                if descending
                else (_payload_number(c, key) or 0.0),
            ),
        )

    match sort:
        case SortKey.similarity:
            return candidates  # already score-ordered
        case SortKey.price_asc:
            return none_last("price_normalized", descending=False)
        case SortKey.price_desc:
            return none_last("price_normalized", descending=True)
        case SortKey.review_count:
            return none_last("reviews", descending=True)
        case SortKey.popularity:
            return none_last("boughtInLastMonth", descending=True)
    return candidates


def _to_product(c: ScoredCandidate) -> ProductOut:
    p = c.payload
    return ProductOut(
        asin=c.asin,
        title=p.get("title"),
        price=_payload_number(c, "price_normalized"),
        image_url=p.get("imgUrl"),
        category_id=p.get("category_id"),
        category=p.get("category_name"),
        score=round(c.score, 6),
        ann_score=round(p["ann_score"], 6)
        if isinstance(p.get("ann_score"), (int, float))
        else None,
        stars=_payload_number(c, "stars"),
        reviews=int(p["reviews"]) if isinstance(p.get("reviews"), (int, float)) else None,
        is_best_seller=p.get("isBestSeller"),
        bought_in_last_month=(
            int(p["boughtInLastMonth"])
            if isinstance(p.get("boughtInLastMonth"), (int, float))
            else None
        ),
    )


@router.post("/search", response_model=SearchResponse)
async def search(
    req: SearchRequest,
    cfg: SharedConfig = Depends(get_config),
    ann: ANNPort = Depends(get_ann_port),
    encoder: EncoderPort = Depends(get_encoder_port),
    reranker: RerankerPort = Depends(get_reranker_port),
) -> SearchResponse:
    try:
        vector = await encoder.encode_text(req.query)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    candidates = await ann.search(
        vector,
        top_k=req.top_k,
        filter_dict=_ann_filters(req),
        vector_name="text_dense",
    )
    total = len(candidates)  # candidate pool before rerank (AC)

    ranked = await reranker.rerank(req.query, candidates) if candidates else []
    ranked = _sort_candidates(ranked, req.sort)

    confidence = max(0.0, min(1.0, candidates[0].score)) if candidates else 0.0
    products = [_to_product(c) for c in ranked]

    if candidates and confidence >= cfg.confidence_threshold:
        found, similar = products[0], products[1:]
        shortlist: list[ProductOut] = []
    else:
        found, shortlist, similar = None, products[:SHORTLIST_SIZE], products

    return SearchResponse(
        found=found,
        confidence=round(confidence, 4),
        shortlist=shortlist,
        similar=similar,
        total=total,
    )
