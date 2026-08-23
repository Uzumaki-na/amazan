"""GET /api/v1/similar/{asin} — find-similar with axis selection (Story 3.8).

Anchors on a product and searches its named vector (FR-2.1):
  textual         -> text_dense (BGE-M3 content similarity)
  visual          -> image (CLIP visual similarity)
  bought-together -> graph (GraphSAGE co-purchase similarity)

No reranker, by design: the 2.7 evaluation showed the relevance cross-encoder
DEMOTES complementary products (−23% nDCG) — /similar IS complementary
retrieval, so results stay in ANN cosine order (same call as image queries
in 3.7).

Category scoping (FR-2.4): by default results are restricted to the anchor's
own category (leaf-level category_id from the payload). "Same or adjacent"
narrowed honestly to "same" — adjacency needs the taxonomy tree in the
online tier, which is not deployed (232-row offline artifact); rescope
documented in the story artifact. search_all=true disables scoping.

Recursive navigation (FR-2.3): every result carries a similar_link so the
UI can re-anchor the grid on any product with the same axis.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from api.deps import get_ann_port, get_config
from api.routers.search import _ann_filters, _sort_candidates, _to_product
from api.schemas import (
    AXIS_VECTOR_NAME,
    ProductOut,
    SimilarAxis,
    SimilarParams,
    SimilarResponse,
)
from core.config import SharedConfig
from core.ports.ann import ANNPort

router = APIRouter(prefix="/api/v1", tags=["similar"])


@router.get("/similar/{asin}", response_model=SimilarResponse)
async def similar(
    asin: str,
    params: SimilarParams = Depends(),
    cfg: SharedConfig = Depends(get_config),
    ann: ANNPort = Depends(get_ann_port),
) -> SimilarResponse:
    axis = params.axis or SimilarAxis(cfg.default_axis)
    vector_name = AXIS_VECTOR_NAME[axis]

    anchor_vector = await ann.get_vector(asin, vector_name=vector_name)
    if anchor_vector is None:
        # distinguish unknown ASIN from a product missing this axis' vector
        anchor_point = await ann.get_point(asin)
        if anchor_point is None:
            raise HTTPException(status_code=404, detail=f"unknown ASIN {asin!r}")
        raise HTTPException(
            status_code=404,
            detail=f"product {asin} has no {vector_name!r} vector "
            "(e.g. a dead-image product on the visual axis)",
        )

    filters = _ann_filters(params) or {}  # type: ignore[arg-type]
    if params.category_id is None and not params.search_all:
        anchor_point = await ann.get_point(asin)
        anchor_cat = anchor_point.payload.get("category_id") if anchor_point else None
        if anchor_cat is not None:
            filters["category_id"] = [str(anchor_cat)]  # default scope (FR-2.4)

    # +1 to compensate for self-exclusion below
    candidates = await ann.search(
        anchor_vector,
        top_k=params.limit + 1,
        filter_dict=filters or None,
        vector_name=vector_name,
    )
    candidates = [c for c in candidates if c.asin != asin]  # never self
    total = len(candidates)

    ranked = _sort_candidates(candidates, params.sort)[: params.limit]
    results: list[ProductOut] = []
    for c in ranked:
        product = _to_product(c)
        product.similar_link = f"/api/v1/similar/{c.asin}?axis={axis.value}&limit={params.limit}"
        results.append(product)
    return SimilarResponse(asin=asin, axis=axis, total=total, results=results)
