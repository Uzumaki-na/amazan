"""Product discovery with scoped content axes and cross-category complements."""

from __future__ import annotations

import asyncio
from urllib.parse import quote, urlencode

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from api.deps import get_ann_port, get_config
from api.routers.search import _ann_filters, _sort_candidates, _to_product
from api.schemas import (
    AXIS_VECTOR_NAME,
    BundleResponse,
    SimilarAxis,
    SimilarParams,
    SimilarResponse,
    SortKey,
)
from core.config import SharedConfig
from core.discovery import bundle, diversify
from core.learned import load_weights, rerank
from core.neighbors import Neighbors
from core.partners import cold_rank
from core.ports.ann import ANNPort, ScoredCandidate
from core.recommendations import POOL, cosine, rank
from core.timing import timed

router = APIRouter(prefix="/api/v1", tags=["similar"])


@router.get("/similar/{asin}", response_model=SimilarResponse)
async def similar(
    asin: str,
    request: Request,
    params: SimilarParams = Query(),
    cfg: SharedConfig = Depends(get_config),
    ann: ANNPort = Depends(get_ann_port),
) -> SimilarResponse:
    axis = params.axis or SimilarAxis(cfg.default_axis)
    vector_name = AXIS_VECTOR_NAME[axis]

    hybrid = axis == SimilarAxis.bought_together
    if params.unseen_only and not hybrid:
        raise HTTPException(422, "Partner exclusion requires bought-together")
    if params.learned and params.partner_model:
        raise HTTPException(422, "Choose learned or partner_model")
    if (params.learned or params.partner_model) and not hybrid:
        raise HTTPException(422, "Learned ranking requires bought-together")
    if params.diversity and params.sort != SortKey.similarity:
        raise HTTPException(422, "Diversity requires similarity order")
    if request.app.state.demo and (
        params.learned or params.partner_model in ("listwise", "pairwise")
    ):
        raise HTTPException(503, "Trained partner models require the full catalog")
    filters = _ann_filters(params) or {}
    if params.partner_model == "listwise":
        candidates = await _listwise(ann, request.app.state, asin, filters)
    else:
        found_points = await ann.get_points(
            [asin],
            with_payload=True,
            with_vectors=True,
            vector_names=("text_dense", "graph") if hybrid else (vector_name,),
        )
        entry = found_points.get(asin)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"unknown ASIN {asin!r}")
        anchor_point, anchor_vecs = entry
        anchor_vector = anchor_vecs.get("text_dense" if hybrid else vector_name)
        if hybrid and not anchor_vector:
            raise HTTPException(404, "Missing text vector for hybrid retrieval")
        if not anchor_vector:
            raise HTTPException(
                status_code=404,
                detail=f"product {asin} has no {vector_name!r} vector "
                "(e.g. a dead-image product on the visual axis)",
            )

        if not hybrid and params.category_id is None and not params.search_all:
            anchor_cat = anchor_point.payload.get("category_id")
            if anchor_cat is not None:
                filters["category_id"] = [str(anchor_cat)]  # default scope (FR-2.4)

        if hybrid:
            candidates = await _complements(
                ann,
                request.app.state.neighbors,
                anchor_point,
                anchor_vecs,
                filters,
                learned=params.learned or params.partner_model == "pairwise",
                unseen_only=params.unseen_only,
            )
        else:
            candidates = await ann.search(
                anchor_vector,
                top_k=(POOL if params.diversity else params.limit) + 1,
                filter_dict=filters or None,
                vector_name=vector_name,
            )
    candidates = [c for c in candidates if c.asin != asin]
    total = len(candidates)
    ranked = (
        diversify(candidates, params.diversity, params.limit)
        if params.diversity
        else _sort_candidates(candidates, params.sort)[: params.limit]
    )
    query = {
        "axis": axis.value,
        "limit": params.limit,
        **params.model_dump(mode="json", exclude={"axis", "limit"}, exclude_defaults=True),
    }
    suffix = urlencode(query, doseq=True)
    results = []
    for c in ranked:
        product = _to_product(c)
        product.similar_link = f"/api/v1/similar/{quote(c.asin, safe='')}?{suffix}"
        results.append(product)
    return SimilarResponse(asin=asin, axis=axis, total=total, results=results)


@timed("listwise")
async def _listwise(ann, state, asin, filters):
    """Fetch compiled candidates in one payload lookup, or restrict by live ANN filters."""
    graph = state.neighbors
    if state.partners is None or graph is None:
        raise HTTPException(503, "Listwise partner index unavailable")
    cold = graph.degree(asin) == 0
    depth, bonus, weight = getattr(state.partners, "cold", (POOL, 0.1, 0.015))
    rows = [] if cold else state.partners.lookup(asin)
    keys = [r.asin for r in rows]
    need_vector = bool(filters) or cold
    points = await ann.get_points(
        [asin] if need_vector else [asin, *keys],
        with_payload=True,
        with_vectors=need_vector,
        vector_names=("text_dense",),
    )
    if asin not in points:
        raise HTTPException(404, detail=f"unknown ASIN {asin!r}")
    if need_vector:
        text = points[asin][1].get("text_dense")
        if not text:
            raise HTTPException(404, "Missing text vector for partner discovery")
        if not cold and not keys:
            return []
        products = await ann.search(
            text,
            top_k=depth + 1 if cold else len(keys),
            filter_dict=(filters or None) if cold else {**filters, "asin": keys},
            vector_name="text_dense",
        )
        pool = {c.asin: c for c in products if c.asin != asin}
        if cold:
            rows = cold_rank(
                {key: pool[key].score for key in list(pool)[:depth]},
                graph,
                bonus=bonus,
                weight=weight,
            )[:POOL]
    else:
        pool = {key: point for key, (point, _) in points.items() if key != asin}
    visible = (r for r in rows if r.asin in pool)
    return [
        ScoredCandidate(
            row.asin,
            row.score,
            {**pool[row.asin].payload, "evidence": {**row.evidence, "relevance_rank": i}},
        )
        for i, row in enumerate(visible, 1)
    ]


@timed("hybrid")
async def _complements(
    ann: ANNPort,
    neighbors: Neighbors | None,
    anchor: ScoredCandidate,
    vectors: dict[str, list[float]],
    filters: dict,
    *,
    learned: bool = False,
    unseen_only: bool = False,
) -> list[ScoredCandidate]:
    """Generate content and two-hop pools, then score their union in one space per model."""
    if unseen_only and neighbors is None:
        raise HTTPException(503, "Partner exclusion requires the neighborhood index")
    asin = anchor.asin
    text = vectors["text_dense"]
    space = anchor.payload.get("graph_space") or (neighbors and neighbors.space(asin))

    async def collaborative():
        if not neighbors or not space:
            return {}, []
        weights = await asyncio.to_thread(neighbors.lookup, asin, POOL)
        if not weights:
            return {}, []
        # Reuse the same index filters for both candidate sources.
        extra = await ann.search(
            text,
            top_k=POOL,
            filter_dict={**filters, "asin": list(weights)},
            vector_name="text_dense",
        )
        return weights, extra

    dense, (weights, extra) = await asyncio.gather(
        ann.search(text, top_k=POOL + 1, filter_dict=filters or None, vector_name="text_dense"),
        collaborative(),
    )
    pool = {c.asin: c for c in dense if c.asin != asin}
    pool = dict(list(pool.items())[:POOL])
    pool.update({c.asin: c for c in extra if c.asin != asin})
    if unseen_only:
        for known in neighbors.direct(asin):
            pool.pop(known, None)
    graph = {}
    if space and vectors.get("graph"):
        eligible = [
            a
            for a, c in pool.items()
            if (c.payload.get("graph_space") or (neighbors and neighbors.space(a))) == space
        ]
        if eligible:
            batch = await ann.get_points(
                eligible, with_payload=False, with_vectors=True, vector_names=("graph",)
            )
            for a, (_, vecs) in batch.items():
                value = cosine(vectors["graph"], vecs.get("graph"))
                if value is not None:
                    graph[a] = value
    text_scores = {a: c.score for a, c in pool.items()}
    model = None
    if learned:
        if neighbors is None:
            raise HTTPException(503, "Learned ranking requires the neighborhood index")
        try:
            model = load_weights()
        except (OSError, ValueError, KeyError) as exc:
            raise HTTPException(503, "Unavailable ranking model") from exc

    def ordered(graph_scores, collaborative_scores):
        base = rank(text_scores, graph_scores, collaborative_scores)
        return rerank(base, neighbors, model) if model is not None else base

    rows = ordered(graph, weights)
    # Fixed-pool counterfactuals keep candidate generation and filters constant.
    no_gnn = {r.asin: i for i, r in enumerate(ordered({}, weights), 1)}
    for i, row in enumerate(rows, 1):
        row.evidence.update(
            relevance_rank=i,
            rank_without_gnn=no_gnn[row.asin],
            rank_without_two_hop=row.evidence["dense_rank"],
        )
    return [
        ScoredCandidate(r.asin, r.score, {**pool[r.asin].payload, "evidence": r.evidence})
        for r in rows
    ]


@router.get("/bundle/{asin}", response_model=BundleResponse)
async def make_bundle(
    asin: str,
    request: Request,
    budget_cents: int = Query(gt=0, le=100_000_000),
    max_items: int = Query(default=3, ge=1, le=8),
    ann: ANNPort = Depends(get_ann_port),
):
    """Choose distinct add-on categories under a USD budget excluding the anchor."""
    batch = await ann.get_points([asin], with_vectors=True, vector_names=("text_dense", "graph"))
    if asin not in batch or not batch[asin][1].get("text_dense"):
        raise HTTPException(404, "Missing anchor or text vector")
    anchor, vectors = batch[asin]
    pool = await _complements(ann, request.app.state.neighbors, anchor, vectors, {})
    spent, chosen = await asyncio.to_thread(
        bundle, pool, budget_cents, max_items, anchor.payload.get("category_id")
    )
    items = []
    for c, cost in chosen:
        product = _to_product(c)
        product.price = cost / 100
        items.append(product)
    return BundleResponse(
        asin=asin, budget_cents=budget_cents, estimated_total_cents=spent, items=items
    )
