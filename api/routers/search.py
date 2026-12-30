"""Text, image and weighted joint search. Confidence is retrieval similarity."""

from __future__ import annotations

import asyncio
import base64
import binascii
import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request

from api.deps import get_ann_port, get_config, get_encoder_port, get_reranker_port
from api.schemas import ProductOut, SearchRequest, SearchResponse, SimilarParams, SortKey
from core.adapters.batching import BusyError
from core.config import SharedConfig
from core.lexical import search_titles, title_match
from core.ports.ann import ANNPort, ScoredCandidate
from core.ports.encoder import EncoderPort
from core.ports.reranker import RerankerPort
from core.recommendations import cosine
from core.timing import count, timed
from core.title_rank import score_title

router = APIRouter(prefix="/api/v1", tags=["search"])

SHORTLIST_SIZE = 8  # disambiguation candidates when below the confidence gate
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # AC 3.7: decoded payload cap -> 413
IMAGE_FETCH_TIMEOUT = 15.0  # AC 3.7: image_url fetch timeout (seconds)
MAX_IMAGE_REDIRECTS = 5


def _ann_filters(req: SearchRequest | SimilarParams) -> dict | None:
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
        evidence=p.get("evidence"),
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


def _decode_b64_image(b64: str) -> bytes:
    """base64 -> raw bytes; 400 on invalid base64, 413 over the 10MB cap."""
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"invalid base64 image payload: {exc}")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"image payload exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB "
            f"(got {len(raw) / (1024 * 1024):.1f} MB)",
        )
    return raw


def _is_disallowed_ip(raw_ip: str) -> bool:
    """True for loopback, private, link-local, multicast, reserved, or metadata IPs."""
    ip = ipaddress.ip_address(raw_ip)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    )


async def _validate_public_http_url(url: str) -> None:
    """Ensure url is http(s) and resolves exclusively to public global IPs."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise HTTPException(status_code=400, detail="image_url must be an http(s) URL")
    host = parts.hostname
    port = parts.port or (443 if parts.scheme == "https" else 80)

    # Fast check for IP literals before invoking DNS
    try:
        if _is_disallowed_ip(host):
            raise HTTPException(
                status_code=400,
                detail="image_url points to a disallowed internal or reserved address",
            )
        return
    except ValueError:
        pass

    try:
        infos = await asyncio.to_thread(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"could not resolve image_url host ({type(exc).__name__}: {exc})",
        ) from exc
    if not infos:
        raise HTTPException(status_code=400, detail="image_url host did not resolve")
    for info in infos:
        addr = info[4][0]
        if _is_disallowed_ip(addr):
            raise HTTPException(
                status_code=400,
                detail="image_url points to a disallowed internal or reserved address",
            )


async def _fetch_image_bytes(url: str) -> bytes:
    """Fetch image_url safely (SSRF-guarded, per-hop redirect checks, streaming size cap)."""
    current = url
    try:
        async with httpx.AsyncClient(follow_redirects=False, timeout=IMAGE_FETCH_TIMEOUT) as client:
            for _ in range(MAX_IMAGE_REDIRECTS + 1):
                await _validate_public_http_url(current)
                async with client.stream("GET", current) as resp:
                    if resp.is_redirect:
                        loc = resp.headers.get("location")
                        if not loc:
                            raise HTTPException(
                                status_code=400, detail="image_url redirect missing Location header"
                            )
                        current = urljoin(current, loc)
                        continue
                    resp.raise_for_status()
                    cl_header = resp.headers.get("content-length")
                    if cl_header and cl_header.isdigit() and int(cl_header) > MAX_IMAGE_BYTES:
                        raise HTTPException(
                            status_code=413, detail="fetched image exceeds the 10 MB cap"
                        )
                    buf = bytearray()
                    async for chunk in resp.aiter_bytes():
                        buf.extend(chunk)
                        if len(buf) > MAX_IMAGE_BYTES:
                            raise HTTPException(
                                status_code=413, detail="fetched image exceeds the 10 MB cap"
                            )
                    return bytes(buf)
            raise HTTPException(status_code=400, detail="image_url exceeded maximum redirects")
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=400, detail=f"could not fetch image_url ({type(exc).__name__}: {exc})"
        ) from exc


async def _resolve_input(
    req: SearchRequest, encoder: EncoderPort
) -> tuple[list[float], str, str | None]:
    if req.query is not None:
        try:
            vector = await encoder.encode_text(req.query)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return vector, "text_dense", req.query

    if req.image is not None:
        image_bytes = _decode_b64_image(req.image)
    else:
        image_bytes = await _fetch_image_bytes(req.image_url or "")
    try:
        vector = await encoder.encode_image(image_bytes)
    except ValueError as exc:  # corrupt/unsupported/too-large from the 3.4 adapter
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return vector, "image", None


async def _joint(req: SearchRequest, encoder: EncoderPort, ann: ANNPort) -> list[ScoredCandidate]:
    # Each modality contributes candidates. Score both signals for every candidate,
    # including products missing from one of the approximate top-k lists.
    async def retrieve(single):
        vector, name, _ = await _resolve_input(single, encoder)
        pool = await ann.search(
            vector, top_k=req.top_k, filter_dict=_ann_filters(req), vector_name=name
        )
        return vector, pool

    (text, words), (image, pictures) = await asyncio.gather(
        retrieve(req), retrieve(req.model_copy(update={"query": None}))
    )
    pool = {c.asin: c for c in words + pictures}
    scores = [{c.asin: c.score for c in group} for group in (words, pictures)]
    missing = list(scores[0].keys() ^ scores[1].keys())
    if missing:
        batch = await ann.get_points(
            missing, with_payload=False, with_vectors=True, vector_names=("text_dense", "image")
        )
        for asin, (_, vectors) in batch.items():
            for values, name, query in zip(
                scores, ("text_dense", "image"), (text, image), strict=True
            ):
                if asin not in values:
                    values[asin] = cosine(query, vectors.get(name)) or 0.0
    w = req.image_weight or 0.5
    results = []
    for a, c in pool.items():
        t, v = scores[0].get(a, 0.0), scores[1].get(a, 0.0)
        evidence = {"text": t, "image": v, "image_weight": w}
        results.append(ScoredCandidate(a, (1 - w) * t + w * v, {**c.payload, "evidence": evidence}))
    return sorted(results, key=lambda c: (-c.score, c.asin))[: req.top_k]


def _rank_titles(query, rows, limit):
    for candidate in rows:
        title = candidate.payload.get("title")
        candidate.payload["evidence"]["title_score"] = score_title(query, title) if title else -1.0
    return sorted(rows, key=lambda c: (-c.payload["evidence"]["title_score"], c.asin))[:limit]


@timed("title_search")
async def _with_titles(req: SearchRequest, ann: ANNPort, vector: list[float], title_index):
    if not title_index.is_file():
        raise HTTPException(503, "Build the title index with python -m offline.stages.lexical")
    filters = _ann_filters(req) or {}

    async def titles():
        depth = max(50, req.top_k) if (req.title_lookup or req.title_model) else req.top_k
        ids = await asyncio.to_thread(search_titles, title_index, req.query, depth)
        if req.title_lookup or req.title_model:
            phrases = await asyncio.to_thread(
                search_titles, title_index, req.query, depth, phrase=True
            )
            ids = list(dict.fromkeys(phrases + ids))
        if not ids:
            return []
        matches = await ann.search(vector, top_k=len(ids), filter_dict={**filters, "asin": ids})
        lookup = {c.asin: c for c in matches}
        return [lookup[a] for a in ids if a in lookup]

    dense, lexical = await asyncio.gather(
        ann.search(vector, top_k=req.top_k, filter_dict=filters or None), titles()
    )
    positions = {}
    for name, group in (("dense_rank", dense), ("bm25_rank", lexical)):
        for i, c in enumerate(group, 1):
            positions.setdefault(c.asin, {})[name] = i
    union = {c.asin: c for c in lexical + dense}
    rows = []
    for a, c in union.items():
        evidence = positions[a]
        evidence["rrf"] = sum(1 / (60 + i) for i in evidence.values())
        evidence["text"] = c.score
        if req.title_lookup:
            evidence["title_match"] = title_match(req.query, c.payload.get("title") or "")
        rows.append(ScoredCandidate(a, c.score, {**c.payload, "evidence": evidence}))
    if req.title_model:
        return await asyncio.to_thread(_rank_titles, req.query, rows, req.top_k)
    if req.title_lookup:
        return sorted(
            rows,
            key=lambda c: (
                -c.payload["evidence"]["title_match"],
                -c.payload["evidence"]["rrf"],
                c.asin,
            ),
        )[: req.top_k]
    # Keep original cosine for the winner gate and cross-encoder provenance.
    return sorted(rows, key=lambda c: (-c.payload["evidence"]["rrf"], c.asin))[: req.top_k]


@router.post("/search", response_model=SearchResponse)
async def search(
    request: Request,
    req: SearchRequest,
    cfg: SharedConfig = Depends(get_config),
    ann: ANNPort = Depends(get_ann_port),
    encoder: EncoderPort = Depends(get_encoder_port),
    reranker: RerankerPort = Depends(get_reranker_port),
) -> SearchResponse:
    if req.image_url and request.app.state.demo:
        raise HTTPException(422, "Use a base64 upload in the offline demo")
    if req.query and (req.image or req.image_url):
        candidates = await _joint(req, encoder, ann)
        rerank_query = None
    else:
        vector, vector_name, rerank_query = await _resolve_input(req, encoder)
        if req.title_lookup or req.title_model:
            rerank_query = None
        if req.lexical or req.title_lookup or req.title_model:
            candidates = await _with_titles(req, ann, vector, request.app.state.title_index)
        else:
            candidates = await ann.search(
                vector, top_k=req.top_k, filter_dict=_ann_filters(req), vector_name=vector_name
            )
    total = len(candidates)  # candidate pool before rerank (AC)

    budget = len(candidates) if req.rerank_k is None else min(req.rerank_k, len(candidates))
    ranked = candidates
    degraded = []
    if budget and rerank_query is not None:
        try:
            ranked = await reranker.rerank(rerank_query, candidates[:budget]) + candidates[budget:]
        except BusyError:
            raise
        except (OSError, RuntimeError):
            count("reranker_fallback")
            degraded.append("reranker")
    best_match = ranked[0] if ranked else None
    display_ranked = _sort_candidates(ranked, req.sort)

    scores = {c.asin: c.score for c in candidates}
    confidence = max(0.0, min(1.0, scores.get(best_match.asin, 0.0))) if best_match else 0.0
    threshold = cfg.confidence_threshold
    if req.image or req.image_url:
        override = cfg.joint_threshold if req.query else cfg.image_threshold
        if override is not None:
            threshold = override
    if candidates and confidence >= threshold and best_match is not None:
        found = _to_product(best_match)
        similar = [_to_product(c) for c in display_ranked if c.asin != best_match.asin]
        shortlist: list[ProductOut] = []
    else:
        products = [_to_product(c) for c in display_ranked]
        found, shortlist, similar = None, products[:SHORTLIST_SIZE], products

    return SearchResponse(
        found=found,
        confidence=round(confidence, 4),
        shortlist=shortlist,
        similar=similar,
        total=total,
        degraded=degraded,
    )
