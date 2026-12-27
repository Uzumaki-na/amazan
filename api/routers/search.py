"""POST /api/v1/search — text (3.6) and image (3.7) query search.

Text flow (AC 3.6): free text → BGE-M3 encode → ANN search text_dense
(filters pre-rerank) → rerank top-k → confidence gate → sorted response.

Image flow (AC 3.7): image bytes or image_url → CLIP ViT-B/16 encode → ANN
search image vector → confidence gate → sorted response. Deviation from the
AC letter, documented: the reranker is a TEXT cross-encoder — an image query
has no query text to rerank against, so image results stay in ANN cosine
order. That is also empirically supported: Story 2.7 showed the relevance
reranker demotes complementary/similarity-style results (see eval_report.md).

When both `query` and `image`/`image_url` are provided, text wins (text is
the primary search mode per UX-DRs).

Confidence semantics: the top-1 ANN cosine similarity clamped to [0, 1] —
a bounded, calibrated retrieval signal. When it is below
`search.confidence_threshold` (shared.yaml), `found` is replaced by a
`shortlist` for disambiguation (FR-1.3).

Reranking on text search follows the Story 2.7 finding: the relevance
reranker belongs on text /search; /similar (3.8) bypasses it.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

import httpx
from fastapi import APIRouter, Depends, HTTPException

from api.deps import get_ann_port, get_config, get_encoder_port, get_reranker_port
from api.schemas import ProductOut, SearchRequest, SearchResponse, SortKey
from core.config import SharedConfig
from core.ports.ann import ANNPort, ScoredCandidate
from core.ports.encoder import EncoderPort
from core.ports.reranker import RerankerPort

router = APIRouter(prefix="/api/v1", tags=["search"])

SHORTLIST_SIZE = 8  # disambiguation candidates when below the confidence gate
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # AC 3.7: decoded payload cap -> 413
IMAGE_FETCH_TIMEOUT = 15.0  # AC 3.7: image_url fetch timeout (seconds)
MAX_IMAGE_REDIRECTS = 5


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
        infos = await asyncio.to_thread(
            socket.getaddrinfo, host, port, type=socket.SOCK_STREAM
        )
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
    """Input triage -> (vector, vector_name, rerank_query).

    Text wins when both text and image are provided (UX-DRs). Image queries
    carry no rerank query (see module docstring for the deviation note).
    """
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


@router.post("/search", response_model=SearchResponse)
async def search(
    req: SearchRequest,
    cfg: SharedConfig = Depends(get_config),
    ann: ANNPort = Depends(get_ann_port),
    encoder: EncoderPort = Depends(get_encoder_port),
    reranker: RerankerPort = Depends(get_reranker_port),
) -> SearchResponse:
    vector, vector_name, rerank_query = await _resolve_input(req, encoder)

    candidates = await ann.search(
        vector,
        top_k=req.top_k,
        filter_dict=_ann_filters(req),
        vector_name=vector_name,
    )
    total = len(candidates)  # candidate pool before rerank (AC)

    ranked = (
        await reranker.rerank(rerank_query, candidates)
        if candidates and rerank_query is not None
        else candidates
    )
    best_match = ranked[0] if ranked else None
    display_ranked = _sort_candidates(ranked, req.sort)

    confidence = max(0.0, min(1.0, candidates[0].score)) if candidates else 0.0
    if candidates and confidence >= cfg.confidence_threshold and best_match is not None:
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
    )
