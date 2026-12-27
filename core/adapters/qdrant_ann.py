"""Qdrant ANN adapter (Story 3.2) — search over the amazan-products collection.

k3s-gpu tier talks to the Qdrant server over gRPC (port-forwarded
svc/qdrant 6333, or in-cluster); the cpu tier uses Qdrant's embedded mode
with a persistent local-mode storage directory built offline (Tier 1, AD-5).

Error handling contract (story AC):
  - connection refused / timeout -> retry (3x, exponential backoff), then
    degrade gracefully by returning [] (the API layer answers "couldn't
    reach the search engine" instead of crashing)
  - collection not found -> RuntimeError with a clear message pointing at
    the build_index runbook step (config error, never transient)

filter_dict maps payload fields to conditions, AND-ed together:
  - scalar            -> exact match        {"category_id": 4}
  - list of scalars   -> match-any          {"category_id": [4, 17]}
  - {"gte"/"lte"/...} -> numeric range      {"price_normalized": {"lte": 50}}

The sync QdrantClient is wrapped in asyncio.to_thread so the FastAPI event
loop never blocks on ANN I/O; switching to AsyncQdrantClient later is an
option if concurrency demands it.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from core.config import SharedConfig
from core.ports.ann import ANNPort, ScoredCandidate

logger = logging.getLogger("amazan.ann")

_RANGE_OPS = {"gt", "gte", "lt", "lte"}


def _build_retryable() -> tuple[type[BaseException], ...]:
    """Transport-level exception types that justify a retry (http + grpc)."""
    retryable: list[type[BaseException]] = []
    try:
        import grpc

        retryable.append(grpc.RpcError)
    except ImportError:
        pass
    try:
        import httpx

        retryable.extend((httpx.TransportError, httpx.TimeoutException))
    except ImportError:
        pass
    return tuple(retryable)


def _build_filter(filter_dict: dict[str, Any]):
    """Translate a payload-field dict into a Qdrant Filter (lazy model import)."""
    from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue, Range

    must: list[FieldCondition] = []
    for field, cond in filter_dict.items():
        if isinstance(cond, dict):
            unknown = set(cond) - _RANGE_OPS
            if unknown:
                raise ValueError(
                    f"filter[{field!r}]: range conditions accept {sorted(_RANGE_OPS)}, "
                    f"got {sorted(unknown)}"
                )
            must.append(FieldCondition(key=field, range=Range(**cond)))
        elif isinstance(cond, list):
            must.append(FieldCondition(key=field, match=MatchAny(any=cond)))
        else:
            must.append(FieldCondition(key=field, match=MatchValue(value=cond)))
    return Filter(must=must)


def _classify(exc: BaseException, retryable: tuple[type[BaseException], ...]) -> str:
    """Classify a search failure: 'not_found' | 'retry' | 'fatal'."""
    # Embedded/local mode raises ValueError("Collection ... not found" /
    # "... doesn't exist!" depending on client version); server mode raises
    # UnexpectedResponse with status_code=404.
    if isinstance(exc, ValueError) and (
        "not found" in str(exc).lower() or "doesn't exist" in str(exc).lower()
    ):
        return "not_found"
    if getattr(exc, "status_code", None) == 404:
        return "not_found"
    if isinstance(exc, retryable):
        return "retry"
    text = str(exc).lower()
    if "timed out" in text or "timeout" in text or "connection" in text:
        return "retry"
    return "fatal"


class QdrantAnnAdapter(ANNPort):
    """ANNPort implementation backed by a Qdrant client.

    The qdrant_client import is deferred to __init__ so importing this module
    (or core.adapters as a whole) stays light in environments without the
    qdrant package installed.
    """

    def __init__(
        self,
        config: SharedConfig,
        *,
        embedded: bool,
        retry_count: int = 3,
        retry_backoff: float = 0.5,
    ) -> None:
        self._config = config
        self._embedded = embedded
        self._retry_count = retry_count
        self._retry_backoff = retry_backoff
        self._retryable = _build_retryable()
        self._attempts = 0  # last search's attempt count (test introspection)
        if embedded:
            from qdrant_client import QdrantClient

            self._embedded_path = config.qdrant_embedded_path or ""
            if self._embedded_path:
                # Tier 1 data path: persistent local-mode storage directory
                # built by deploy/hf-spaces/build_embedded_index.py
                self._client = QdrantClient(path=self._embedded_path, prefer_grpc=False)
            else:
                self._client = QdrantClient(location=":memory:", prefer_grpc=False)
        else:
            from urllib.parse import urlparse

            from qdrant_client import QdrantClient

            self._embedded_path = ""
            # QdrantClient defaults grpc_port=6334 regardless of the URL port,
            # so a custom REST port (e.g. a second port-forward) would still
            # send gRPC to 6334. Derive it from the REST port instead using
            # the Qdrant convention (REST 6333 -> gRPC 6334).
            parsed = urlparse(config.qdrant_url)
            rest_port = parsed.port or 6333
            self._client = QdrantClient(
                url=config.qdrant_url,
                prefer_grpc=True,
                grpc_port=rest_port + 1,
                timeout=30,
            )

    # ── introspection (used by /health and tests) ────────────────────

    @property
    def mode(self) -> str:
        """Client mode: 'server' | 'embedded'."""
        return "embedded" if self._embedded else "server"

    @property
    def collection(self) -> str:
        return self._config.qdrant_collection

    @property
    def client(self):
        """Raw Qdrant client (health checks, admin, tests)."""
        return self._client

    # ── ANNPort ──────────────────────────────────────────────────────

    async def search(
        self,
        vector: list[float],
        *,
        top_k: int = 50,
        filter_dict: dict[str, Any] | None = None,
        vector_name: str = "text_dense",
    ) -> list[ScoredCandidate]:
        """Nearest-neighbour search against one named vector of the collection.

        Returns [] after exhausting retries on connection/timeout failures
        (graceful degradation); raises RuntimeError if the collection is
        missing, and lets dimension errors and other fatals propagate.
        """
        from qdrant_client.models import SearchParams

        query_filter = _build_filter(filter_dict) if filter_dict else None
        self._attempts = 0
        while True:
            self._attempts += 1
            try:
                response = await asyncio.to_thread(
                    self._client.query_points,
                    collection_name=self.collection,
                    query=vector,
                    using=vector_name,
                    limit=top_k,
                    query_filter=query_filter,
                    with_payload=True,
                    search_params=SearchParams(hnsw_ef=self._config.hnsw_ef_search),
                )
                return [
                    ScoredCandidate(
                        asin=(p.payload or {}).get("asin", str(p.id)),
                        score=float(p.score),
                        payload=dict(p.payload or {}),
                    )
                    for p in response.points
                ]
            except Exception as exc:  # classified below; fatals re-raised
                kind = _classify(exc, self._retryable)
                if kind == "not_found":
                    raise RuntimeError(
                        f"Qdrant collection '{self.collection}' not found — build it "
                        "first (Story 2.6 runbook: port-forward qdrant, run "
                        "offline/stages/build_index.py)"
                    ) from exc
                if kind == "fatal" or self._attempts > self._retry_count:
                    if kind == "retry":
                        logger.warning(
                            "ANN search failed after %d attempts (%s: %s) — "
                            "degrading to empty results",
                            self._attempts,
                            type(exc).__name__,
                            exc,
                        )
                        return []
                    raise
                backoff = self._retry_backoff * 2 ** (self._attempts - 1)
                logger.info(
                    "ANN search attempt %d/%d failed (%s: %s) — retrying in %.1fs",
                    self._attempts,
                    self._retry_count + 1,
                    type(exc).__name__,
                    exc,
                    backoff,
                )
                await asyncio.sleep(backoff)

    def close(self) -> None:
        self._client.close()

    async def check_connection(self) -> bool:
        """Startup connectivity probe (Story 3.10 fail-fast).

        Server mode: one real API call — raises on failure (the app then
        logs CRITICAL and exits; Tier 0 never serves silently degraded).
        Embedded-with-path mode: verifies the collection exists — a Tier-1
        deployment without its data directory fails at boot, not on the
        first search. Bare :memory: (tests) is trivially healthy.
        """
        if not self._embedded:
            await asyncio.to_thread(self._client.get_collections)  # raises if unreachable
            return True
        if self._embedded_path:
            collections = await asyncio.to_thread(self._client.get_collections)
            names = {c.name for c in collections.collections}
            if self.collection not in names:
                raise RuntimeError(
                    f"embedded Qdrant at {self._embedded_path!r} has no collection "
                    f"'{self.collection}' — build it with "
                    "deploy/hf-spaces/build_embedded_index.py"
                )
        return True

    # ── point lookups (Story 3.8) ────────────────────────────────────

    def _point_id(self, asin: str) -> str:
        """Point-id keying contract from build_index (Story 2.6):
        uuid5(NAMESPACE_URL, asin) — deterministic ASIN -> point id."""
        import uuid

        return str(uuid.uuid5(uuid.NAMESPACE_URL, asin))

    async def get_point(self, asin: str) -> ScoredCandidate | None:
        """Payload-only point lookup by ASIN (point-id keying: uuid5(asin))."""
        points = await asyncio.to_thread(
            self._client.retrieve,
            collection_name=self.collection,
            ids=[self._point_id(asin)],
            with_payload=True,
            with_vectors=False,  # qdrant-client 1.18: plural, both modes
        )
        if not points:
            return None
        p = points[0]
        payload = dict(p.payload or {})
        return ScoredCandidate(asin=payload.get("asin", asin), score=0.0, payload=payload)

    async def get_vector(self, asin: str, *, vector_name: str = "text_dense") -> list[float] | None:
        """One named vector of a product; None if the ASIN or that vector
        is missing (e.g. the 226 partial-image products on the image axis)."""
        points = await asyncio.to_thread(
            self._client.retrieve,
            collection_name=self.collection,
            ids=[self._point_id(asin)],
            with_payload=False,
            with_vectors=True,  # qdrant-client 1.18: plural, both modes
        )
        if not points:
            return None
        vector = points[0].vector
        if isinstance(vector, dict):  # named vectors
            raw = vector.get(vector_name)
            return [float(x) for x in raw] if raw else None
        return [float(x) for x in vector] if vector else None

    async def get_points(
        self,
        asins: list[str],
        *,
        with_payload: bool = True,
        with_vectors: bool = False,
        vector_names: tuple[str, ...] = ("text_dense", "image", "graph"),
    ) -> dict[str, tuple[ScoredCandidate, dict[str, list[float]]]]:
        """Single-round-trip batch lookup for payloads and/or named vectors."""
        if not asins:
            return {}
        unique_asins = list(dict.fromkeys(asins))
        id_to_asin = {self._point_id(a): a for a in unique_asins}
        points = await asyncio.to_thread(
            self._client.retrieve,
            collection_name=self.collection,
            ids=list(id_to_asin.keys()),
            with_payload=with_payload,
            with_vectors=list(vector_names) if with_vectors else False,
        )
        out: dict[str, tuple[ScoredCandidate, dict[str, list[float]]]] = {}
        for p in points:
            payload = dict(p.payload or {})
            asin = payload.get("asin") or id_to_asin.get(str(p.id), str(p.id))
            vecs: dict[str, list[float]] = {}
            if with_vectors and isinstance(p.vector, dict):
                for vn in vector_names:
                    raw = p.vector.get(vn)
                    if raw:
                        vecs[vn] = [float(x) for x in raw]
            out[asin] = (ScoredCandidate(asin=asin, score=0.0, payload=payload), vecs)
        return out
