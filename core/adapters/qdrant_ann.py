"""Qdrant ANN adapter (Story 3.2) — search over the amazan-products collection.

k3s-gpu tier talks to the Qdrant server over gRPC (port-forwarded
svc/qdrant 6333, or in-cluster); the cpu tier uses Qdrant's embedded mode
with a persistent local-mode storage directory built offline (Tier 1, AD-5).

Error handling contract (story AC):
  - connection refused / timeout -> retry (3x, exponential backoff), then
    raise IndexUnavailable for the service. Standalone search callers can
    retain the legacy empty-list fallback.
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
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from typing import Any

from core.adapters.batching import BusyError
from core.config import SharedConfig
from core.ports.ann import ANNPort, IndexUnavailable, ScoredCandidate
from core.timing import count, current, timed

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
    code = getattr(exc, "code", None)
    status = getattr(code(), "name", None) if callable(code) else None
    if status == "NOT_FOUND":
        return "not_found"
    if status in {"INVALID_ARGUMENT", "PERMISSION_DENIED", "UNAUTHENTICATED"}:
        return "fatal"
    if isinstance(exc, (ConnectionError, TimeoutError, *retryable)):
        return "retry"
    text = str(exc).lower()
    if "timed out" in text or "timeout" in text or "connection" in text:
        return "retry"
    return "fatal"


def verify_vectors(vectors, expected):
    """The scoring code requires named, cosine-normalized vectors of known dimensions."""
    from qdrant_client.models import Distance

    for name, size in expected.items():
        if (
            not isinstance(vectors, dict)
            or name not in vectors
            or vectors[name].size != size
            or vectors[name].distance != Distance.COSINE
        ):
            raise ValueError(f"Incompatible vector {name}")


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
        raise_on_unavailable: bool = False,
        retry_backoff: float = 0.5,
    ) -> None:
        self._config = config
        self._embedded = embedded
        self._workers = (
            ThreadPoolExecutor(config.qdrant_max_searches, thread_name_prefix="ann")
            if config.qdrant_max_searches
            else None
        )
        self._pending = 0
        self._retry_count = retry_count
        self._raise_on_unavailable = raise_on_unavailable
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

    async def _submit_query(self, fn, kwargs):
        """Isolate HNSW work from the shared model/lookup thread pool."""
        if self._pending >= self._config.qdrant_max_searches + self._config.qdrant_max_waiting:
            count("ann_rejected")
            raise BusyError("Vector search queue full")
        self._pending += 1
        queued = perf_counter()

        def search():
            started = perf_counter()
            return started - queued, fn(collection_name=self.collection, **kwargs)

        try:
            wait, result = await asyncio.get_running_loop().run_in_executor(self._workers, search)
            trace = current.get()
            if trace:
                trace.seconds["ann_queue"] += wait
            return result
        finally:
            self._pending -= 1

    async def _call(self, fn, *, search=False, collection=None, **kwargs):
        # A collaborative request can run two searches on this instance concurrently.
        for attempt in range(self._retry_count + 1):
            self._attempts = attempt + 1  # diagnostics only
            try:
                if search and self._workers:
                    return await self._submit_query(fn, kwargs)
                return await asyncio.to_thread(
                    fn, collection_name=collection or self.collection, **kwargs
                )
            except Exception as exc:
                kind = _classify(exc, self._retryable)
                if kind == "not_found":
                    if self._raise_on_unavailable:
                        count("index_unavailable")
                        raise IndexUnavailable("Vector index unavailable") from exc
                    raise RuntimeError(
                        f"Qdrant collection '{self.collection}' not found. "
                        "Please build it first with offline/stages/build_index.py"
                    ) from exc
                if kind != "retry":
                    raise
                if attempt == self._retry_count:
                    count("index_unavailable")
                    raise IndexUnavailable("Vector index unavailable") from exc
                count("index_retries")
                await asyncio.sleep(self._retry_backoff * 2**attempt)

    @timed("ann")
    async def search(
        self,
        vector: list[float],
        *,
        top_k: int = 50,
        filter_dict: dict[str, Any] | None = None,
        vector_name: str = "text_dense",
    ) -> list[ScoredCandidate]:
        """Search one named vector with a request-local retry budget."""
        from qdrant_client.models import SearchParams

        try:
            if not self._embedded:
                from core.adapters.qdrant_wire import query

                return await self._call(
                    query,
                    search=True,
                    stub=self._client.grpc_points,
                    vector=vector,
                    using=vector_name,
                    limit=top_k,
                    ef=self._config.hnsw_ef_search,
                    filters=_build_filter(filter_dict) if filter_dict else None,
                )
            response = await self._call(
                self._client.query_points,
                search=True,
                query=vector,
                using=vector_name,
                limit=top_k,
                query_filter=_build_filter(filter_dict) if filter_dict else None,
                with_payload=True,
                search_params=SearchParams(hnsw_ef=self._config.hnsw_ef_search),
            )
        except IndexUnavailable:
            if self._raise_on_unavailable:
                raise
            logger.warning("ANN search exhausted retries, returning no candidates")
            return []
        return [
            ScoredCandidate(
                asin=(p.payload or {}).get("asin", str(p.id)),
                score=float(p.score),
                payload=dict(p.payload or {}),
            )
            for p in response.points
        ]

    def close(self) -> None:
        if self._workers:
            self._workers.shutdown(wait=True, cancel_futures=True)
        self._client.close()

    async def check_connection(self) -> bool:
        """Startup connectivity probe (Story 3.10 fail-fast).

        Server mode: one real API call — raises on failure (the app then
        logs CRITICAL and exits; Tier 0 never serves silently degraded).
        Embedded-with-path mode: verifies the collection exists — a Tier-1
        deployment without its data directory fails at boot, not on the
        first search. Unseeded in-memory containers can boot for fixtures
        but explicitly report that they are not ready.
        """
        try:
            info = await asyncio.to_thread(self._client.get_collection, self.collection)
        except Exception as exc:
            if self._embedded and _classify(exc, self._retryable) == "not_found":
                if not self._embedded_path:
                    return False
                raise RuntimeError(
                    f"Embedded index missing {self.collection}. "
                    "Run deploy/hf-spaces/build_embedded_index.py"
                ) from exc
            raise
        verify_vectors(
            info.config.params.vectors,
            {
                "text_dense": self._config.text_dense_dims,
                "image": self._config.image_dims,
                "graph": self._config.graph_dims,
            },
        )
        if self._config.qdrant_graph_collection:
            separate = await asyncio.to_thread(
                self._client.get_collection, self._config.qdrant_graph_collection
            )
            verify_vectors(separate.config.params.vectors, {"graph": self._config.graph_dims})
            counts = await asyncio.gather(
                *(
                    asyncio.to_thread(self._client.count, name, exact=True)
                    for name in (self.collection, self._config.qdrant_graph_collection)
                )
            )
            if counts[0].count != counts[1].count or separate.status.value != "green":
                raise ValueError("Incomplete graph release")
        if not info.points_count:
            raise ValueError("Empty vector index")
        return True

    def _point_id(self, asin: str) -> str:
        """Point-id keying contract from build_index (Story 2.6):
        uuid5(NAMESPACE_URL, asin) — deterministic ASIN -> point id."""
        import uuid

        return str(uuid.uuid5(uuid.NAMESPACE_URL, asin))

    async def get_point(self, asin: str) -> ScoredCandidate | None:
        """Payload-only point lookup by ASIN (point-id keying: uuid5(asin))."""
        points = await self._call(
            self._client.retrieve,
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
        if vector_name == "graph" and self._config.qdrant_graph_collection:
            result = await self.get_points(
                [asin], with_payload=False, with_vectors=True, vector_names=("graph",)
            )
            return result[asin][1]["graph"] if asin in result else None
        points = await self._call(
            self._client.retrieve,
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

    @timed("points")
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
        if not self._embedded and with_payload and not with_vectors:
            from core.adapters.qdrant_wire import retrieve

            return await self._call(retrieve, stub=self._client.grpc_points, keys=id_to_asin)
        names = list(vector_names) if with_vectors else []
        extra = self._config.qdrant_graph_collection if "graph" in names else ""
        if extra:
            names.remove("graph")

        async def fetch(collection, payload, vectors):
            return await self._call(
                self._client.retrieve,
                collection=collection,
                ids=list(id_to_asin),
                with_payload=payload,
                with_vectors=vectors or False,
            )

        if extra and (names or with_payload):
            points, graph = await asyncio.gather(
                fetch(self.collection, with_payload, names), fetch(extra, False, ["graph"])
            )
            overlay = {p.id: p.vector or {} for p in graph}
            for record in points:
                if not overlay.get(record.id, {}).get("graph"):
                    raise IndexUnavailable("Missing refreshed graph vector")
                record.vector = {**(record.vector or {}), "graph": overlay[record.id]["graph"]}
        elif extra:
            points = await fetch(extra, False, ["graph"])
        else:
            points = await fetch(self.collection, with_payload, names)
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
