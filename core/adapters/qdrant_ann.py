"""Qdrant ANN adapter — tier-switched client construction (Story 3.1 wiring).

k3s-gpu tier talks to the Qdrant server over gRPC (port-forwarded
svc/qdrant 6333, or in-cluster); the hf-spaces-cpu tier uses Qdrant's
embedded in-memory mode with a pre-loaded snapshot (Tier 1, AD-5).

Search semantics — payload filters, named-vector handling, retries,
degradation — land in Story 3.2. The constructor is real so the DI wiring
(tier selection, client mode) is exercised and observable from /health.
"""

from __future__ import annotations

from typing import Any

from core.config import SharedConfig
from core.ports.ann import ANNPort, ScoredCandidate


class QdrantAnnAdapter(ANNPort):
    """ANNPort implementation backed by a Qdrant client.

    The qdrant_client import is deferred to __init__ so importing this module
    (or core.adapters as a whole) stays light in environments without the
    qdrant package installed.
    """

    def __init__(self, config: SharedConfig, *, embedded: bool) -> None:
        self._config = config
        self._embedded = embedded
        if embedded:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(location=":memory:", prefer_grpc=False)
        else:
            from qdrant_client import QdrantClient

            # url= accepts the full scheme; prefer_grpc upgrades to gRPC.
            self._client = QdrantClient(url=config.qdrant_url, prefer_grpc=True, timeout=30)

    @property
    def mode(self) -> str:
        """Client mode for /health introspection: 'server' | 'embedded'."""
        return "embedded" if self._embedded else "server"

    @property
    def collection(self) -> str:
        return self._config.qdrant_collection

    async def search(
        self,
        vector: list[float],
        *,
        top_k: int = 50,
        filter_dict: dict[str, Any] | None = None,
        vector_name: str = "text_dense",
    ) -> list[ScoredCandidate]:
        raise NotImplementedError("Story 3.2: Qdrant search (filters, named vectors, retries)")

    def close(self) -> None:
        self._client.close()
