"""ANNPort — abstract interface for approximate-nearest-neighbour search."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class IndexUnavailable(RuntimeError):
    """Transient vector index outage. The caller can retry later."""


@dataclass
class ScoredCandidate:
    """A single ANN result with its payload."""

    asin: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)


class ANNPort(ABC):
    """Port for vector similarity search.

    Implementations: Qdrant (server), Qdrant (embedded), FAISS.
    """

    @abstractmethod
    async def search(
        self,
        vector: list[float],
        *,
        top_k: int = 50,
        filter_dict: dict[str, Any] | None = None,
        vector_name: str = "text_dense",
    ) -> list[ScoredCandidate]:
        """Search the ANN index for the nearest neighbours of *vector*.

        Args:
            vector: The query embedding.
            top_k: Number of candidates to return.
            filter_dict: Optional payload filters (e.g. {"category_id": 42}).
            vector_name: Which named vector to search against.

        Returns:
            Ranked list of ScoredCandidate, highest-score first.
        """
        ...

    # Point lookups (Story 3.8): concrete defaults so existing port fakes
    # keep working; adapters that back /similar override both.
    async def get_point(self, asin: str) -> ScoredCandidate | None:
        """Payload-only point lookup by ASIN; None if the ASIN is unknown."""
        raise NotImplementedError("get_point is not implemented by this adapter")

    async def get_vector(self, asin: str, *, vector_name: str = "text_dense") -> list[float] | None:
        """One named vector of a product by ASIN; None if ASIN or vector missing."""
        raise NotImplementedError("get_vector is not implemented by this adapter")

    async def get_points(
        self,
        asins: list[str],
        *,
        with_payload: bool = True,
        with_vectors: bool = False,
        vector_names: tuple[str, ...] = ("text_dense", "image", "graph"),
    ) -> dict[str, tuple[ScoredCandidate, dict[str, list[float]]]]:
        """Batch lookup returning {asin: (ScoredCandidate, {vector_name: vec})}.

        Default implementation falls back to get_point/get_vector so existing
        port fakes stay compatible; adapters override this for a single round-trip.
        """
        out: dict[str, tuple[ScoredCandidate, dict[str, list[float]]]] = {}
        for asin in asins:
            point = await self.get_point(asin)
            if point is None:
                continue
            vecs: dict[str, list[float]] = {}
            if with_vectors:
                for vn in vector_names:
                    v = await self.get_vector(asin, vector_name=vn)
                    if v is not None:
                        vecs[vn] = v
            out[asin] = (point, vecs)
        return out
