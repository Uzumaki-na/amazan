"""ANNPort — abstract interface for approximate-nearest-neighbour search."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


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
