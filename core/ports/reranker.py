"""RerankerPort — abstract interface for cross-encoder re-ranking."""

from abc import ABC, abstractmethod

from core.ports.ann import ScoredCandidate


class RerankerPort(ABC):
    """Port for cross-encoder re-ranking of ANN candidates.

    Implementation: BGE-Reranker-v2-M3 (FlagEmbedding).
    """

    @abstractmethod
    async def rerank(
        self,
        query: str,
        candidates: list[ScoredCandidate],
    ) -> list[ScoredCandidate]:
        """Re-rank candidates by query-candidate relevance.

        Args:
            query: The original search query.
            candidates: Top-N candidates from ANN search.

        Returns:
            Candidates re-sorted by relevance (highest first).
        """
        ...
