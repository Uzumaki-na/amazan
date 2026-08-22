"""BGE-Reranker-v2-M3 RerankerPort adapter skeleton (Story 3.1 wiring).

Tier contract: GPU tier reranks the top-50 candidates in fp16; the CPU tier
reranks top-20 in fp32 (k comes from shared.yaml search.rerank_top_k /
rerank_top_k_cpu via SharedConfig.effective_rerank_k). Scoring itself lands
in Story 3.5.
"""

from __future__ import annotations

from core.config import SharedConfig
from core.ports.ann import ScoredCandidate
from core.ports.reranker import RerankerPort


class BGERerankerAdapter(RerankerPort):
    """RerankerPort implementation backed by BAAI/bge-reranker-v2-m3."""

    def __init__(self, config: SharedConfig, *, device: str, dtype: str) -> None:
        if (device, dtype) not in {("cuda", "fp16"), ("cpu", "fp32")}:
            raise ValueError(f"unsupported tier contract: device={device}, dtype={dtype}")
        self._config = config
        self._device = device
        self._dtype = dtype

    @property
    def device(self) -> str:
        return self._device

    @property
    def dtype(self) -> str:
        return self._dtype

    @property
    def top_k(self) -> int:
        return self._config.effective_rerank_k

    async def rerank(
        self,
        query: str,
        candidates: list[ScoredCandidate],
    ) -> list[ScoredCandidate]:
        raise NotImplementedError("Story 3.5: cross-encoder reranking")
