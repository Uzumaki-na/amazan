"""BGE-Reranker-v2-M3 RerankerPort adapter (Story 3.5).

Tier contract: GPU tier reranks the top-50 candidates in fp16 (within the
p95 <= 300ms budget); the CPU tier reranks top-20 in fp32 (k from
shared.yaml search.rerank_top_k / rerank_top_k_cpu via
SharedConfig.effective_rerank_k).

Loading-mechanism deviation from the AC (documented, not papered over):
the pinned stack (FlagEmbedding 1.4.0 + transformers 5.14.1) cannot honor
"FlagEmbedding AutoModelForRanking" — that class does not exist anywhere in
FlagEmbedding 1.4.0, and the legacy FlagReranker crashes under transformers
5.x (tokenizer.prepare_for_model removed). The adapter therefore loads the
checkpoint with transformers.AutoModelForSequenceClassification — the same
model class that mechanism wraps, and the same path already proven at scale
by the Story 2.7 evaluate.py (50k+ pairs scored on this GPU, transformers
5.14.1, fp16).

Semantics:
  - only the first top_k candidates are scored; the rest pass through
    untouched (original order and scores) after the scored block
  - candidates need payload["title"] to be scoreable; title-less candidates
    keep their ANN position/score after the scored block (the enrichment
    gap — titles live in enriched.parquet, not the Qdrant payload — is a
    Story 3.6 concern)
  - scored candidates get the cross-encoder logit as .score (sorted desc,
    high = relevant) and keep provenance in payload["ann_score"]
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace

from core.config import SharedConfig
from core.ports.ann import ScoredCandidate
from core.ports.reranker import RerankerPort

logger = logging.getLogger("amazan.reranker")


class BGERerankerAdapter(RerankerPort):
    """RerankerPort implementation backed by BAAI/bge-reranker-v2-m3."""

    def __init__(
        self,
        config: SharedConfig,
        *,
        device: str,
        dtype: str,
        batch_size: int = 32,
        max_length: int = 128,  # titles are <=~60 tokens; 128 truncates nothing
    ) -> None:
        if (device, dtype) not in {("cuda", "fp16"), ("cpu", "fp32")}:
            raise ValueError(f"unsupported tier contract: device={device}, dtype={dtype}")
        self._config = config
        self._device = device
        self._dtype = dtype
        self._batch_size = batch_size
        self._max_length = max_length
        self._tokenizer = None
        self._model = None
        self._lock = asyncio.Lock()

    # ── introspection (used by /health and tests) ────────────────────

    @property
    def device(self) -> str:
        return self._device

    @property
    def dtype(self) -> str:
        return self._dtype

    @property
    def top_k(self) -> int:
        return self._config.effective_rerank_k

    @property
    def warm(self) -> bool:
        return self._model is not None

    # ── warm-loading (Story 3.5 AC: alongside the encoders) ──────────

    async def warmup(self) -> None:
        """Eagerly load the cross-encoder; called from the app lifespan."""
        await self._ensure_model()
        logger.info(
            "reranker warm: %s on %s (%s)", self._config.reranker, self._device, self._dtype
        )

    async def _ensure_model(self):
        async with self._lock:
            if self._model is None:
                self._tokenizer, self._model = await asyncio.to_thread(self._load_model)
        return self._tokenizer, self._model

    def _load_model(self):
        # transformers path: see module docstring for the AC deviation note.
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        name = self._config.reranker
        logger.info(
            "loading %s (device=%s, fp16=%s) from HF cache...",
            name,
            self._device,
            self._dtype == "fp16",
        )
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name)
        if self._dtype == "fp16":
            model = model.half()
        return tokenizer, model.to(self._device).eval()

    # ── RerankerPort ─────────────────────────────────────────────────

    async def rerank(
        self,
        query: str,
        candidates: list[ScoredCandidate],
    ) -> list[ScoredCandidate]:
        """Re-sort the top-k candidates by query-title relevance (desc).

        Scored candidates carry the cross-encoder logit as score (higher =
        more relevant) with the original ANN score preserved in
        payload["ann_score"]; unscored candidates (no title) and candidates
        beyond top_k pass through in original order after the scored block.
        """
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not candidates:
            return []

        head = candidates[: self.top_k]
        tail = candidates[self.top_k :]

        scoreable = [c for c in head if str(c.payload.get("title") or "").strip()]
        no_title = [c for c in head if not str(c.payload.get("title") or "").strip()]
        if not scoreable:
            return head + tail  # nothing to score — pass through untouched

        _, model = await self._ensure_model()
        pairs = [[query, c.payload["title"]] for c in scoreable]
        scores = await asyncio.to_thread(self._score_pairs, pairs)

        scored = [
            replace(c, score=float(s), payload={**c.payload, "ann_score": c.score})
            for c, s in zip(scoreable, scores, strict=True)
        ]
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored + no_title + tail

    def _score_pairs(self, pairs: list[list[str]]) -> list[float]:
        import torch

        all_scores: list[float] = []
        with torch.no_grad():
            for i in range(0, len(pairs), self._batch_size):
                chunk = pairs[i : i + self._batch_size]
                inputs = self._tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                ).to(self._device)
                logits = self._model(**inputs).logits.view(-1).float()
                all_scores.extend(logits.cpu().tolist())
        return all_scores
