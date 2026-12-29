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

DW-2 serving_backend: when SharedConfig.serving_backend == "onnx" (env
SERVING_BACKEND) and CPU tier, scoring runs through the parity-gated int8
ORT graph (Pearson 1.000 vs torch on export probes; 2273MB -> 570MB on
disk). The dtype introspection label becomes "onnx_int8".

Semantics:
  - only the first top_k candidates are scored; the rest pass through
    untouched (original order and scores) after the scored block
  - candidates need payload["title"] to be scoreable; title-less candidates
    keep their ANN position/score after the scored block
  - scored candidates get the cross-encoder logit as .score (sorted desc,
    high = relevant) and keep provenance in payload["ann_score"]
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from pathlib import Path

from core.adapters.batching import Batcher
from core.adapters.model_files import local_transformers_model
from core.config import SharedConfig
from core.config.stage_models import verify_reranker
from core.ports.ann import ScoredCandidate
from core.ports.reranker import RerankerPort
from core.timing import timed

logger = logging.getLogger("amazan.reranker")

_ONNX_DIR = Path(__file__).resolve().parents[2] / "Data(amazan)" / "models" / "onnx"


class _TorchScorer:
    """Eager torch cross-encoder scorer (original Story 3.5 path)."""

    label = "bge-reranker torch"

    def __init__(self, tokenizer, model) -> None:
        self.tokenizer = tokenizer
        self.model = model

    def score(self, pairs: list[list[str]], *, max_length: int, batch_size: int) -> list[float]:
        import torch

        scores: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(pairs), batch_size):
                chunk = pairs[i : i + batch_size]
                inputs = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.model.device)
                logits = self.model(**inputs).logits.view(-1).float()
                scores.extend(logits.cpu().tolist())
        return scores


class _OrtScorer:
    """int8 ONNX graph scorer — parity-gated at export time."""

    label = "bge-reranker onnx(int8)"

    def __init__(self, name: str) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
        self.session = ort.InferenceSession(
            str(_ONNX_DIR / "reranker-int8.onnx"), providers=["CPUExecutionProvider"]
        )

    def score(self, pairs: list[list[str]], *, max_length: int, batch_size: int) -> list[float]:
        scores: list[float] = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i : i + batch_size]
            inputs = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="np",
            )
            logits = self.session.run(
                None,
                {
                    "input_ids": inputs["input_ids"].astype(np.int64),
                    "attention_mask": inputs["attention_mask"].astype(np.int64),
                },
            )[0]
            scores.extend(logits.reshape(-1).tolist())
        return scores


import numpy as np  # noqa: E402  (used by _OrtScorer above)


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
        if config.serving_backend == "onnx":
            # DW-2: int8 ORT graph replaces eager torch (CPU tier semantics).
            if device != "cpu":
                raise ValueError("serving_backend=onnx is a CPU-tier runtime")
            self._device, self._dtype = "cpu", "onnx_int8"
        self._batch_size = batch_size
        self._max_length = max_length
        self._batch = Batcher(128, cache_size=config.rerank_cache_size, name="rerank")
        self._scorer = None
        self.checkpoint_sha256 = None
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
        return self._scorer is not None

    # ── warm-loading (Story 3.5 AC: alongside the encoders) ──────────

    async def warmup(self) -> None:
        """Eagerly load the cross-encoder; called from the app lifespan."""
        scorer = await self._ensure_scorer()
        logger.info("reranker warm: %s (%s)", scorer.label, self._dtype)

    async def _ensure_scorer(self):
        async with self._lock:
            if self._scorer is None:
                self._scorer = await asyncio.to_thread(self._load_scorer)
        return self._scorer

    def _load_scorer(self):
        name = local_transformers_model(self._config.serving_model_dir, self._config.reranker)
        if self._config.serving_backend == "onnx":
            return _OrtScorer(name)
        self.checkpoint_sha256 = verify_reranker(Path(name), self._config.reranker)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        logger.info(
            "loading %s (device=%s, fp16=%s)...",
            name,
            self._device,
            self._dtype == "fp16",
        )
        tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(name, local_files_only=True)
        if self._dtype == "fp16":
            model = model.half()
        return _TorchScorer(tokenizer, model.to(self._device).eval())

    # ── RerankerPort ─────────────────────────────────────────────────

    def _score(self, items):
        scores = self._scorer.score(
            [list(item) for item in items], max_length=self._max_length, batch_size=self._batch_size
        )
        if not np.isfinite(scores).all():
            raise ValueError("Invalid cross-encoder scores")
        return scores

    @timed("rerank")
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

        await self._ensure_scorer()
        pairs = [(query, c.payload["title"]) for c in scoreable]
        scores = await self._batch.submit(self._score, pairs)

        scored = [
            replace(c, score=float(s), payload={**c.payload, "ann_score": c.score})
            for c, s in zip(scoreable, scores, strict=True)
        ]
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored + no_title + tail
