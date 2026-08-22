"""Multimodal EncoderPort — BGE-M3 (text) + CLIP ViT-B/16 (image) (AD-3).

One port covers both modalities. The tier fixes device and dtype:
  k3s-gpu       BGE-M3 fp16 on cuda   (latency target ~30-80ms/query, 3.3 AC)
  hf-spaces-cpu BGE-M3 fp32 on cpu    (honestly slower, expect ~2-4x GPU)

Text encoding (Story 3.3) uses FlagEmbedding's BGEM3FlagModel — the same
loading mechanism as the offline embed_text stage, so query vectors and
corpus vectors come from identical code. Dense output is L2-normalized by
FlagEmbedding; the adapter verifies the norm and only renormalizes when the
check fails (mirrors the offline stage's precision note).

Models load lazily on first use, guarded by an asyncio.Lock; warmup() loads
them eagerly at app startup so the first query pays no cold-start (AC).
Image encoding lands in Story 3.4.
"""

from __future__ import annotations

import asyncio
import logging
import math

import numpy as np

from core.config import SharedConfig
from core.ports.encoder import EncoderPort

logger = logging.getLogger("amazan.encoder")

TEXT_MAX_LENGTH = 512  # AC: truncate at 512 tokens (model supports 8192; titles/queries are short)


class MultimodalEncoder(EncoderPort):
    """EncoderPort implementation composing the two query encoders."""

    def __init__(self, config: SharedConfig, *, device: str, dtype: str) -> None:
        if (device, dtype) not in {("cuda", "fp16"), ("cpu", "fp32")}:
            raise ValueError(f"unsupported tier contract: device={device}, dtype={dtype}")
        self._config = config
        self._device = device
        self._dtype = dtype
        self._text_model = None
        self._image_model = None  # Story 3.4
        self._text_lock = asyncio.Lock()
        self._image_lock = asyncio.Lock()

    # ── introspection (used by /health and tests) ────────────────────

    @property
    def device(self) -> str:
        return self._device

    @property
    def dtype(self) -> str:
        return self._dtype

    @property
    def backend(self) -> str:
        return "BGE-M3 (text) + ViT-B/16 (image)"

    @property
    def warm_modalities(self) -> list[str]:
        """Modalities whose models are currently loaded (startup observability)."""
        warm: list[str] = []
        if self._text_model is not None:
            warm.append("text")
        if self._image_model is not None:
            warm.append("image")
        return warm

    # ── warm-loading (Story 3.3 AC: no cold-start on first query) ────

    async def warmup(self, modalities: str = "text") -> None:
        """Eagerly load model(s); called from the app lifespan at startup."""
        if modalities in ("text", "all"):
            await self._ensure_text_model()
            logger.info(
                "text encoder warm: %s on %s (%s)",
                self._config.text_encoder,
                self._device,
                self._dtype,
            )
        if modalities in ("image", "all"):
            await self._ensure_image_model()

    async def _ensure_text_model(self):
        async with self._text_lock:
            if self._text_model is None:
                self._text_model = await asyncio.to_thread(self._load_text_model)
        return self._text_model

    async def _ensure_image_model(self):
        async with self._image_lock:
            if self._image_model is None:
                self._image_model = await asyncio.to_thread(self._load_image_model)
        return self._image_model

    def _load_text_model(self):
        # Same mechanism as the offline embed_text stage (Story 2.4) so query
        # and corpus vectors share one code path. Weights from the HF cache.
        from FlagEmbedding import BGEM3FlagModel

        logger.info(
            "loading %s (device=%s, fp16=%s) from HF cache...",
            self._config.text_encoder,
            self._device,
            self._dtype == "fp16",
        )
        return BGEM3FlagModel(
            self._config.text_encoder,
            use_fp16=self._dtype == "fp16",
            device=self._device,
        )

    def _load_image_model(self):
        raise NotImplementedError("Story 3.4: CLIP ViT-B/16 image encoder")

    # ── EncoderPort ──────────────────────────────────────────────────

    async def encode_text(self, text: str) -> list[float]:
        """Encode a free-text query into a 1024-d L2-normalized dense vector."""
        if not text or not text.strip():
            raise ValueError("query text must be a non-empty string")

        model = await self._ensure_text_model()

        def _encode() -> np.ndarray:
            out = model.encode(
                [text],
                batch_size=1,  # hot path: single query
                max_length=TEXT_MAX_LENGTH,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            return out["dense_vecs"][0]

        dense = (await asyncio.to_thread(_encode)).astype(np.float32)
        if dense.shape != (self._config.text_dense_dims,):
            raise RuntimeError(
                f"text encoder returned {dense.shape}, expected ({self._config.text_dense_dims},)"
            )
        # FlagEmbedding normalizes; verify (don't blind-trust), renormalize
        # only on failure — mirrors the offline stage's fp16 precision note.
        norm = float(np.linalg.norm(dense))
        if not math.isclose(norm, 1.0, rel_tol=0.01):
            dense = dense / norm
        return dense.tolist()

    async def encode_image(self, image_bytes: bytes) -> list[float]:
        raise NotImplementedError("Story 3.4: CLIP image encoding")
