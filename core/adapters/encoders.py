"""Multimodal EncoderPort — BGE-M3 (text) + CLIP ViT-B/16 (image) (AD-3).

One port covers both modalities. The tier fixes device and dtype:
  k3s-gpu       fp16 on cuda (text ~33ms measured; image target ~8-15ms, ACs)
  hf-spaces-cpu fp32 on cpu  (honestly slower; measured numbers in story artifacts)

Text (Story 3.3) uses FlagEmbedding's BGEM3FlagModel; image (Story 3.4) uses
open_clip ViT-B-16 + dfn2b — both the SAME mechanisms as the offline stages
(2.4 embed_text / embed_images), so query vectors and corpus vectors share
one code path. For CLIP that means force_quick_gelu=True (dfn2b uses
QuickGELU; the open_clip default loads wrong activations) and
encode_image(normalize=True).

Image input handling (3.4 AC): raw JPEG/PNG/WEBP bytes decoded in RAM (never
written to disk, AD-12); corrupt/truncated bytes and unsupported formats
raise ValueError with a clear message; oversized inputs are downscaled at
decode time (JPEG draft) and post-decode (thumbnail) before the 224px CLIP
transform. Unlike the offline stage (trusted 320px thumbnails), the Pillow
decompression-bomb guard stays ENABLED — this is untrusted user input.

Models load lazily on first use, guarded by asyncio locks; warmup() loads
them eagerly at app startup so the first query pays no cold-start.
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
SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
IMAGE_MAX_SIDE = 2048  # downscale beyond this before the 224px CLIP transform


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
        # Same mechanism as the offline embed_images stage (Story 2.4):
        # force_quick_gelu matches the dfn2b pretrained config — the open_clip
        # default would load wrong activations.
        import open_clip

        arch, pretrained = self._config.image_encoder, self._config.image_pretrained
        logger.info(
            "loading open_clip %s/%s (device=%s, fp16=%s)...",
            arch,
            pretrained,
            self._device,
            self._dtype == "fp16",
        )
        model, _, transform = open_clip.create_model_and_transforms(
            arch, pretrained=pretrained, device=self._device, force_quick_gelu=True
        )
        if self._dtype == "fp16":
            model = model.half()
        return model.eval(), transform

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
        """Encode raw JPEG/PNG/WEBP bytes into a 512-d L2-normalized vector.

        Raises ValueError with a clear message on empty, corrupt/truncated,
        or unsupported input; oversized images are downscaled before the
        CLIP transform instead of being rejected.
        """
        if not image_bytes:
            raise ValueError("image bytes must be non-empty")

        model, transform = await self._ensure_image_model()

        def _encode() -> np.ndarray:
            import torch

            img = _decode_image(image_bytes)
            x = transform(img).unsqueeze(0).to(self._device)
            if self._dtype == "fp16":
                x = x.half()
            with torch.no_grad():
                feats = model.encode_image(x, normalize=True)
            return feats[0].float().cpu().numpy()

        vec = await asyncio.to_thread(_encode)
        if vec.shape != (self._config.image_dims,):
            raise RuntimeError(
                f"image encoder returned {vec.shape}, expected ({self._config.image_dims},)"
            )
        return vec.tolist()


def _decode_image(image_bytes: bytes):
    """Decode untrusted image bytes to a bounded-size RGB PIL image.

    - unsupported format / corrupt or truncated bytes -> ValueError
    - JPEG draft(): decoder-level downscale, so huge files never fully decode
    - post-decode thumbnail() for non-JPEG (PNG has no draft)
    - Pillow's decompression-bomb guard stays on (unlike offline ingest)
    """
    import io

    from PIL import Image

    try:
        img = Image.open(io.BytesIO(image_bytes))
        fmt = (img.format or "").upper()
        if fmt not in SUPPORTED_IMAGE_FORMATS:
            raise ValueError(
                f"unsupported image format {fmt!r} — supported: {sorted(SUPPORTED_IMAGE_FORMATS)}"
            )
        if fmt == "JPEG":
            img.draft("RGB", (IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))  # decode-time downscale
        img = img.convert("RGB")  # forces decode; truncation errors surface here
        if img.width > IMAGE_MAX_SIDE or img.height > IMAGE_MAX_SIDE:
            img.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))
        return img
    except ValueError:
        raise
    except Exception as exc:  # UnidentifiedImageError, OSError truncation, bombs
        raise ValueError(
            f"could not decode image ({type(exc).__name__}: {exc}) — corrupt, "
            "truncated, or too large"
        ) from exc
