"""Multimodal EncoderPort — BGE-M3 (text) + CLIP ViT-B/16 (image) (AD-3).

One port covers both modalities. The tier fixes device and dtype:
  k3s-gpu       fp16 on cuda (text ~33ms measured; image target ~8-15ms, ACs)
  cpu           fp32 on cpu  (honestly slower; measured numbers in story artifacts)

Text (Story 3.3) uses FlagEmbedding's BGEM3FlagModel; image (Story 3.4) uses
open_clip ViT-B-16 + dfn2b — both the SAME mechanisms as the offline stages
(2.4 embed_text / embed_images), so query vectors and corpus vectors share
one code path. For CLIP that means force_quick_gelu=True (dfn2b uses
QuickGELU; the open_clip default loads wrong activations) and
encode_image(normalize=True).

DW-2 serving_backend: when SharedConfig.serving_backend == "onnx" (env
SERVING_BACKEND), text encoding runs through the parity-gated ONNX graph
exported by offline/stages/export_onnx.py instead of eager torch. The bge-m3
graph is fp32 (its int8 build failed the 0.999 cosine gate at 0.9828); CLIP
image encoding stays open_clip/torch in every backend (opt-in export exists
for image-query ingestion only).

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
from pathlib import Path

import numpy as np

from core.config import SharedConfig
from core.ports.encoder import EncoderPort

logger = logging.getLogger("amazan.encoder")

TEXT_MAX_LENGTH = 512  # AC: truncate at 512 tokens (model supports 8192; titles/queries are short)
SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
IMAGE_MAX_SIDE = 2048  # downscale beyond this before the 224px CLIP transform

_ONNX_DIR = Path(__file__).resolve().parents[2] / "Data(amazan)" / "models" / "onnx"


class _TorchTextBackend:
    """Eager torch path — the original Story 3.3 mechanism."""

    label = "bge-m3 torch"

    def __init__(self, name: str, *, use_fp16: bool, device: str) -> None:
        from FlagEmbedding import BGEM3FlagModel

        self.model = BGEM3FlagModel(name, use_fp16=use_fp16, device=device)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        out = self.model.encode(
            texts,
            batch_size=1,  # hot path: single query
            max_length=TEXT_MAX_LENGTH,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        return np.asarray(out["dense_vecs"])


class _OnnxTextBackend:
    """ORT session over the exported bge-m3 dense graph (fp32, parity 1.0)."""

    label = "bge-m3 onnx(fp32)"

    def __init__(self, name: str) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.session = ort.InferenceSession(
            str(_ONNX_DIR / "bge-m3-text.onnx"), providers=["CPUExecutionProvider"]
        )

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        probe = self.tokenizer(
            texts, padding=True, truncation=True, max_length=TEXT_MAX_LENGTH, return_tensors="np"
        )
        feed = {
            "input_ids": probe["input_ids"].astype(np.int64),
            "attention_mask": probe["attention_mask"].astype(np.int64),
        }
        return self.session.run(None, feed)[0]


class MultimodalEncoder(EncoderPort):
    """EncoderPort implementation composing the two query encoders."""

    def __init__(
        self,
        config: SharedConfig,
        *,
        device: str,
        dtype: str,
    ) -> None:
        if (device, dtype) not in {("cuda", "fp16"), ("cpu", "fp32")}:
            raise ValueError(f"unsupported tier contract: device={device}, dtype={dtype}")
        self._config = config
        self._device = device
        self._dtype = dtype
        if config.serving_backend == "onnx":
            # DW-2: query-side text encoding runs through the exported ORT
            # graph instead of eager torch. CPU-only by construction.
            self._device, self._dtype = "cpu", "onnx"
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
        runtime = "onnx" if self._config.serving_backend == "onnx" else "torch"
        return f"BGE-M3 ({runtime}, text) + ViT-B/16 (image)"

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
            model = await self._ensure_text_model()
            logger.info("text encoder warm: %s (%s)", model.label, self._dtype)
        if modalities in ("image", "all"):
            await self._ensure_image_model()
            logger.info("image encoder warm (open_clip ViT-B/16 %s)", self._dtype)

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
        if self._config.serving_backend == "onnx":
            return _OnnxTextBackend(self._config.text_encoder)
        return _TorchTextBackend(
            self._config.text_encoder, use_fp16=self._dtype == "fp16", device=self._device
        )

    def _load_image_model(self):
        # Same mechanism as the offline embed_images stage (Story 2.4):
        # force_quick_gelu matches the dfn2b pretrained config — the open_clip
        # default would load wrong activations. Image queries stay on this
        # path under every serving_backend (see module docstring).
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

        dense = (await asyncio.to_thread(model.encode_texts, [text]))[0].astype(np.float32)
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
