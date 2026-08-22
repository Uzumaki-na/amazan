"""Multimodal EncoderPort — BGE-M3 (text) + CLIP ViT-B/16 (image) (Story 3.1).

One port covers both modalities (AD-3). The tier fixes device and dtype;
actual model loading, warmup, and latency work land in Story 3.3 (BGE-M3
text) and Story 3.4 (CLIP image). The constructor only records the tier
contract so the DI wiring is testable and observable from /health.
"""

from __future__ import annotations

from core.config import SharedConfig
from core.ports.encoder import EncoderPort


class MultimodalEncoder(EncoderPort):
    """EncoderPort implementation composing the two query encoders.

    GPU tier: BGE-M3 fp16 (1024-d text) + ViT-B/16 fp16 (512-d image) on cuda.
    CPU tier: both fp32 on cpu.
    """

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
    def backend(self) -> str:
        return "BGE-M3 (text) + ViT-B/16 (image)"

    async def encode_text(self, text: str) -> list[float]:
        raise NotImplementedError("Story 3.3: BGE-M3 text encoding")

    async def encode_image(self, image_bytes: bytes) -> list[float]:
        raise NotImplementedError("Story 3.4: CLIP image encoding")
