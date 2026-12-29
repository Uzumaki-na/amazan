"""Story 3.4 — CLIP ViT-B/16 (dfn2b) image encoder tests (ML env).

Skipped automatically where open_clip isn't installed. GPU tests also skip
without CUDA. Uses synthetic in-memory images (no network, no disk writes).

Run:
    .venv-ml/Scripts/python.exe -m pytest core/tests/test_clip_encoder.py -v -s
"""

from __future__ import annotations

import asyncio
import io

import pytest

pytest.importorskip("open_clip", reason="open_clip only installed in the ML env")

from core.adapters.encoders import MultimodalEncoder  # noqa: E402
from core.config import SharedConfig  # noqa: E402


def _png_bytes(width: int = 320, height: int = 320, color=(180, 40, 40)) -> bytes:
    from PIL import Image

    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(width: int = 320, height: int = 320) -> bytes:
    from PIL import Image

    img = Image.new("RGB", (width, height), (30, 120, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@pytest.fixture(scope="module")
def gpu_encoder():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA available")
    cfg = SharedConfig(deployment_tier="k3s-gpu")
    enc = MultimodalEncoder(cfg, device="cuda", dtype="fp16")
    asyncio.run(enc.warmup("image"))
    return enc


@pytest.fixture(scope="module")
def cpu_encoder():
    cfg = SharedConfig(deployment_tier="cpu")
    enc = MultimodalEncoder(cfg, device="cpu", dtype="fp32")
    asyncio.run(enc.warmup("image"))
    return enc


def test_gpu_png_shape_and_norm(gpu_encoder) -> None:
    vec = asyncio.run(gpu_encoder.encode_image(_png_bytes()))
    assert len(vec) == 512
    norm = sum(v * v for v in vec) ** 0.5
    assert norm == pytest.approx(1.0, abs=1e-3)  # matches corpus: encode_image(normalize=True)


def test_gpu_jpeg_and_determinism(gpu_encoder) -> None:
    a = asyncio.run(gpu_encoder.encode_image(_jpeg_bytes()))
    b = asyncio.run(gpu_encoder.encode_image(_jpeg_bytes()))
    assert a == pytest.approx(b, abs=1e-5)
    other = asyncio.run(gpu_encoder.encode_image(_png_bytes()))
    dot = sum(x * y for x, y in zip(a, other, strict=True))
    assert dot < 0.99  # different images -> distinct vectors


def test_gpu_latency_budget(gpu_encoder) -> None:
    """AC target ~8-15ms bytes->vector on fp16 GPU. Loose bound of 300ms for
    shared machines; the measured value is printed for the record."""
    import time

    payload = _png_bytes()
    asyncio.run(gpu_encoder.encode_image(payload))  # warm
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        asyncio.run(gpu_encoder.encode_image(payload))
        times.append((time.perf_counter() - t0) * 1000)
    avg = sum(times) / len(times)
    runs = ", ".join(f"{t:.0f}" for t in times)
    print(f"\nimage encode latency (gpu fp16): avg {avg:.0f}ms over 5 runs [{runs}]")
    assert avg < 300


def test_oversized_image_downscaled_not_rejected(gpu_encoder) -> None:
    vec = asyncio.run(gpu_encoder.encode_image(_png_bytes(width=3000, height=2200)))
    assert len(vec) == 512  # passed the 2048-side thumbnail path


def test_corrupt_bytes_clear_error(gpu_encoder) -> None:
    with pytest.raises(ValueError, match="could not decode image"):
        asyncio.run(gpu_encoder.encode_image(b"\x89PNG\r\n\x1a\n" + b"garbage" * 64))


def test_unsupported_format_clear_error(gpu_encoder) -> None:
    # a REAL BMP: decodes fine but is outside the supported set
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, format="BMP")
    with pytest.raises(ValueError, match="unsupported image format"):
        asyncio.run(gpu_encoder.encode_image(buf.getvalue()))


def test_empty_bytes_rejected(gpu_encoder) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        asyncio.run(gpu_encoder.encode_image(b""))


def test_warmup_all_reports_both_modalities(gpu_encoder) -> None:
    asyncio.run(gpu_encoder.warmup("all"))
    assert gpu_encoder.warm_modalities == ["text", "image"]


def test_cpu_encode_shape_and_latency(cpu_encoder) -> None:
    """fp32 CPU tier: same contract; latency honestly measured and printed."""
    import time

    t0 = time.perf_counter()
    vec = asyncio.run(cpu_encoder.encode_image(_png_bytes()))
    dt = (time.perf_counter() - t0) * 1000
    print(f"\nimage encode latency (cpu fp32): {dt:.0f}ms")
    assert len(vec) == 512
    norm = sum(v * v for v in vec) ** 0.5
    assert norm == pytest.approx(1.0, abs=1e-3)


def test_batch_gpu_parity_and_mixed_bad_inputs(gpu_encoder):
    first, second = _jpeg_bytes(), _png_bytes()
    expected = [asyncio.run(gpu_encoder.encode_image(x)) for x in (first, second)]

    async def run():
        return await asyncio.gather(
            *(gpu_encoder.encode_image(x) for x in (first, b"bad", second)), return_exceptions=True
        )

    rows = asyncio.run(run())
    assert isinstance(rows[1], ValueError)
    for single, batched in zip(expected, (rows[0], rows[2]), strict=True):
        assert sum(a * b for a, b in zip(single, batched, strict=True)) > 0.999
