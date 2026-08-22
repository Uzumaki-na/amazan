"""Story 3.3 — BGE-M3 text encoder tests (ML env; real model, cached weights).

Skipped automatically where FlagEmbedding isn't installed. The GPU tests
additionally skip on machines without CUDA. Model loads are module-scoped:
one fp16 cuda load + one fp32 cpu load for the whole file.

Run:
    .venv-ml/Scripts/python.exe -m pytest core/tests/test_bge_encoder.py -v
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("FlagEmbedding", reason="FlagEmbedding only installed in the ML env")

from core.adapters.encoders import MultimodalEncoder  # noqa: E402
from core.config import SharedConfig  # noqa: E402

QUERY = "walnut armchair mid-century"


@pytest.fixture(scope="module")
def gpu_encoder():
    if not asyncio.run(_cuda_available()):
        pytest.skip("no CUDA available")
    return MultimodalEncoder(SharedConfig(deployment_tier="k3s-gpu"), device="cuda", dtype="fp16")


@pytest.fixture(scope="module")
def cpu_encoder():
    cfg = SharedConfig(deployment_tier="hf-spaces-cpu")
    return MultimodalEncoder(cfg, device="cpu", dtype="fp32")


async def _cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


def test_gpu_encode_shape_and_norm(gpu_encoder) -> None:
    vec = asyncio.run(gpu_encoder.encode_text(QUERY))
    assert len(vec) == 1024
    norm = sum(v * v for v in vec) ** 0.5
    assert norm == pytest.approx(1.0, abs=1e-3)  # L2-normalized for cosine search


def test_gpu_deterministic_and_distinct(gpu_encoder) -> None:
    a = asyncio.run(gpu_encoder.encode_text(QUERY))
    b = asyncio.run(gpu_encoder.encode_text(QUERY))
    assert a == pytest.approx(b, abs=1e-5)  # deterministic (same input -> same vector)
    other = asyncio.run(gpu_encoder.encode_text("stainless steel kettle"))
    dot = sum(x * y for x, y in zip(a, other, strict=True))
    assert dot < 0.9  # different queries -> distinct vectors


def test_gpu_long_input_truncated_not_error(gpu_encoder) -> None:
    long_text = "outdoor camping tent " * 800  # far beyond 512 tokens
    vec = asyncio.run(gpu_encoder.encode_text(long_text))
    assert len(vec) == 1024


def test_gpu_latency_budget(gpu_encoder) -> None:
    """AC target ~30-80ms/query on fp16 GPU. Loose CI bound of 300ms keeps the
    test stable on shared machines; the measured value is printed for the record."""
    import time

    asyncio.run(gpu_encoder.encode_text(QUERY))  # warm
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        asyncio.run(gpu_encoder.encode_text(QUERY))
        times.append((time.perf_counter() - t0) * 1000)
    avg = sum(times) / len(times)
    runs = ", ".join(f"{t:.0f}" for t in times)
    print(f"\ntext encode latency (gpu fp16): avg {avg:.0f}ms over 5 runs [{runs}]")
    assert avg < 300


def test_warmup_loads_once_and_reports(gpu_encoder) -> None:
    asyncio.run(gpu_encoder.warmup("text"))
    first_id = id(gpu_encoder._text_model)
    assert gpu_encoder.warm_modalities == ["text"]
    asyncio.run(gpu_encoder.encode_text(QUERY))  # must NOT reload
    assert id(gpu_encoder._text_model) == first_id


def test_empty_query_rejected(gpu_encoder) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        asyncio.run(gpu_encoder.encode_text("   "))


def test_cpu_encode_shape_and_norm(cpu_encoder) -> None:
    """fp32 CPU tier: same contract, honestly slower (expect ~2-4x GPU)."""
    import time

    asyncio.run(cpu_encoder.warmup("text"))
    t0 = time.perf_counter()
    vec = asyncio.run(cpu_encoder.encode_text(QUERY))
    dt = (time.perf_counter() - t0) * 1000
    print(f"\ntext encode latency (cpu fp32): {dt:.0f}ms")
    assert len(vec) == 1024
    norm = sum(v * v for v in vec) ** 0.5
    assert norm == pytest.approx(1.0, abs=1e-3)


def test_warmup_image_stub_raises_loudly(gpu_encoder) -> None:
    """Image modality stays a loud stub until Story 3.4."""
    with pytest.raises(NotImplementedError, match="Story 3.4"):
        asyncio.run(gpu_encoder.warmup("image"))
