"""DW-2 latency bench: eager torch (CPU fp32) vs ONNX Runtime backends.

Measures the two query-path models on realistic serving loads:
  - bge-m3 text encode: 20 product-search queries, single-query batches
  - reranker: 50 query/title pairs in batch_size=32 chunks

Runbook:
    .venv-ml/Scripts/python.exe -m core.tests._bench_onnx_latency
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time

import polars as pl

from core.config import SharedConfig

QUERIES = [
    "stainless steel water bottle",
    "leather wallet bifold",
    "wireless earbuds noise cancelling",
    "ceramic nonstick frying pan",
    "thick yoga mat 6mm",
    "rgb mechanical keyboard hot swappable",
    "lightweight travel stroller",
    "dual boiler espresso machine",
    "waterproof hiking backpack 40l",
    "magnetic car phone mount",
    "memory foam pillow cooling",
    "electric kettle gooseneck",
    "standing desk converter",
    "resistance bands set heavy",
    "cast iron skillet pre seasoned",
    "robot vacuum pet hair",
    "air fryer 6 quart digital",
    "weighted blanket 15 lbs",
    "usb c hub dual monitor",
    "trail running shoes waterproof",
]


def _titles(n: int) -> list[str]:
    df = (
        pl.scan_parquet("Data(amazan)/features/enriched.parquet")
        .select(["title"])
        .head(n)
        .collect()
    )
    return [t for t in df["title"].to_list() if t and t.strip()][:n]


def _stats(times: list[float]) -> str:
    ms = [t * 1000 for t in times]
    return (
        f"p50 {statistics.median(ms):7.1f}ms  "
        f"mean {statistics.mean(ms):7.1f}ms  min {min(ms):7.1f}ms"
    )


async def main() -> int:
    titles = _titles(60)
    if len(titles) < 50:
        print(f"ERROR: need >=50 enriched titles, got {len(titles)} (is Data(amazan) pulled?)")
        return 2
    pairs = [[q, t] for q in QUERIES[:10] for t in titles[:5]]  # 50 pairs

    # ── bge-m3: torch vs onnx ────────────────────────────────────────
    from core.adapters.encoders import _OnnxTextBackend, _TorchTextBackend

    cfg = SharedConfig(deployment_tier="cpu")
    torch_text = _TorchTextBackend(cfg.text_encoder, use_fp16=False, device="cpu")
    await asyncio.to_thread(torch_text.encode_texts, QUERIES[:2])  # warm
    times = []
    for _ in range(3):
        for q in QUERIES:
            t0 = time.perf_counter()
            torch_text.encode_texts([q])
            times.append(time.perf_counter() - t0)
    print(f"bge-m3 text   torch cpu-fp32 : {_stats(times)}")

    onnx_text = _OnnxTextBackend(cfg.text_encoder)
    await asyncio.to_thread(onnx_text.encode_texts, QUERIES[:2])
    times = []
    for _ in range(3):
        for q in QUERIES:
            t0 = time.perf_counter()
            onnx_text.encode_texts([q])
            times.append(time.perf_counter() - t0)
    print(f"bge-m3 text   onnx  cpu-fp32: {_stats(times)}")

    # ── reranker: torch vs int8-onnx ─────────────────────────────────
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from core.adapters.reranker import _OrtScorer, _TorchScorer

    name = cfg.reranker
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()
    torch_scorer = _TorchScorer(tok, model)
    torch_scorer.score(pairs[:5], max_length=128, batch_size=32)  # warm
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        torch_scorer.score(pairs, max_length=128, batch_size=32)
        times.append(time.perf_counter() - t0)
    print(f"rerank 50pair torch cpu-fp32 : {_stats(times)}")

    ort_scorer = _OrtScorer(name)
    ort_scorer.score(pairs[:5], max_length=128, batch_size=32)
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        ort_scorer.score(pairs, max_length=128, batch_size=32)
        times.append(time.perf_counter() - t0)
    print(f"rerank 50pair onnx  cpu-int8: {_stats(times)}")

    del model  # free ~2.3GB before exit
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
