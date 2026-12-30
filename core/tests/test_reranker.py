"""Story 3.5 — BGE-Reranker-v2-M3 adapter tests (ML env).

Skipped automatically where transformers/torch aren't installed. GPU tests
also skip without CUDA. Uses real cross-encoder weights from the HF cache.

Run:
    .venv-ml/Scripts/python.exe -m pytest core/tests/test_reranker.py -v -s
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("transformers", reason="transformers only installed in the ML env")

from core.adapters.reranker import BGERerankerAdapter  # noqa: E402
from core.config import SharedConfig  # noqa: E402
from core.ports.ann import ScoredCandidate  # noqa: E402

QUERY = "warm winter gloves"


def _cand(title: str | None, score: float, **payload) -> ScoredCandidate:
    full_payload = {"asin": f"asin-{abs(hash(title or 'x')) % 99999:05d}", **payload}
    if title is not None:
        full_payload["title"] = title
    return ScoredCandidate(asin=full_payload["asin"], score=score, payload=full_payload)


@pytest.fixture(scope="module")
def gpu_reranker():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA available")
    cfg = SharedConfig(deployment_tier="k3s-gpu")
    r = BGERerankerAdapter(cfg, device="cuda", dtype="fp16")
    asyncio.run(r.warmup())
    return r


def test_relevance_ordering(gpu_reranker) -> None:
    """Relevant title must outrank irrelevant ones after rerank."""
    cands = [
        _cand("Car Floor Mats All-Weather", 0.99),  # high ANN score, irrelevant
        _cand("Thermal Insulated Winter Gloves", 0.30),  # low ANN score, relevant
        _cand("Stainless Steel Kettle", 0.50),
    ]
    out = asyncio.run(gpu_reranker.rerank(QUERY, cands))
    assert out[0].payload["title"] == "Thermal Insulated Winter Gloves"
    scores = [c.score for c in out]
    assert scores == sorted(scores, reverse=True)


def test_payload_preserved_and_provenance(gpu_reranker) -> None:
    cand = _cand("Thermal Insulated Winter Gloves", 0.30, price_normalized=19.99)
    out = asyncio.run(gpu_reranker.rerank(QUERY, [cand]))
    assert out[0].asin == cand.asin
    assert out[0].payload["price_normalized"] == 19.99  # payload attached (AC)
    assert out[0].payload["ann_score"] == 0.30  # original ANN score kept
    assert out[0].score != 0.30  # score replaced by the cross-encoder logit


def test_top_k_truncation_and_tail_passthrough(gpu_reranker) -> None:
    """Only the first top_k (50) candidates are scored; the rest pass through."""
    head = [_cand(f"Product Number {i} gadget", 1.0 - i / 100) for i in range(60)]
    tail_scores_expected = [c.score for c in head[50:]]
    out = asyncio.run(gpu_reranker.rerank(QUERY, head))
    assert len(out) == 60
    assert [c.score for c in out[50:]] == tail_scores_expected  # tail untouched
    assert all("ann_score" in c.payload for c in out[:50])  # head scored


def test_titleless_candidates_pass_through(gpu_reranker) -> None:
    scored = _cand("Thermal Insulated Winter Gloves", 0.2)
    no_title = [_cand(None, 0.9), _cand("", 0.8)]  # no title / empty title
    out = asyncio.run(gpu_reranker.rerank(QUERY, no_title + [scored]))
    assert out[0] is scored or out[0].asin == scored.asin  # scoreable one leads
    assert [c.score for c in out[1:]] == [0.9, 0.8]  # unscored keep ANN order


def test_empty_query_rejected(gpu_reranker) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        asyncio.run(gpu_reranker.rerank("   ", [_cand("anything", 0.5)]))


def test_empty_candidates_short_circuit(gpu_reranker) -> None:
    assert asyncio.run(gpu_reranker.rerank(QUERY, [])) == []


def test_gpu_latency_budget(gpu_reranker) -> None:
    """AC target 25-60ms for top-50 pairs on fp16 GPU. Loose bound of 600ms
    for shared machines; measured value printed for the record."""
    import time

    cands = [_cand(f"Winter product number {i} for cold weather", 0.9 - i / 200) for i in range(50)]
    asyncio.run(gpu_reranker.rerank(QUERY, cands))  # warm
    gpu_reranker._batch.cache.clear()  # measure inference, not a memoized hit
    t0 = time.perf_counter()
    asyncio.run(gpu_reranker.rerank(QUERY, cands))
    dt = (time.perf_counter() - t0) * 1000
    print(f"\nrerank latency (gpu fp16, 50 pairs): {dt:.0f}ms")
    assert dt < 600


def test_warmup_loads_once(gpu_reranker) -> None:
    first_id = id(gpu_reranker._scorer)
    assert gpu_reranker.warm is True
    asyncio.run(gpu_reranker.warmup())
    assert id(gpu_reranker._scorer) == first_id


def test_cpu_tier_contract() -> None:
    """fp32 CPU tier: top_k=20 from effective_rerank_k; small rerank works."""
    cfg = SharedConfig(deployment_tier="cpu")
    assert cfg.effective_rerank_k == 20
    r = BGERerankerAdapter(cfg, device="cpu", dtype="fp32")
    assert r.top_k == 20
    out = asyncio.run(
        r.rerank(
            QUERY,
            [
                _cand("Car Floor Mats All-Weather", 0.9),
                _cand("Thermal Insulated Winter Gloves", 0.1),
            ],
        )
    )
    assert out[0].payload["title"] == "Thermal Insulated Winter Gloves"
    assert r._scorer is not None  # loaded lazily by the call above


def test_verified_reranker_discriminates_product_types(gpu_reranker):
    """The damaged checkpoint passed the gloves smoke test but inverted this pair."""
    from core.config.stage_models import _CHECKPOINT_SHA256

    assert gpu_reranker.checkpoint_sha256 == _CHECKPOINT_SHA256["model.safetensors"]
    paired = gpu_reranker._score(
        [("waterproof watch", "Waterproof watch for men"), ("waterproof watch", "tennis ball")]
    )
    assert paired[0] > paired[1]


def test_onnx_reranker_discriminates_product_types():
    pytest.importorskip("onnxruntime")
    from core.adapters.reranker import _ONNX_DIR

    if not (_ONNX_DIR / "reranker-int8.onnx").is_file():
        pytest.skip("Requires local int8 export")
    cfg = SharedConfig(deployment_tier="cpu", serving_backend="onnx")
    scorer = BGERerankerAdapter(cfg, device="cpu", dtype="fp32")
    result = asyncio.run(
        scorer.rerank(
            "waterproof watch", [_cand("tennis ball", 0.99), _cand("Waterproof watch for men", 0.2)]
        )
    )
    assert result[0].payload["title"] == "Waterproof watch for men"
