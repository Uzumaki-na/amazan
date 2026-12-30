import asyncio
import threading
from types import SimpleNamespace

import pytest

from core.adapters.batching import Batcher
from core.adapters.reranker import BGERerankerAdapter
from core.config import SharedConfig
from core.ports.ann import ScoredCandidate


def test_batch_dedup_and_lru_use_exact_inputs_and_isolate_functions():
    calls = []

    def first(items):
        calls.append(items)
        return [i + 1 for i in items]

    def second(items):
        return [i - 1 for i in items]

    async def exercise():
        b = Batcher(4, cache_size=2)
        assert await b.submit(first, []) == []
        result = await asyncio.gather(
            b.submit(first, [1, 1]), b.submit(first, [1, 2]), b.submit(second, [1])
        )
        assert result == [[2, 2], [2, 3], [0]]
        assert calls == [[1, 2]]
        assert await b.submit(first, [2]) == [3]
        assert await b.submit(first, [1]) == [2]
        assert calls == [[1, 2], [1]]
        assert len(b.cache) <= 2
        assert await b.submit(first, [1, 2, 3, 4, 5]) == [2, 3, 4, 5, 6]
        assert all(len(group) <= 4 for group in calls)

    asyncio.run(exercise())


def test_cancelled_work_is_skipped_and_errors_do_not_poison_queued_requests():
    started = threading.Event()
    release = threading.Event()
    calls = []

    def run(items):
        calls.append(items)
        if not started.is_set():
            started.set()
            release.wait(3)
            raise ValueError("model failed")
        return items

    async def exercise():
        b = Batcher(4, cache_size=10)
        job = asyncio.create_task(b.submit(run, [1]))
        assert await asyncio.to_thread(started.wait, 3)
        skipped = asyncio.create_task(b.submit(run, [2]))
        retry = asyncio.create_task(b.submit(run, [1]))
        await asyncio.sleep(0)
        skipped.cancel()
        release.set()
        with pytest.raises(ValueError, match="failed"):
            await job
        assert await retry == [1]
        assert await b.submit(run, [1]) == [1]
        assert calls == [[1], [1]]

    asyncio.run(exercise())


def test_reranker_reuses_only_logits_and_preserves_live_ann_payloads():
    pairs = []

    def score(items, **kwargs):
        pairs.extend(items)
        return [float(len(title)) for _, title in items]

    r = BGERerankerAdapter(SharedConfig(deployment_tier="cpu"), device="cpu", dtype="fp32")
    r._scorer = SimpleNamespace(score=score)

    async def exercise():
        def candidate(a, text, value):
            return ScoredCandidate(a, value, {"title": text, "price": value})

        first = await r.rerank("lamp", [candidate("1", "light", 0.4)])
        second = await r.rerank(
            "lamp", [candidate("2", "light", 0.8), candidate("3", "bedside", 0.7)]
        )
        assert len(pairs) == 2 and [r.asin for r in second] == ["3", "2"]
        assert second[1].payload == {"title": "light", "price": 0.8, "ann_score": 0.8}
        assert first[0].payload["ann_score"] == 0.4
        await r.rerank("table", second)
        assert len(pairs) == 4

    asyncio.run(exercise())


def test_corrupt_image_is_isolated_and_valid_images_share_one_model_call(monkeypatch):
    import numpy as np

    from core.adapters.encoders import MultimodalEncoder

    enc = MultimodalEncoder(SharedConfig(deployment_tier="cpu"), device="cpu", dtype="fp32")
    batches = []

    def encode_many(group):
        batches.append(group)
        return [
            ValueError("image") if x == b"bad" else np.full(512, int(x), dtype="f") for x in group
        ]

    monkeypatch.setattr(enc, "_encode_images", encode_many)
    enc._image_model = (None, None)

    async def run():
        result = await asyncio.gather(
            *(enc.encode_image(x) for x in (b"1", b"bad", b"3")), return_exceptions=True
        )
        assert isinstance(result[1], ValueError)
        assert result[0][0] == 1.0 and result[2][0] == 3.0
        assert batches == [[b"1", b"bad", b"3"]]

    asyncio.run(run())
