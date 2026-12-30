import asyncio

import httpx
import pytest

from offline.stages.benchmark_http import measure, stage_times


def test_parse_server_timing():
    assert stage_times("ann;dur=8.20, points;dur=0.01, total;dur=9.1") == {
        "ann": 8.2,
        "points": 0.01,
        "total": 9.1,
    }
    assert stage_times("") == {}


def test_report_accounts_for_errors_and_degraded_rankings():
    responses = iter(
        [
            httpx.Response(200, json={"total": 1}, headers={"Server-Timing": "ann;dur=2.0"}),
            httpx.Response(503),
            httpx.Response(200, json={"total": 2, "degraded": ["reranker"]}),
            httpx.Response(200, json={"total": 0}),
        ]
    )

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: next(responses)), base_url="http://test"
        ) as client:
            stats = await measure(client, 1, 4, {})
            assert stats["errors"] == {"503": 1, "degraded": 1, "ValueError": 1}
            assert stats["successes"] == 1
            assert stats["stage_ms"]["ann"]["p95"] == 2
            with pytest.raises(ValueError):
                await measure(client, 0, 4, {})

    asyncio.run(run())


def test_lookup_under_load_counts_misses_and_measures_top_ten_only():
    examples = [
        {"total": 2, "found": {"asin": "target1"}, "similar": [{"asin": "other"}]},
        {"total": 2, "found": None, "similar": [{"asin": "other"}, {"asin": "target2"}]},
        {
            "total": 11,
            "found": None,
            "similar": [{"asin": str(i)} for i in range(10)] + [{"asin": "target3"}],
        },
    ]
    responses = iter([httpx.Response(200, json=data) for data in examples])

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: next(responses)), base_url="http://test"
        ) as client:
            labels = {f"query{i}": f"target{i}" for i in range(1, 4)}
            stats = await measure(client, 1, 3, {}, cases=list(labels), expected=labels)
            assert stats["known_item"]["hit_at_1"] == pytest.approx(1 / 3)
            assert stats["known_item"]["hit_at_10"] == pytest.approx(2 / 3)
            assert stats["known_item"]["mrr_at_10"] == 0.5

    asyncio.run(run())


def test_gpu_report_uses_device_peak_and_mean_utilization():
    from offline.stages.benchmark_http import gpu_stats

    d = gpu_stats([(12, 2050), (50, 2040), (85, 2100)])
    assert d == {"samples": 3, "device_memory_peak_mib": 2100, "mean_gpu_utilization_pct": 49.0}
    with pytest.raises(RuntimeError, match="samples"):
        gpu_stats([])


def test_image_workload_sends_distinct_valid_png_bytes():
    import base64
    import io
    import json

    from PIL import Image

    from offline.stages.benchmark_http import workload

    cases, desc, labels = workload("image", 5)
    assert len(set(cases)) == 5 and "synthetic" in desc and labels is None

    def handle(request):
        data = json.loads(request.content)
        assert set(data) == {"image"}
        with Image.open(io.BytesIO(base64.b64decode(data["image"], validate=True))) as img:
            assert img.size == (224, 224)
        return httpx.Response(200, json={"total": 2})

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handle), base_url="http://test"
        ) as client:
            stats = await measure(client, 2, 5, {}, cases=cases, modality="image")
            assert stats["successes"] == 5

    asyncio.run(run())
