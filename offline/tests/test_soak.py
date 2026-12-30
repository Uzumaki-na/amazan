import asyncio

from offline.stages import soak


def test_window_counts_failures_and_cycles_short_pools(monkeypatch):
    async def measure(client, workers, batch, params, *, cases, model, modality):
        assert cases == ["probe"] * (8 * workers)
        return dict(successes=0, errors={"degraded": batch}, success_ms={})

    monkeypatch.setattr(soak, "measure", measure)
    result = asyncio.run(soak.window(None, {k: ["probe"] for k in soak.MIX}, 0))
    assert result["successful_rps"] == 0
    for name, row in result["groups"].items():
        assert row["requests"] == 8 * soak.MIX[name] == row["errors"][0]["degraded"]
        assert row["worst_batch_p95_ms"] is None
