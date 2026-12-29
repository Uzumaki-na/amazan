import asyncio
import math

import polars as pl
import pytest

from core.adapters.batching import Batcher, BusyError
from core.neighbors import Neighbors
from core.recommendations import comparable, rank
from offline.stages.neighbors import build


def test_artifact_isolation(tmp_path):
    edges = pl.DataFrame(
        {
            "asin_a": ["a", "b", "b", "a"],
            "asin_b": ["b", "c", "d", "c"],
            "category_id": ["1"] * 4,
            "split": ["train"] * 3 + ["test"],
        }
    )
    path = tmp_path / "graph.npz"
    build(edges, path, "train")
    g = Neighbors(path, split="train")
    assert g.lookup("a", 10) == pytest.approx({"c": 1 / math.log(4), "d": 1 / math.log(4)})
    assert g.lookup("z", 10) == {}
    assert g.direct("a") == {"b"}
    assert g.direct("b") == {"a", "c", "d"}
    assert g.direct("z") == set()
    assert g.space("b") == "1"
    assert g.space("z") is None
    with pytest.raises(ValueError):
        Neighbors(path, split="full")
    build(edges, path, "full")
    assert list(Neighbors(path, split="full").lookup("a", 10)) == ["d"]


def test_model_boundaries_and_fallback():
    assert not comparable({}, {})
    assert not comparable({"graph_space": "1"}, {"graph_space": "2"})
    assert rank({"b": 0.5, "a": 0.5}, {}, {})[0].asin == "a"
    assert rank({"b": 0.5}, {}, {})[0].score == 0.5


def test_bounded_batches_cancel_and_recover():
    async def exercise():
        calls = []

        def run(items):
            calls.append(items)
            return [v + 1 for v in items]

        b = Batcher(4, max_waiting=2)
        result = await asyncio.gather(
            *(b.submit(run, [i]) for i in range(3)), return_exceptions=True
        )
        assert result[:2] == [[1], [2]]
        assert isinstance(result[2], BusyError)
        assert calls == [[0, 1]]
        task = asyncio.create_task(b.submit(run, [4]))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert calls == [[0, 1]]
        with pytest.raises(ValueError):
            await b.submit(lambda x: [], [5])
        assert await b.submit(run, [7]) == [8]

    asyncio.run(exercise())
