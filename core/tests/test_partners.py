import json

import numpy as np
import polars as pl
import pytest

from core.neighbors import Neighbors
from core.partners import ROW, PartnerIndex, cold_rank
from offline.stages.neighbors import build
from offline.stages.partner_artifact import publish


def registry(tmp_path, split="full"):
    path = tmp_path / f"neighbors-{split}.npz"
    build(
        pl.DataFrame(
            {
                "asin_a": ["a", "b", "d"],
                "asin_b": ["b", "c", "e"],
                "category_id": ["1", "1", "2"],
                "split": ["train"] * 3,
            }
        ),
        path,
        split,
    )
    return Neighbors(path, split=split)


def test_profile_is_memory_mapped_and_bound_to_serving_graph(tmp_path):
    graph = registry(tmp_path)
    rows = np.zeros((5, 100), dtype=ROW)
    rows["item"] = -1
    rows[0, 0] = (2, 2.5, 0.5, 0.25, 1.0, 3)
    path = publish(tmp_path, graph, rows, {"training_queries": 2})
    index = PartnerIndex(path, graph)
    assert isinstance(index.rows, np.memmap)
    (row,) = index.lookup("a")
    assert row.asin == "c" and row.score == 2.5
    assert row.evidence["proposal_rank"] == 3
    assert index.lookup("b") == [] and index.lookup("unknown") == []
    with pytest.raises(ValueError, match="graph"):
        PartnerIndex(path, registry(tmp_path, "train"))
    graph.edges[0] = 3
    with pytest.raises(ValueError, match="graph"):
        PartnerIndex(path, graph)
    info = json.loads(path.read_text())
    artifact = tmp_path / info["file"]
    del index
    with artifact.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="checksum"):
        PartnerIndex(path, registry(tmp_path))


@pytest.mark.parametrize("item", [0, 1, 3, 20])
def test_invalid_profiles_never_replace_working_index(tmp_path, item):
    graph = registry(tmp_path)
    rows = np.zeros((5, 100), dtype=ROW)
    rows["item"] = -1
    rows[0, 0] = (2, 2.5, 0.5, 0.25, 1.0, 3)
    path = publish(tmp_path, graph, rows, {})
    rows["item"][0, 0] = item
    with pytest.raises(ValueError):
        publish(tmp_path, graph, rows, {})
    assert PartnerIndex(path, graph).lookup("a")[0].asin == "c"


def test_cold_ranking_uses_only_visible_node_support_and_text(tmp_path):
    graph = registry(tmp_path)
    ranked = cold_rank({"z": 0.8, "a": 0.75, "b": 0.745, "x": 0.95}, graph)
    assert [r.asin for r in ranked] == ["x", "b", "a", "z"]
    assert ranked[1].score == pytest.approx(0.745 + 0.1 + 0.015 * np.log(3))
    assert ranked[1].evidence["degree"] == 2
    assert ranked[0].evidence["text"] == 0.95
    assert [r.asin for r in cold_rank({"x": 1, "a": 1}, graph)] == ["a", "x"]


def test_model_fingerprint_rejects_stale_profiles(tmp_path):
    from core.partners import checksum

    graph = registry(tmp_path)
    rows = np.zeros((5, 100), dtype=ROW)
    rows["item"] = -1
    model = tmp_path / "listwise.json"
    model.write_bytes(b"first")
    path = publish(tmp_path, graph, rows, {"model_sha256": checksum(model)})
    index = PartnerIndex(path, graph, model=model)
    assert index.lookup("a") == []
    model.write_bytes(b"next")
    with pytest.raises(ValueError, match="model"):
        PartnerIndex(path, graph, model=model)


def test_wide_profile_validates_cold_settings_and_preserves_deep_ranks(tmp_path):
    from core.partners import WIDE_ROW

    graph = registry(tmp_path)
    rows = np.zeros((5, 100), dtype=WIDE_ROW)
    rows["item"] = -1
    rows[0, 0] = (2, 1, 0, 0, 0, 700)
    path = publish(tmp_path, graph, rows, {"cold": [400, 0.1, 0.015]})
    index = PartnerIndex(path, graph)
    assert index.cold == (400, 0.1, 0.015)
    assert index.lookup("a")[0].evidence["proposal_rank"] == 700
    info = json.loads(path.read_text())
    info["metadata"]["cold"][0] = 100000
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="cold"):
        PartnerIndex(path, graph)
