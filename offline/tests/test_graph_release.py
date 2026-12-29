import numpy as np
import polars as pl
import pytest
from qdrant_client import QdrantClient, models

from offline.stages.graph_release import point, release


def test_refresh_is_immutable_and_detects_missing_points(tmp_path):
    client = QdrantClient(":memory:")
    client.create_collection(
        "base", vectors_config=models.VectorParams(size=1, distance=models.Distance.COSINE)
    )
    client.upsert("base", [models.PointStruct(id=point("A"), vector=[1.0], payload={"asin": "A"})])
    path = tmp_path / "graph.parquet"
    pl.DataFrame(
        {"asin": ["A"], "embedding": [np.eye(64, dtype=np.float16)[0].tobytes()]}
    ).write_parquet(path)
    result = release(client, "base", path, path)
    assert release(client, "base", path, path, verify_only=True) == result
    with pytest.raises(ValueError, match="Existing"):
        release(client, "base", path, path)
    client.delete(result["collection"], [point("A")])
    with pytest.raises(ValueError, match="Incomplete"):
        release(client, "base", path, path, verify_only=True)
