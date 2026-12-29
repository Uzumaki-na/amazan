import pytest
from qdrant_client import QdrantClient, models

from offline.stages.promote import promote


def test_verified_alias_swap_and_rollback():
    client = QdrantClient(":memory:")
    dims = {"text_dense": 1024, "image": 512, "graph": 64}
    for name in ["blue", "green"]:
        client.create_collection(
            name,
            vectors_config={
                k: models.VectorParams(size=n, distance=models.Distance.COSINE)
                for k, n in dims.items()
            },
        )
        client.upsert(
            name, [models.PointStruct(id=1, vector={"graph": [1.0] * 64}, payload={"name": name})]
        )
    assert promote(client, "blue", 1) is None
    with pytest.raises(ValueError):
        promote(client, "green", 2)
    assert promote(client, "blue", 1, expected_previous=None) == "blue"
    with pytest.raises(ValueError, match="Unexpected"):
        promote(client, "green", 1, expected_previous=None)
    assert promote(client, "green", 1, expected_previous="blue") == "blue"
    assert promote(client, "blue", 1) == "green"
    assert client.retrieve("amazan-live", [1])[0].payload["name"] == "blue"
    client.close()


def test_build_refuses_existing_collection_and_joins_spaces(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    import polars as pl

    from offline.stages import build_index as build

    class Existing:
        def collection_exists(self, name):
            return True

    with pytest.raises(ValueError, match="exists"):
        build._create_collection(Existing(), {"qdrant": {"hnsw": {}, "optimizer": {}}})
    (tmp_path / "graph").mkdir()
    pl.DataFrame({"asin_a": ["a"], "asin_b": ["b"], "category_id": ["9"]}).write_parquet(
        tmp_path / "graph/bought-together-edges.parquet"
    )
    tax = tmp_path / "tax.parquet"
    pl.DataFrame({"category_id": ["1"], "category_name": ["example"]}).write_parquet(tax)
    src = tmp_path / "data.parquet"
    cols = [
        "title",
        "imgUrl",
        "price_normalized",
        "stars",
        "reviews",
        "isBestSeller",
        "boughtInLastMonth",
    ]
    pl.DataFrame(
        {"asin": ["b", "c", "a"], "category_id": ["1"] * 3, **{key: [None] * 3 for key in cols}}
    ).write_parquet(src)
    monkeypatch.setattr(build, "DATA", tmp_path)
    monkeypatch.setattr(build, "TAXONOMY_PARQUET", tax)
    monkeypatch.setattr(build, "ENRICHED_PARQUET", src)
    result = build._load_payload()
    assert result["asin"].to_list() == ["b", "c", "a"]
    assert result["graph_space"].to_list() == ["9", None, "9"]
