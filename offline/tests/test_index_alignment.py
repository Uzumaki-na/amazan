import polars as pl
import pytest

pytest.importorskip("pyarrow")
from offline.stages import build_index as build  # noqa: E402


def test_index_alignment_and_partial_image(tmp_path, monkeypatch):
    ids = pl.Series("asin", ["A", "B", "C"])
    for key in ("ENRICHED_PARQUET", "TEXT_PARQUET", "IMAGE_PARQUET"):
        path = tmp_path / key
        monkeypatch.setattr(build, key, path)
        pl.DataFrame({"asin": ids, "embedding": [bytes(2), None, bytes(2)]}).write_parquet(path)
    monkeypatch.setattr(build, "BATCH", 2)
    build._validate_alignment(ids)
    batches = list(build._row_group_iter())
    assert [n for _, _, n in batches] == [2, 1] and batches[0][1][1] is None
    ids.reverse().to_frame().write_parquet(build.IMAGE_PARQUET)
    with pytest.raises(ValueError, match="Misaligned"):
        build._validate_alignment(ids)
    with pytest.raises(ValueError, match="Invalid"):
        build._validate_alignment(pl.Series(["A", "A"]))
