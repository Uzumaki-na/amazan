import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from core.partners import unpack  # noqa: E402
from offline.stages.partner_model import FEATURES, Batch  # noqa: E402
from offline.stages.partner_pipeline import pack, validation_pairs  # noqa: E402


def test_labels_ignore_test_train_and_unconnected_endpoints(tmp_path):
    path = tmp_path / "edges.parquet"
    pl.DataFrame(
        {
            "asin_a": ["a", "a", "b", "b", "a"],
            "asin_b": ["b", "c", "c", "z", "unknown"],
            "split": ["train", "validation", "test", "validation", "validation"],
        }
    ).write_parquet(path)
    anchors, pairs = validation_pairs(path, np.array([b"a", b"b", b"c"]))
    assert set(anchors) == {0, 1, 2}
    assert set(pairs) == {2, 6}


def test_pack_reorders_evidence_masks_padding_and_preserves_index_positions():
    features = torch.zeros((2, 3, len(FEATURES)))
    features[0, 1, FEATURES.index("aa")] = np.log1p(3)
    features[0, 1, FEATURES.index("image")] = 0.25
    batch = Batch(
        torch.tensor([[1, 0, 2], [0, 1, 2]]),
        features,
        torch.tensor([[True, True, False], [False] * 3]),
    )
    scores = torch.tensor([[0.2, 0.8, 3], [0, 0, 0]])
    rows = pack(batch, scores, np.array([0, 2, 3]))
    ids = np.array([b"a", b"b", b"c", b"d"])
    ranked = unpack(rows[0], ids)
    assert [r.asin for r in ranked] == ["a", "c"]
    assert ranked[0].evidence["proposal_rank"] == 2
    assert ranked[0].evidence["image"] == 0.25
    assert ranked[0].evidence["adamic_adar"] == pytest.approx(3)
    assert unpack(rows[1], ids) == []


def test_empty_training_labels_fail_before_reading_vectors():
    from types import SimpleNamespace

    from offline.stages.partner_pipeline import training_data

    with pytest.raises(ValueError, match="No validation pairs"):
        training_data(SimpleNamespace(split="train"), [0], [], "cpu")


def test_verify_refits_in_isolation_and_detects_parameter_drift(tmp_path, monkeypatch):
    import json

    from offline.stages import partner_pipeline as pipeline

    model = tmp_path / "model.json"
    original = {"queries": 5, "parameters": {"x": [1]}, "losses": [2, 1]}
    model.write_text(json.dumps(original))
    review = tmp_path / "a.parquet"
    review.write_bytes(b"reviews")
    monkeypatch.setattr(pipeline, "MODEL", model)
    monkeypatch.setattr(pipeline, "REVIEWS_DIR", tmp_path)

    def fit(device, count, *, destination, fit_manifest):
        assert device == "cpu" and count == 5
        assert destination != model and fit_manifest.parent == destination.parent
        destination.write_text(json.dumps(original))

    monkeypatch.setattr(pipeline, "train", fit)
    report = tmp_path / "check.json"
    pipeline.verify("cpu", report)
    evidence = json.loads(report.read_text())
    assert evidence["identical_state"] and evidence["peak_allocated_mib"] is None
    assert evidence["reviews"]["a.parquet"] == pipeline.checksum(review)
    original["parameters"]["x"] = [2]
    with pytest.raises(ValueError, match="parameters"):
        pipeline.verify("cpu", report)
    assert json.loads(model.read_text())["parameters"]["x"] == [1]


def test_checkpoint_comparison_separates_numeric_drift_from_metadata():
    from offline.stages.partner_pipeline import compare_state

    ref = {"seed": 42, "mean": [1.0]}
    assert compare_state(ref, dict(ref, mean=[1.000001]))["mean"] == pytest.approx(1e-6)
    for change in [dict(seed=43), dict(mean=[1, 1]), dict(mean=[float("nan")])]:
        with pytest.raises(ValueError):
            compare_state(ref, dict(ref, **change))


def test_build_checks_inputs_and_records_storage(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    from offline.stages import partner_pipeline as pipeline

    model = tmp_path / "model.json"
    model.write_text(json.dumps({"inputs": {"text": "abc"}, "fit_split": "validation"}))
    monkeypatch.setattr(pipeline, "MODEL", model)
    monkeypatch.setattr(pipeline, "input_hashes", lambda: {"text": "changed"})
    report = tmp_path / "report.json"
    with pytest.raises(ValueError, match="inputs"):
        pipeline.build("cpu", report=report)
    assert not report.exists()
    monkeypatch.setattr(pipeline, "input_hashes", lambda: {"text": "abc"})
    monkeypatch.setattr(pipeline, "adjacency", lambda split: SimpleNamespace(ids=[b"a", b"b"]))
    monkeypatch.setattr(pipeline, "compile_rows", lambda *args: np.empty((2, 100)))

    def publish(folder, graph, table, metadata):
        path = tmp_path / "index.json"
        data = tmp_path / "table.npy"
        data.write_bytes(b"abc")
        path.write_text(
            json.dumps({"file": data.name, "sha256": pipeline.checksum(data), "metadata": metadata})
        )
        return path

    monkeypatch.setattr(pipeline, "publish", publish)
    pipeline.build("cpu", report=report)
    result = json.loads(report.read_text())
    assert result["model_sha256"] == pipeline.checksum(model)
    assert result["anchors"] == 2 and result["storage_bytes"] == 3


def test_large_proposal_ranks_survive_serialization():
    from core.partners import WIDE_ROW

    ids = torch.arange(800)[None, :]
    batch = Batch(ids, torch.zeros(1, 800, len(FEATURES)), torch.ones(1, 800, dtype=torch.bool))
    with pytest.raises(ValueError, match="layout"):
        pack(batch, ids.float(), np.arange(800))
    rows = pack(batch, ids.float(), np.arange(800), layout=WIDE_ROW)
    assert rows[0, 0]["proposal"] == 800
    assert rows[0, 0]["item"] == 799
