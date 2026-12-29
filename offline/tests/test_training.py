import pytest

torch = pytest.importorskip("torch")
from offline.stages.train_gnn import recall_at_k  # noqa: E402


def test_recall_is_edge_weighted_and_excludes_self():
    x = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0], [1.0, 0.1], [0.0, 1.0], [0.1, 1.0]])
    )
    edges = torch.tensor([[0, 0, 2], [1, 2, 3]])
    assert recall_at_k(x, edges, 1) == pytest.approx(4 / 6)
    assert recall_at_k(x, edges, 10) == 1.0
    assert recall_at_k(x, edges[:, :0]) is None


def test_training_uses_validation_only(monkeypatch):
    import numpy as np
    import polars as pl

    import offline.stages.train_gnn as train

    pytest.importorskip("torch_geometric")
    monkeypatch.setattr(train, "EPOCHS", 2)
    products = pl.DataFrame({"asin": list("abcd"), "cat": ["1"] * 4})
    text = products.select("asin").with_columns(
        pl.Series("embedding", [v.tobytes() for v in np.eye(4, 1024, dtype=np.float16)])
    )
    edges = pl.DataFrame(
        {
            "asin_a": ["a", "a", "b", "c", "a"],
            "asin_b": ["b", "c", "d", "d", "d"],
            "category_id": ["1"] * 5,
            "split": ["train", "train", "validation", "test", "test"],
        }
    )
    info, weights = train.train_category("1", products, edges, text)
    assert info["train_edges"] == 2
    assert info["validation_edges"] == 1
    assert np.isfinite(info["per_epoch_loss"]).all()
    assert all(t.device.type == "cpu" and torch.isfinite(t).all() for t in weights.values())


def test_cross_model_cosine_cannot_promote_other_partition():
    pytest.importorskip("ranx")
    from offline.stages import evaluate as ev

    text = torch.tensor([[1.0, 0.0], [0.7, 0.7], [0.65, 0.75]], device=ev.DEVICE)
    graph = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], device=ev.DEVICE)
    scores, _ = ev.evaluate_dense_gnn(
        ["a"], list("abc"), text, graph, 2, spaces={"a": "1", "b": "1", "c": "2"}
    )
    assert scores["a"]["b"] > scores["a"]["c"]


def test_benchmark_metrics_and_alignment(tmp_path):
    import numpy as np
    import polars as pl

    from offline.stages.benchmark_hybrid import matrix, metrics

    assert metrics([], {"a"}) == [0, 0, 0, 0, 0]
    assert metrics(["a"], {"a"}) == [1, 1, 1, 1, 1]
    path = tmp_path / "vec.parquet"
    pl.DataFrame(
        {
            "asin": ["a", "b"],
            "embedding": [np.array([i], dtype=np.float16).tobytes() for i in (1, 2)],
        }
    ).write_parquet(path)
    assert matrix(path, {"b": 0, "a": 1}, 1).tolist() == [[2], [1]]
    with pytest.raises(ValueError):
        matrix(path, {"b": 0, "a": 1, "missing": 2}, 1)


def test_calibration():
    from offline.stages.calibrate import calibrate

    fit = {"text": [(0.1, 0), (0.2, 0), (0.6, 1), (0.9, 1)]}
    report = calibrate(fit, {"text": [(0.15, 0), (0.85, 1)]})["text"]
    assert report["calibrated_brier"] < report["raw_brier"]
    assert report["probabilities"] == sorted(report["probabilities"])
    with pytest.raises(ValueError):
        calibrate(fit, {"image": [(0.5, 0)]})
