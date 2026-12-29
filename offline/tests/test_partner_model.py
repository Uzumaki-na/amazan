import numpy as np
import pytest

torch = pytest.importorskip("torch")

from offline.stages.partner_model import FEATURES, ProfileFeatures, fit, predict  # noqa: E402


def chain():
    # 0--1--2--3, 4--5. Each reviewer contributed one edge.
    return dict(
        offsets=np.array([0, 1, 3, 5, 6, 7, 8]),
        cols=np.array([1, 0, 2, 1, 3, 2, 5, 4]),
        mass=np.ones(8, np.float32),
        text=np.eye(6, dtype=np.float16),
        image=np.zeros((6, 3), dtype=np.float16),
        price=np.array([1, 2, 3, 4, 0, 0], np.float32),
        category=np.array([1, 0, 1, 2, 0, 0]),
        store=np.array([0, 1, 0, 0, 1, 1]),
    )


def test_sparse_paths_match_explicit_random_walk_and_exclude_seen():
    data = chain()
    features = ProfileFeatures(**data, device="cpu")
    batch = features.batch([0, 1], limit=12)
    assert batch.valid.sum(1).tolist() == [4, 3]
    assert set(batch.ids[0, batch.valid[0]].tolist()) == {2, 3, 4, 5}
    assert set(batch.ids[1, batch.valid[1]].tolist()) == {3, 4, 5}
    values = {
        i: dict(zip(FEATURES, v, strict=True))
        for i, v in zip(batch.ids[0].tolist(), batch.x[0].tolist(), strict=True)
    }
    assert np.expm1(values[2]["aa"]) == pytest.approx(1 / np.log(3), rel=1e-5)
    assert np.exp(values[2]["walk2"]) == pytest.approx(0.5)
    assert np.exp(values[3]["walk3"]) == pytest.approx(0.25)
    assert values[2]["same_store"] == 0 and values[2]["same_category"] == 1
    assert values[2]["image"] == 0
    assert torch.isfinite(batch.x).all()


def test_batch_size_does_not_change_features():
    model = ProfileFeatures(**chain(), device="cpu")
    a = model.batch([0, 1, 2, 3, 4, 5], limit=3)
    b = model.batch([2], limit=3)
    torch.testing.assert_close(a.ids[2], b.ids[0])
    torch.testing.assert_close(a.x[2], b.x[0])


def test_training_and_inference_ignore_padding_and_empty_queries():
    gen = np.random.default_rng(29)
    x = gen.normal(size=(120, 5, len(FEATURES))).astype(np.float16)
    valid = np.ones((len(x), 5), bool)
    valid[:, 4] = False
    y = np.zeros_like(valid)
    y[:115, 1] = True
    x[:, 1, 0] = 8
    x[:, 4, 0] = 100
    state = fit(x, y, valid, device="cpu", epochs=20, batch_size=16)
    assert state["training_queries"] == 115
    p = predict(state, torch.tensor(x, dtype=torch.float32), torch.from_numpy(valid))
    assert torch.isneginf(p[:, -1]).all()
    assert (p.argmax(1) == 1).float().mean() > 0.95
    with pytest.raises(ValueError):
        predict({**state, "features": []}, torch.from_numpy(x), torch.from_numpy(valid))
    with pytest.raises(ValueError):
        fit(x, np.zeros_like(y), valid, device="cpu")
    with pytest.raises(ValueError):
        fit(x, y | ~valid, valid, device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is optional")
def test_gpu_matches_cpu():
    cpu = ProfileFeatures(**chain(), device="cpu").batch([0, 1], limit=6)
    gpu = ProfileFeatures(**chain(), device="cuda").batch([0, 1], limit=6)
    # Compare in product order so tied candidate scores need no GPU-specific tie break.
    for i in range(2):
        expected = cpu.x[i, cpu.ids[i].argsort()]
        actual = gpu.x[i, gpu.ids[i].argsort()].cpu()
        torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.003)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is optional")
def test_gpu_sparse_reductions_are_repeatable_on_uneven_rows():
    from offline.stages.partner_model import aggregate

    rng = np.random.default_rng(43)
    n = 2048
    lengths = rng.integers(1, 100, size=n)
    lengths[0] = n
    cols = np.concatenate([np.sort(rng.choice(n, size=m, replace=False)) for m in lengths])
    offsets = np.r_[0, lengths.cumsum()]
    csr = torch.sparse_csr_tensor(
        torch.tensor(offsets, device="cuda", dtype=torch.int32),
        torch.tensor(cols, device="cuda", dtype=torch.int32),
        torch.rand(len(cols), device="cuda"),
        size=(n, n),
    )
    values = torch.rand((n, 64), device="cuda")
    expected = csr.cpu() @ values.cpu()
    first = aggregate(csr, values)
    torch.testing.assert_close(first.cpu(), expected, atol=1e-4, rtol=1e-5)
    for _ in range(6):
        assert torch.equal(first, aggregate(csr, values))
