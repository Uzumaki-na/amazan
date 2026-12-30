import pytest

torch = pytest.importorskip("torch")
from offline.stages import partner_tuning as tuning  # noqa: E402
from offline.stages.partner_model import FEATURES, Batch  # noqa: E402


def test_selection_requires_support_and_consistent_gains():
    assert tuning.choose([[0, 1]] * 299) == 0
    assert tuning.choose([[1, 1]] * 300) == 0
    assert tuning.choose([[0, 1]] * 300) == 1
    assert tuning.choose([[0, 1], [1, 0]] * 150) == 0


def test_expansion_preserves_seen_mask_and_original_prefix():
    x = torch.zeros(1, 4, len(FEATURES))
    x[0, :, FEATURES.index("users")] = torch.tensor([0, 2, 4, 5])
    batch = Batch(torch.tensor([[1, 3, 4, 6]]), x, torch.tensor([[True, True, False, True]]))
    scores = tuning.partition_scores(
        batch, lambda x, valid: torch.zeros(valid.shape).masked_fill(~valid, -torch.inf)
    )
    assert tuning.top(scores[0], batch.ids, 2).tolist() == [[1, 3]]
    assert tuning.top(scores[1], batch.ids, 4).tolist() == [[6, 3, 1, -1]]


def test_evaluation_rejects_observed_pairs(monkeypatch):
    class Graph:
        def degree(self, a):
            return 1

        def direct(self, a):
            return {"b"}

    monkeypatch.setattr(tuning, "warm_orders", lambda *args: [("a", [["b"]])])
    with pytest.raises(ValueError, match="Known pair"):
        tuning.evaluate(Graph(), {}, ["a"], {"a": {"c"}}, "cpu", {})


@pytest.mark.parametrize("choice", range(len(tuning.ADJUSTMENTS) + 1))
def test_compiled_policy_matches_benchmark(choice):
    batch = Batch(
        torch.arange(800)[None, :],
        torch.rand(1, 800, len(FEATURES)),
        torch.ones(1, 800, dtype=torch.bool),
    )

    def ranker(x, valid):
        return x[:, :, 0]

    selected, scores = tuning.selected_batch(batch, ranker, choice)
    all_scores = tuning.partition_scores(batch, ranker)
    expected = tuning.top(all_scores[max(0, choice - 1)], batch.ids, 800 if choice else 200)
    assert (tuning.top(scores, selected.ids, 800) == expected).all()
