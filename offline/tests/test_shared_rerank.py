import pytest


def test_shared_scoring_respects_each_pool_and_tie_order(monkeypatch):
    pytest.importorskip("ranx")
    from offline.stages import evaluate

    calls = []

    def score(pairs, *args):
        calls.extend(pairs)
        return [float(title == "abc") for _, title in pairs]

    monkeypatch.setattr(evaluate, "_score_pairs_with_reranker", score)
    titles = {"q": "query", "a": "abc", "b": "b", "c": "abc", "d": "d"}
    left, right = evaluate._rerank_pools(
        ["q"],
        [{"q": [("b", 4), ("a", 1), ("c", 0)]}, {"q": [("c", 0), ("d", 1), ("a", 2)]}],
        titles,
        None,
        None,
    )
    assert list(left["q"]) == ["a", "c", "b"]
    assert list(right["q"]) == ["c", "a", "d"]
    assert len(calls) == 3
    monkeypatch.setattr(evaluate, "_score_pairs_with_reranker", lambda *args: [])
    with pytest.raises(ValueError):
        evaluate._rerank_pools(["q"], [{"q": [("a", 0)]}], titles, None, None)


def test_length_buckets_restore_pair_order(monkeypatch):
    pytest.importorskip("ranx")
    from types import SimpleNamespace

    import torch

    from offline.stages import evaluate

    class Tokenizer:
        def __call__(self, pairs, **kwargs):
            return {"input_ids": [[len(a)] * len(a) for a, _ in pairs]}

        def pad(self, values, **kwargs):
            class Inputs(dict):
                def to(self, device):
                    return self

            rows = values["input_ids"]
            return Inputs(ids=torch.tensor([r[0] for r in rows]))

    def model(ids, **kwargs):
        return SimpleNamespace(logits=ids)

    monkeypatch.setattr(evaluate, "RERANKER_BACKEND", "torch")
    assert evaluate._score_pairs_with_reranker(
        [["abc", "x"], ["a", "y"], ["ab", "z"]], Tokenizer(), model, 2
    ) == [3.0, 1.0, 2.0]
