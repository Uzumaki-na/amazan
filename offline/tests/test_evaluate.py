"""Story 2.7 — tests for the evaluation pipeline (ranx harness + helpers).

Promotes the manual sanity checks run on 2026-08-21 into a repeatable suite:
the ranx metric harness is validated against synthetic cases with known
answers, and the pure-logic helpers (TF-IDF indexing, top-K self-masking,
ASIN-keyed embedding join, data-driven findings) get branch coverage.

Run from the repo root with the ML venv (has ranx/torch/sklearn):
    .venv-ml/Scripts/python.exe -m pytest offline/tests -v
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ranx")
from ranx import Qrels, Run, evaluate  # noqa: E402

import offline.stages.evaluate as ev  # noqa: E402
from offline.stages.evaluate import (  # noqa: E402
    _key_findings,
    _load_embedding_matrix,
    _topk_from_sims,
    evaluate_tfidf,
)

METRICS = ["ndcg@10", "recall@10", "mrr@10"]


# ── ranx metric harness ────────────────────────────────────────────────


def test_ranx_perfect_run_scores_one() -> None:
    """A run that exactly matches the ground truth must score 1.0 everywhere."""
    qrels = Qrels({"a": {"x1": 1, "x2": 1}, "b": {"y1": 1}})
    run = Run({"a": {"x1": 10.0, "x2": 5.0}, "b": {"y1": 3.0}})
    res = evaluate(qrels, run, METRICS)
    assert res["ndcg@10"] == pytest.approx(1.0)
    assert res["recall@10"] == pytest.approx(1.0)
    assert res["mrr@10"] == pytest.approx(1.0)


def test_ranx_garbage_run_scores_zero() -> None:
    """A run containing only non-relevant docs must score 0.0 everywhere."""
    qrels = Qrels({"a": {"x1": 1, "x2": 1}, "b": {"y1": 1}})
    run = Run({"a": {"zz": 1.0}, "b": {"qq": 1.0}})
    res = evaluate(qrels, run, METRICS)
    assert res["ndcg@10"] == pytest.approx(0.0)
    assert res["recall@10"] == pytest.approx(0.0)
    assert res["mrr@10"] == pytest.approx(0.0)


def test_ranx_qrels_run_key_mismatch_raises() -> None:
    """ranx 0.3.21 asserts qrels.keys() == run.keys().

    This is why load_data() restricts Qrels to the sampled queries: the full
    225K-query test set would crash the evaluation at the metrics step
    (and, before that fix, silently mismatched the BM25 batch indexing too).
    """
    qrels = Qrels({"a": {"x1": 1}, "b": {"y1": 1}, "c": {"z1": 1}})
    run = Run({"a": {"x1": 1.0}, "b": {"y1": 1.0}})  # 'c' missing
    with pytest.raises(AssertionError, match="do not match"):
        evaluate(qrels, run, METRICS)


# ── retrieval helpers ──────────────────────────────────────────────────


def test_topk_from_sims_masks_self_and_orders_by_score() -> None:
    all_asins = ["A", "B", "C", "D"]
    sims = torch.tensor([[1.0, 0.9, 0.5, 0.7]])
    out = _topk_from_sims(sims, torch.tensor([0]), ["A"], all_asins, 2, 0)
    cands = out["A"]
    assert [a for a, _ in cands] == ["B", "D"]  # self excluded, score-ordered
    scores = [s for _, s in cands]
    assert scores == sorted(scores, reverse=True)


def test_topk_from_sims_maps_batch_via_start_offset() -> None:
    all_asins = ["A", "B", "C"]
    sims = torch.tensor([[0.1, 0.8, 0.3]])
    out = _topk_from_sims(sims, torch.tensor([1]), ["Q0", "Q1"], all_asins, 2, 1)
    assert set(out) == {"Q1"}  # batch row 0 belongs to sampled_queries[start + 0]
    assert "B" not in dict(out["Q1"])  # query itself masked


def test_tfidf_excludes_self_and_prefers_lexical_match() -> None:
    titles = {
        "A": "red running shoes",
        "B": "red running shoes size 10",
        "C": "blue kitchen kettle",
    }
    run = evaluate_tfidf(["A"], titles, ["A", "B", "C"], candidate_k=2)
    assert "A" not in run["A"]  # self-exclusion
    top = max(run["A"], key=run["A"].get)
    assert top == "B"  # lexical overlap wins over the unrelated doc


def test_load_embedding_matrix_joins_by_asin_and_zero_fills_missing(tmp_path, monkeypatch) -> None:
    """Rows must be matched by ASIN (permuted parquet order handled),
    missing ASINs become zero vectors, and the CPU path promotes to fp32."""
    monkeypatch.setattr(ev, "DEVICE", torch.device("cpu"))
    vec_a = np.ones(4, dtype=np.float16)
    vec_b = np.full(4, 2, dtype=np.float16)
    df = pl.DataFrame(
        # deliberately permuted vs corpus order, like graph.parquet
        {"asin": ["B", "A"], "embedding": [vec_b.tobytes(), vec_a.tobytes()]}
    )
    path = tmp_path / "emb.parquet"
    df.write_parquet(path)

    mat, missing = _load_embedding_matrix(path, ["A", "B", "C"])

    assert missing == 1  # 'C' absent from the parquet
    assert mat.dtype == torch.float32  # CPU tier promotes fp16 -> fp32
    assert mat[0].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert mat[1].tolist() == [2.0, 2.0, 2.0, 2.0]
    assert torch.count_nonzero(mat[2]) == 0


# ── data-driven report findings ────────────────────────────────────────


def _row(
    stage: str,
    ndcg: float,
    dprev: float,
    uprev: float,
    dbase: float,
    tbase: float,
) -> dict:
    return {
        "stage": stage,
        "ndcg@10": ndcg,
        "delta_vs_prev_ndcg": dprev,
        "uplift_vs_prev_pct": uprev,
        "delta_vs_tfidf_ndcg": dbase,
        "total_uplift_pct": tbase,
    }


def test_key_findings_match_five_stage_results() -> None:
    """5-stage report must compare Stage 4 (no rerank) vs best text-only, not Stage 5."""
    uplift = [
        _row("1. Lexical TF-IDF Baseline", 0.0178, 0.0, 0.0, 0.0, 0.0),
        _row("2. Dense", 0.0190, 0.0012, 6.74, 0.0012, 6.74),
        _row("3. Dense + Rerank", 0.0077, -0.0113, -59.47, -0.0101, -56.74),
        _row("4. Dense + GNN", 0.0300, 0.0223, 289.61, 0.0122, 68.54),
        _row("5. Dense + GNN + Rerank", 0.0135, -0.0165, -55.0, -0.0043, -24.16),
    ]
    dense_line, rerank_line, gnn_line, gnn_rerank_line = _key_findings(uplift)
    assert "outperform" in dense_line
    assert "DEMOTES" in rerank_line
    assert "dominant lift" in gnn_line
    assert "demotes" in gnn_rerank_line


def test_key_findings_flip_with_the_numbers() -> None:
    """Every branch is read off the data — flipped deltas must flip the wording."""
    uplift = [
        _row("1. Lexical TF-IDF Baseline", 0.0300, 0.0, 0.0, 0.0, 0.0),
        _row("2. Dense", 0.0290, -0.0010, -3.33, -0.0010, -3.33),
        _row("3. Dense + Rerank", 0.0310, 0.0020, 6.90, 0.0010, 3.33),
        _row("4. Dense + GNN + Rerank", 0.0250, -0.0060, -19.35, -0.0050, -16.67),
    ]
    dense_line, rerank_line, gnn_line = _key_findings(uplift)
    assert "does not beat lexical matching" in dense_line
    assert "sharpens" in rerank_line
    assert "does not beat text-only retrieval" in gnn_line
