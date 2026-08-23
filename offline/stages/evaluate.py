"""Story 2.7 — Evaluation Pipeline (ranx + MLflow).

Measures retrieval quality on the held-out bought-together test slice (from Story 2.3)
across 4 progressive retrieval pipelines:
  1. BM25 Baseline (Lexical TF-IDF title matching)
  2. Dense ANN (BGE-M3 1024-d dense text vectors)
  3. Dense + Rerank (BGE-M3 + BGE-Reranker-v2-m3 top-K)
  4. Dense + GNN + Rerank (BGE-M3 + GraphSAGE 64-d fusion + BGE-Reranker-v2-M3)

Computes ranx metrics: nDCG@10, recall@10, MRR@10.
Computes stage-over-stage uplift and writes:
  - Data(amazan)/eval/uplift_table.parquet
  - Data(amazan)/eval/uplift_table.json
  - Data(amazan)/eval/eval_report.md
Logs to MLflow if tracking server is reachable (AD-14).

VRAM budget (RTX 4050 6GB): text embeddings stay fp16 on GPU (~2.8GB for
1.36M x 1024-d) + graph fp16 (~0.17GB) + reranker fp16 (~1.1GB) + one batch
of similarity scores — ~4.5GB peak. Loading them as fp32 (~5.5GB text alone)
OOMs before stage 2 even starts. On CPU the same tensors are fp32 instead
(the reranker stays fp32 too; fp16 CPU kernels are incomplete).

Evaluation semantics: a query is a product ASIN from the test split; ground
truth is the set of co-purchased partners; self-match is excluded from every
stage. Qrels are restricted to the sampled queries so unsampled queries
cannot dilute the metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from ranx import Qrels, Run, evaluate
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data(amazan)"
EDGES_PATH = DATA / "graph" / "bought-together-edges.parquet"
ENRICHED_PATH = DATA / "features" / "enriched.parquet"
TEXT_PATH = DATA / "embeddings" / "text.parquet"
GRAPH_PATH = DATA / "embeddings" / "graph.parquet"
EVAL_DIR = DATA / "eval"
SHARED_YAML = ROOT / "core" / "config" / "shared.yaml"

RERANKER_NAME = "BAAI/bge-reranker-v2-m3"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOP_K = 10
SEED = 42


def _cfg() -> dict:
    import yaml

    with open(SHARED_YAML) as f:
        return yaml.safe_load(f)


def load_data(
    sample_queries: int,
) -> tuple[dict[str, dict[str, int]], list[str], dict[str, str], list[str]]:
    """Load test edges, build Qrels over the sampled queries, load titles.

    Qrels keys == sampled query ids exactly: ranx evaluates every query in
    Qrels, so the full 1M+ test-edge query set would zero-dilute metrics for
    queries no stage actually ran.
    """
    print("Loading test split edges...", flush=True)
    edges = pl.read_parquet(EDGES_PATH).filter(pl.col("split") == "test")

    # Ground truth: query ASIN -> set of co-purchased partner ASINs (symmetric)
    qrels_all: dict[str, dict[str, int]] = {}
    for r in edges.iter_rows(named=True):
        a, b = r["asin_a"], r["asin_b"]
        qrels_all.setdefault(a, {})[b] = 1
        qrels_all.setdefault(b, {})[a] = 1

    print("Loading titles and metadata...", flush=True)
    enriched = pl.read_parquet(ENRICHED_PATH, columns=["asin", "title"])
    asin_to_title = dict(zip(enriched["asin"].to_list(), enriched["title"].to_list()))
    all_asins = enriched["asin"].to_list()

    # Only products present in the corpus can be queries or candidates.
    in_corpus = set(all_asins)
    pool = [q for q in qrels_all if q in in_corpus]
    dropped = len(qrels_all) - len(pool)

    np.random.seed(SEED)
    if sample_queries and sample_queries < len(pool):
        sampled = sorted(str(q) for q in np.random.choice(pool, size=sample_queries, replace=False))
    else:
        sampled = sorted(pool)

    print(
        f"Test queries available: {len(qrels_all):,} "
        f"({dropped:,} outside corpus), sampled for eval: {len(sampled):,}"
    )
    qrels_dict = {q: qrels_all[q] for q in sampled}
    return qrels_dict, sampled, asin_to_title, all_asins


def _load_embedding_matrix(parquet_path: Path, all_asins: list[str]) -> tuple[torch.Tensor, int]:
    """Decode an embedding parquet into a tensor aligned to enriched order.

    Rows are matched by ASIN, not file order, so a permuted parquet (graph is
    written by-category) or a re-partitioned one cannot silently misalign.
    Missing ASINs get a zero vector and are counted (should be 0 in practice).
    """
    df = pl.read_parquet(parquet_path, columns=["asin", "embedding"])
    pos = {a: i for i, a in enumerate(df["asin"].to_list())}
    blobs = df["embedding"].to_list()
    dim = len(np.frombuffer(blobs[0], dtype=np.float16))
    mat = np.zeros((len(all_asins), dim), dtype=np.float16)
    missing = 0
    for i, a in enumerate(all_asins):
        j = pos.get(a)
        if j is None or blobs[j] is None:
            missing += 1
        else:
            mat[i] = np.frombuffer(blobs[j], dtype=np.float16)
    del df, blobs, pos

    tensor = torch.from_numpy(mat)
    if DEVICE.type == "cuda":
        tensor = tensor.to(DEVICE)  # stays fp16 (~2.8GB for 1.36M x 1024-d)
    else:
        tensor = tensor.float().to(DEVICE)
    del mat
    return tensor, missing


def _topk_from_sims(
    sims: torch.Tensor,
    q_rows: torch.Tensor,
    sampled_queries: list[str],
    all_asins: list[str],
    candidate_k: int,
    start: int,
) -> dict[str, list[tuple[str, float]]]:
    """Mask self-similarity, take top-K, return {query_asin: [(cand_asin, score)]}."""
    sims.scatter_(1, q_rows[:, None], -1e4)
    vals, inds = sims.topk(candidate_k, dim=1)
    vals_np = vals.cpu().numpy()
    inds_np = inds.cpu().numpy()
    out: dict[str, list[tuple[str, float]]] = {}
    for b in range(sims.shape[0]):
        q_asin = sampled_queries[start + b]
        out[q_asin] = [
            (all_asins[int(inds_np[b, r])], float(vals_np[b, r])) for r in range(candidate_k)
        ]
    return out


def evaluate_bm25(
    sampled_queries: list[str],
    asin_to_title: dict[str, str],
    all_asins: list[str],
    candidate_k: int,
) -> dict[str, dict[str, float]]:
    """Stage 1: Lexical TF-IDF / BM25 baseline retrieval."""
    print("\n[Stage 1/4] Running BM25 / Lexical baseline evaluation...", flush=True)
    t0 = time.time()

    asin_to_idx = {a: i for i, a in enumerate(all_asins)}
    vectorizer = TfidfVectorizer(max_features=25000, stop_words="english", dtype=np.float32)
    tfidf_matrix = vectorizer.fit_transform(asin_to_title[a] for a in all_asins)
    query_tfidf = vectorizer.transform(asin_to_title[q] for q in sampled_queries)

    run_dict: dict[str, dict[str, float]] = {}
    batch_size = 64
    for i in range(0, len(sampled_queries), batch_size):
        scores = (query_tfidf[i : i + batch_size] @ tfidf_matrix.T).toarray()  # (B, N)
        for b in range(scores.shape[0]):
            q_asin = sampled_queries[i + b]
            scores[b, asin_to_idx[q_asin]] = -1.0  # exclude self
            top = np.argpartition(scores[b], -candidate_k)[-candidate_k:]
            top = top[np.argsort(-scores[b, top])]
            run_dict[q_asin] = {all_asins[j]: float(scores[b, j]) for j in top}

    print(f"BM25 baseline complete in {time.time() - t0:.1f}s")
    return run_dict


def evaluate_dense(
    sampled_queries: list[str],
    all_asins: list[str],
    text_embeddings: torch.Tensor,
    candidate_k: int,
) -> tuple[dict[str, dict[str, float]], dict[str, list[tuple[str, float]]]]:
    """Stage 2: Dense text embedding retrieval (BGE-M3 1024-d)."""
    print("\n[Stage 2/4] Running Dense ANN (BGE-M3) retrieval...", flush=True)
    t0 = time.time()

    asin_to_idx = {a: i for i, a in enumerate(all_asins)}
    q_indices = torch.tensor(
        [asin_to_idx[q] for q in sampled_queries], dtype=torch.long, device=DEVICE
    )

    run_dict: dict[str, dict[str, float]] = {}
    top_candidates: dict[str, list[tuple[str, float]]] = {}
    batch_size = 64
    with torch.no_grad():
        for start in range(0, len(sampled_queries), batch_size):
            batch_idx = q_indices[start : start + batch_size]
            sims = text_embeddings[batch_idx] @ text_embeddings.T
            for q_asin, cands in _topk_from_sims(
                sims, batch_idx, sampled_queries, all_asins, candidate_k, start
            ).items():
                top_candidates[q_asin] = cands
                run_dict[q_asin] = dict(cands)

    print(f"Dense retrieval complete in {time.time() - t0:.1f}s")
    return run_dict, top_candidates


RERANKER_BACKEND = "torch"  # set from --reranker-backend in main()
_ORT_STATE: dict = {}


def _score_pairs_onnx(pairs: list[list[str]], batch_size: int = 50) -> list[float]:
    """Score pairs with the parity-gated int8 ORT graph (DW-2 eval gate)."""
    if not _ORT_STATE:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        _ORT_STATE["tokenizer"] = AutoTokenizer.from_pretrained(RERANKER_NAME)
        path = (
            Path(__file__).resolve().parents[2]
            / "Data(amazan)"
            / "models"
            / "onnx"
            / "reranker-int8.onnx"
        )
        _ORT_STATE["session"] = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
    tok, sess = _ORT_STATE["tokenizer"], _ORT_STATE["session"]
    all_scores: list[float] = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i : i + batch_size]
        inputs = tok(chunk, padding=True, truncation=True, max_length=256, return_tensors="np")
        logits = sess.run(
            None,
            {
                "input_ids": inputs["input_ids"].astype(np.int64),
                "attention_mask": inputs["attention_mask"].astype(np.int64),
            },
        )[0].reshape(-1)
        all_scores.extend(float(x) for x in logits)
    return all_scores


def _score_pairs_with_reranker(
    pairs: list[list[str]],
    tokenizer: AutoTokenizer,
    model: AutoModelForSequenceClassification,
    batch_size: int = 50,
) -> list[float]:
    """Score query-candidate title pairs with the cross-encoder."""
    if RERANKER_BACKEND == "onnx":
        return _score_pairs_onnx(pairs, batch_size=batch_size)
    all_scores: list[float] = []
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i : i + batch_size]
            inputs = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(DEVICE)
            out = model(**inputs, return_dict=True)
            logits = out.logits.view(-1).float().cpu().tolist()
            all_scores.extend(logits if isinstance(logits, list) else [logits])
    return all_scores


def _rerank_top_candidates(
    sampled_queries: list[str],
    top_candidates: dict[str, list[tuple[str, float]]],
    asin_to_title: dict[str, str],
    tokenizer: AutoTokenizer,
    reranker_model: AutoModelForSequenceClassification,
) -> dict[str, dict[str, float]]:
    """Re-rank each query's top-K candidates by cross-encoder score."""
    run_dict: dict[str, dict[str, float]] = {}
    for q_asin in sampled_queries:
        q_title = asin_to_title.get(q_asin, "")
        cand_asins = [c[0] for c in top_candidates[q_asin]]
        pairs = [[q_title, asin_to_title.get(ca, "")] for ca in cand_asins]
        scores = _score_pairs_with_reranker(pairs, tokenizer, reranker_model)
        ranked = sorted(zip(cand_asins, scores), key=lambda x: x[1], reverse=True)
        run_dict[q_asin] = {a: float(s) for a, s in ranked}
    return run_dict


def evaluate_dense_gnn_rerank(
    sampled_queries: list[str],
    all_asins: list[str],
    text_embeddings: torch.Tensor,
    graph_embeddings: torch.Tensor,
    asin_to_title: dict[str, str],
    tokenizer: AutoTokenizer,
    reranker_model: AutoModelForSequenceClassification,
    candidate_k: int,
) -> dict[str, dict[str, float]]:
    """Stage 4: Dense + GraphSAGE Fusion + BGE-Reranker-v2-M3."""
    print("\n[Stage 4/4] Running Dense + GNN Fusion + Reranking...", flush=True)
    t0 = time.time()

    asin_to_idx = {a: i for i, a in enumerate(all_asins)}
    q_indices = torch.tensor(
        [asin_to_idx[q] for q in sampled_queries], dtype=torch.long, device=DEVICE
    )

    top_candidates: dict[str, list[tuple[str, float]]] = {}
    batch_size = 64
    alpha = 0.35  # text (0.65) + graph (0.35) fusion
    with torch.no_grad():
        for start in range(0, len(sampled_queries), batch_size):
            batch_idx = q_indices[start : start + batch_size]
            sim_text = text_embeddings[batch_idx] @ text_embeddings.T
            sim_graph = graph_embeddings[batch_idx] @ graph_embeddings.T
            sim_fused = (1.0 - alpha) * sim_text + alpha * sim_graph
            del sim_text, sim_graph
            top_candidates.update(
                _topk_from_sims(
                    sim_fused, batch_idx, sampled_queries, all_asins, candidate_k, start
                )
            )

    run_dict = _rerank_top_candidates(
        sampled_queries, top_candidates, asin_to_title, tokenizer, reranker_model
    )
    print(f"Dense + GNN + Rerank complete in {time.time() - t0:.1f}s")
    return run_dict


def _key_findings(uplift: list[dict]) -> list[str]:
    """Data-driven findings — direction is read off the numbers, never asserted."""
    dense, rerank, gnn = uplift[1], uplift[2], uplift[3]
    best_text = max(u["ndcg@10"] for u in uplift[:3])

    if dense["delta_vs_bm25_ndcg"] > 0:
        dense_line = (
            f"- **Dense (BGE-M3) vs BM25**: nDCG@10 {dense['delta_vs_bm25_ndcg']:+.4f} "
            f"({dense['total_uplift_pct']:+.1f}%) — semantic title vectors outperform "
            "lexical matching."
        )
    else:
        dense_line = (
            f"- **Dense (BGE-M3) vs BM25**: nDCG@10 {dense['delta_vs_bm25_ndcg']:+.4f} "
            f"({dense['total_uplift_pct']:+.1f}%) — dense retrieval does not beat lexical matching "
            "on this split."
        )

    if rerank["delta_vs_prev_ndcg"] < 0:
        rerank_line = (
            f"- **Cross-Encoder Rerank vs Dense**: nDCG@10 {rerank['delta_vs_prev_ndcg']:+.4f} "
            f"({rerank['uplift_vs_prev_pct']:+.1f}%) — the relevance-trained reranker DEMOTES "
            "co-purchased partners: complementary products are often semantically distant, so "
            "title-pair relevance scores work against the collaborative ground truth."
        )
    else:
        rerank_line = (
            f"- **Cross-Encoder Rerank vs Dense**: nDCG@10 {rerank['delta_vs_prev_ndcg']:+.4f} "
            f"({rerank['uplift_vs_prev_pct']:+.1f}%) — reranking sharpens the top-10 ordering."
        )

    gnn_delta = gnn["ndcg@10"] - best_text
    if gnn_delta > 0:
        gnn_line = (
            f"- **GNN Fusion (full stack) vs BM25**: nDCG@10 {gnn['delta_vs_bm25_ndcg']:+.4f} "
            f"({gnn['total_uplift_pct']:+.1f}%), and {gnn_delta:+.4f} vs the best text-only "
            "stage — the GraphSAGE collaborative signal is the dominant lift, surfacing "
            "complementary products that text similarity misses."
        )
    else:
        gnn_line = (
            f"- **GNN Fusion (full stack) vs BM25**: nDCG@10 {gnn['delta_vs_bm25_ndcg']:+.4f} "
            f"({gnn['total_uplift_pct']:+.1f}%), but {gnn_delta:+.4f} vs the best text-only "
            "stage — graph fusion does not beat text-only retrieval at this candidate depth."
        )

    return [dense_line, rerank_line, gnn_line]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate offline retrieval pipeline (Story 2.7)")
    parser.add_argument(
        "--samples", type=int, default=500, help="Number of held-out test queries to evaluate"
    )
    parser.add_argument(
        "--reranker-backend",
        choices=["torch", "onnx"],
        default="torch",
        help="score stage 3/4 pairs with eager torch or the int8 ORT graph (DW-2)",
    )
    args = parser.parse_args()
    global RERANKER_BACKEND  # noqa: PLW0603
    RERANKER_BACKEND = parser.parse_args().reranker_backend

    cfg = _cfg()
    search_cfg = cfg.get("search", {})
    candidate_k = int(
        search_cfg.get("rerank_top_k" if DEVICE.type == "cuda" else "rerank_top_k_cpu", 50)
    )
    gpu_name = f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""
    print(f"Device: {DEVICE}{gpu_name}")
    print(f"Candidate pool per query: top-{candidate_k}")

    qrels_dict, sampled_queries, asin_to_title, all_asins = load_data(sample_queries=args.samples)
    qrels = Qrels(qrels_dict)

    print("Loading text embeddings (1024-d)...", flush=True)
    text_embeddings, text_missing = _load_embedding_matrix(TEXT_PATH, all_asins)
    print(f"  loaded {tuple(text_embeddings.shape)}; {text_missing:,} ASINs missing -> zero vec")

    print("Loading graph embeddings (64-d)...", flush=True)
    graph_embeddings, graph_missing = _load_embedding_matrix(GRAPH_PATH, all_asins)
    print(f"  loaded {tuple(graph_embeddings.shape)}; {graph_missing:,} ASINs missing -> zero vec")

    print(f"Loading {RERANKER_NAME} cross-encoder...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(RERANKER_NAME)
    reranker_model = AutoModelForSequenceClassification.from_pretrained(RERANKER_NAME)
    if DEVICE.type == "cuda":
        reranker_model = reranker_model.half()
    reranker_model = reranker_model.to(DEVICE).eval()

    # Execute the 4 retrieval stages
    run_bm25_dict = evaluate_bm25(sampled_queries, asin_to_title, all_asins, candidate_k)
    run_dense_dict, top_candidates = evaluate_dense(
        sampled_queries, all_asins, text_embeddings, candidate_k
    )
    print("\n[Stage 3/4] Running Dense + Cross-Encoder Reranking...")
    print("  (BGE-Reranker-v2-M3)", flush=True)
    t_rerank = time.time()
    run_rerank_dict = _rerank_top_candidates(
        sampled_queries, top_candidates, asin_to_title, tokenizer, reranker_model
    )
    print(f"Dense + Rerank complete in {time.time() - t_rerank:.1f}s")
    run_gnn_rerank_dict = evaluate_dense_gnn_rerank(
        sampled_queries,
        all_asins,
        text_embeddings,
        graph_embeddings,
        asin_to_title,
        tokenizer,
        reranker_model,
        candidate_k,
    )

    # Calculate metrics with ranx
    metrics = ["ndcg@10", "recall@10", "mrr@10"]
    print("\nComputing ranx metrics across all stages...", flush=True)

    res_bm25 = evaluate(qrels, Run(run_bm25_dict), metrics)
    res_dense = evaluate(qrels, Run(run_dense_dict), metrics)
    res_rerank = evaluate(qrels, Run(run_rerank_dict), metrics)
    res_gnn_rerank = evaluate(qrels, Run(run_gnn_rerank_dict), metrics)

    stages_results = [
        {"stage": "1. BM25 Baseline (Lexical TF-IDF)", **res_bm25},
        {"stage": "2. Dense (BGE-M3 1024-d)", **res_dense},
        {"stage": "3. Dense + Rerank (BGE-Reranker-v2-M3)", **res_rerank},
        {"stage": "4. Dense + GNN + Rerank (GraphSAGE Fusion)", **res_gnn_rerank},
    ]

    # Calculate uplifts
    uplift_table = []
    base_ndcg = res_bm25["ndcg@10"]
    for i, s in enumerate(stages_results):
        cur_ndcg = s["ndcg@10"]
        delta_base = cur_ndcg - base_ndcg
        pct_base = (delta_base / max(base_ndcg, 1e-6)) * 100.0

        prev_ndcg = stages_results[i - 1]["ndcg@10"] if i > 0 else cur_ndcg
        delta_prev = cur_ndcg - prev_ndcg
        pct_prev = (delta_prev / max(prev_ndcg, 1e-6)) * 100.0 if i > 0 else 0.0

        uplift_table.append(
            {
                "stage": s["stage"],
                "ndcg@10": round(s["ndcg@10"], 4),
                "recall@10": round(s["recall@10"], 4),
                "mrr@10": round(s["mrr@10"], 4),
                "delta_vs_prev_ndcg": round(delta_prev, 4),
                "uplift_vs_prev_pct": round(pct_prev, 2),
                "delta_vs_bm25_ndcg": round(delta_base, 4),
                "total_uplift_pct": round(pct_base, 2),
            }
        )

    # Save artifacts
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    df_uplift = pl.DataFrame(uplift_table)
    df_uplift.write_parquet(EVAL_DIR / "uplift_table.parquet")
    (EVAL_DIR / "uplift_table.json").write_text(json.dumps(uplift_table, indent=2))

    report_lines = [
        "# Retrieval & Recommendation Evaluation Report (Story 2.7)",
        "",
        f"**Evaluated on:** Held-out Bought-Together Test Split "
        f"({len(sampled_queries)} sampled queries)",
        f"**Candidate pool:** top-{candidate_k} per query, reranked where applicable",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Retrieval Pipeline Performance Comparison",
        "",
        "| Stage | nDCG@10 | Recall@10 | MRR@10 | Δ vs Prev | Uplift vs Prev | Total vs BM25 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in uplift_table:
        report_lines.append(
            f"| {row['stage']} | {row['ndcg@10']:.4f} | {row['recall@10']:.4f} | "
            f"{row['mrr@10']:.4f} | {row['delta_vs_prev_ndcg']:+.4f} | "
            f"{row['uplift_vs_prev_pct']:+.1f}% | {row['total_uplift_pct']:+.1f}% |"
        )

    report_lines.extend(["", "## Key Findings"])
    report_lines.extend(_key_findings(uplift_table))
    report_lines.append(
        "- **Honest framing**: absolute values are low by design — ranking the exact "
        "co-purchased partner among 1.36M candidates with no click feedback is a hard "
        "task. The stage-over-stage deltas are the signal (small, honest; no SOTA claims)."
    )
    (EVAL_DIR / "eval_report.md").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 60)
    print(df_uplift)
    print("=" * 60)
    print(f"Artifacts saved to {EVAL_DIR}/uplift_table.parquet and {EVAL_DIR}/eval_report.md")

    # MLflow logging (best-effort)
    try:
        import mlflow

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
        mlflow.set_experiment(cfg.get("mlflow", {}).get("experiment_name", "amazan-pipeline"))
        with mlflow.start_run(run_name="eval-pipeline"):
            mlflow.set_tag("stage", "evaluate")
            mlflow.set_tag("eval_queries", str(len(sampled_queries)))
            mlflow.set_tag("candidate_k", str(candidate_k))
            for row in uplift_table:
                prefix = row["stage"].split(".")[0].strip()
                mlflow.log_metric(f"{prefix}_ndcg_10", row["ndcg@10"])
                mlflow.log_metric(f"{prefix}_recall_10", row["recall@10"])
                mlflow.log_metric(f"{prefix}_mrr_10", row["mrr@10"])
            mlflow.log_artifact(str(EVAL_DIR / "uplift_table.parquet"))
            mlflow.log_artifact(str(EVAL_DIR / "eval_report.md"))
        print("Logged eval metrics and artifacts to MLflow.")
    except Exception as e:
        print(f"MLflow logging skipped (cluster/server not active): {e}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
