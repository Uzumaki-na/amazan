"""Story 2.7 — Evaluation Pipeline (ranx + MLflow).

Measures retrieval quality on the user-held-out bought-together test slice
(from Story 2.3) across 5 progressive retrieval stages plus non-neural 2-hop
graph baselines (Common Neighbors, Adamic-Adar):
  1. Lexical TF-IDF Baseline (TfidfVectorizer cosine/dot-product matching)
  2. Dense ANN (BGE-M3 1024-d dense text vectors)
  3. Dense + Rerank (BGE-M3 + BGE-Reranker-v2-M3 top-K)
  4. Dense + GNN (BGE-M3 + GraphSAGE 64-d fusion, cold-start guarded)
  5. Dense + GNN + Rerank (fusion + BGE-Reranker-v2-M3 top-K)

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.adapters.model_files import local_transformers_model  # noqa: E402

DATA = ROOT / "Data(amazan)"
EDGES_PATH = DATA / "graph" / "edges-v2.parquet"
ENRICHED_PATH = DATA / "features" / "enriched.parquet"
TEXT_PATH = DATA / "embeddings" / "text.parquet"
GRAPH_PATH = DATA / "embeddings" / "graph_train_only.parquet"
EVAL_DIR = DATA / "eval"
SHARED_YAML = ROOT / "core" / "config" / "shared.yaml"

RERANKER_NAME = "BAAI/bge-reranker-v2-m3"


def _resolve_reranker_path() -> str:
    """Resolve reranker from local staging dir / HF cache without hitting the Hub."""
    model_dir = Path(os.environ.get("SERVING_MODEL_DIR", str(DATA / "models" / "serving")))
    return local_transformers_model(model_dir, RERANKER_NAME)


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

    # Stream into numpy/CPU then move with pin-free copy to avoid Windows WDDM spikes
    tensor = torch.from_numpy(mat)
    if DEVICE.type == "cuda":
        tensor = tensor.to(DEVICE, non_blocking=False)  # stays fp16 (~2.8GB for 1.36M x 1024-d)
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


def evaluate_tfidf(
    sampled_queries: list[str],
    asin_to_title: dict[str, str],
    all_asins: list[str],
    candidate_k: int,
) -> dict[str, dict[str, float]]:
    """Stage 1: Lexical TF-IDF baseline retrieval."""
    print("\n[Stage 1/5] Running Lexical TF-IDF baseline evaluation...", flush=True)
    t0 = time.time()

    asin_to_idx = {a: i for i, a in enumerate(all_asins)}
    vectorizer = TfidfVectorizer(max_features=25000, stop_words="english", dtype=np.float32)
    tfidf_matrix = vectorizer.fit_transform(asin_to_title[a] for a in all_asins)
    query_tfidf = tfidf_matrix[[asin_to_idx[q] for q in sampled_queries]]
    inverted = tfidf_matrix.T.tocsr()
    del tfidf_matrix

    run_dict: dict[str, dict[str, float]] = {}
    batch_size = 64
    for i in range(0, len(sampled_queries), batch_size):
        scores = (query_tfidf[i : i + batch_size] @ inverted).toarray()  # (B, N)
        for b in range(scores.shape[0]):
            q_asin = sampled_queries[i + b]
            scores[b, asin_to_idx[q_asin]] = -1.0  # exclude self
            top = np.argpartition(scores[b], -candidate_k)[-candidate_k:]
            top = top[np.argsort(-scores[b, top])]
            run_dict[q_asin] = {all_asins[j]: float(scores[b, j]) for j in top}

    print(f"Lexical TF-IDF baseline complete in {time.time() - t0:.1f}s")
    return run_dict


evaluate_bm25 = evaluate_tfidf  # backward-compatible alias


def evaluate_dense(
    sampled_queries: list[str],
    all_asins: list[str],
    text_embeddings: torch.Tensor,
    candidate_k: int,
) -> tuple[dict[str, dict[str, float]], dict[str, list[tuple[str, float]]]]:
    """Stage 2: Dense text embedding retrieval (BGE-M3 1024-d)."""
    print("\n[Stage 2/5] Running Dense ANN (BGE-M3) retrieval...", flush=True)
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

        _ORT_STATE["tokenizer"] = AutoTokenizer.from_pretrained(_resolve_reranker_path())
        path = (
            Path(__file__).resolve().parents[2]
            / "Data(amazan)"
            / "models"
            / "onnx"
            / "reranker-int8.onnx"
        )
        _ORT_STATE["session"] = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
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
    if not pairs:
        return []
    # Sort by true token count. Restoring the permutation preserves the policy's tie order.
    encoded = tokenizer(pairs, padding=False, truncation=True, max_length=256)
    order = sorted(range(len(pairs)), key=lambda i: len(encoded["input_ids"][i]))
    scores = np.empty(len(order), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            inputs = tokenizer.pad(
                {key: [values[i] for i in rows] for key, values in encoded.items()},
                padding=True,
                return_tensors="pt",
            ).to(DEVICE)
            logits = model(**inputs, return_dict=True).logits.view(-1)
            if logits.numel() != len(rows):
                raise ValueError("Unexpected number of reranker scores")
            scores[rows] = logits.float().cpu().numpy()
    return scores.tolist()


def _rerank_top_candidates(
    sampled_queries: list[str],
    top_candidates: dict[str, list[tuple[str, float]]],
    asin_to_title: dict[str, str],
    tokenizer: AutoTokenizer,
    reranker_model: AutoModelForSequenceClassification,
) -> dict[str, dict[str, float]]:
    return _rerank_pools(
        sampled_queries, [top_candidates], asin_to_title, tokenizer, reranker_model
    )[0]


def _rerank_pools(queries, pools, titles, tokenizer, model):
    """Share title-pair inference across policies. Retain each pool's original tie order."""
    outputs = [{} for _ in pools]
    total = unique = 0
    for start in range(0, len(queries), 128):
        batch = queries[start : start + 128]

        def pair(q, a):
            return titles.get(q, ""), titles.get(a, "")

        pairs = {pair(q, a) for q in batch for pool in pools for a, _ in pool[q]}
        ordered = sorted(pairs, key=lambda p: (len(p[0]) + len(p[1]), p))
        logits = _score_pairs_with_reranker([list(p) for p in ordered], tokenizer, model)
        if not np.isfinite(logits).all():
            raise ValueError("Invalid reranker output")
        scores = dict(zip(ordered, logits, strict=True))
        unique += len(scores)
        print(f"Reranked {start + len(batch)}/{len(queries)} queries; {unique:,} pairs", flush=True)
        for pool, output in zip(pools, outputs, strict=True):
            for q in batch:
                total += len(pool[q])
                ranked = [(a, float(scores[pair(q, a)])) for a, _ in pool[q]]
                output[q] = dict(sorted(ranked, key=lambda x: x[1], reverse=True))
    print(f"Scored {unique:,} distinct pairs for {total:,} candidates")
    return outputs


def evaluate_dense_gnn(
    sampled_queries: list[str],
    all_asins: list[str],
    text_embeddings: torch.Tensor,
    graph_embeddings: torch.Tensor,
    candidate_k: int,
    *,
    spaces: dict[str, str],
) -> tuple[dict[str, dict[str, float]], dict[str, list[tuple[str, float]]]]:
    """Stage 4: Dense + GraphSAGE Fusion (no reranker).

    Cold-start queries absent from the train
    graph fall back to pure dense text similarity (alpha=0.0) instead of being
    degraded by an isolated GNN root-transform vector.
    """
    print("\n[Stage 4/5] Running Dense + GNN Fusion (no reranker)...", flush=True)
    t0 = time.time()

    asin_to_idx = {a: i for i, a in enumerate(all_asins)}
    q_indices = torch.tensor(
        [asin_to_idx[q] for q in sampled_queries], dtype=torch.long, device=DEVICE
    )
    from core.recommendations import GRAPH_WEIGHT

    alpha_default = GRAPH_WEIGHT
    group = torch.tensor([int(spaces.get(a, -1)) for a in all_asins], device=DEVICE)
    alphas = torch.tensor(
        [alpha_default if q in spaces else 0.0 for q in sampled_queries],
        dtype=text_embeddings.dtype,
        device=DEVICE,
    )

    run_dict: dict[str, dict[str, float]] = {}
    top_candidates: dict[str, list[tuple[str, float]]] = {}
    batch_size = 64
    with torch.no_grad():
        for start in range(0, len(sampled_queries), batch_size):
            batch_idx = q_indices[start : start + batch_size]
            batch_alpha = alphas[start : start + batch_size, None]
            sim_text = text_embeddings[batch_idx] @ text_embeddings.T
            sim_graph = graph_embeddings[batch_idx] @ graph_embeddings.T
            sim_graph.masked_fill_(group[batch_idx, None] != group[None, :], 0.0)
            sim_fused = (1.0 - batch_alpha) * sim_text + batch_alpha * sim_graph
            del sim_text, sim_graph
            for q_asin, cands in _topk_from_sims(
                sim_fused, batch_idx, sampled_queries, all_asins, candidate_k, start
            ).items():
                top_candidates[q_asin] = cands
                run_dict[q_asin] = dict(cands)

    print(f"Dense + GNN complete in {time.time() - t0:.1f}s")
    return run_dict, top_candidates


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
    """Stage 5: Dense + GraphSAGE Fusion + BGE-Reranker-v2-M3."""
    from offline.stages.neighbors import graph_spaces

    spaces = dict(
        graph_spaces(pl.read_parquet(EDGES_PATH).filter(pl.col("split") == "train")).iter_rows()
    )
    _, top_candidates = evaluate_dense_gnn(
        sampled_queries, all_asins, text_embeddings, graph_embeddings, candidate_k, spaces=spaces
    )
    print("\n[Stage 5/5] Reranking Dense + GNN candidates...", flush=True)
    t0 = time.time()
    run_dict = _rerank_top_candidates(
        sampled_queries, top_candidates, asin_to_title, tokenizer, reranker_model
    )
    print(f"Dense + GNN + Rerank complete in {time.time() - t0:.1f}s")
    return run_dict


def _evaluate_graph_heuristics(
    sampled_queries: list[str],
    all_asins: list[str],
    train_edges: pl.DataFrame,
    top_k: int = TOP_K,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], set[str]]:
    """Non-neural 2-hop baselines (Common Neighbors, Adamic-Adar) on undirected train graph."""
    from collections import defaultdict

    adj: dict[str, set[str]] = defaultdict(set)
    for a, b in zip(train_edges["asin_a"].to_list(), train_edges["asin_b"].to_list()):
        adj[a].add(b)
        adj[b].add(a)

    # ranx requires a nonempty run. This sentinel can never earn relevance.
    fallback_doc = "__no_prediction__"
    if fallback_doc in all_asins:
        raise ValueError("Reserved no-prediction token in corpus")
    run_cn: dict[str, dict[str, float]] = {}
    run_aa: dict[str, dict[str, float]] = {}
    for q in sampled_queries:
        nq = adj.get(q)
        if not nq:
            run_cn[q] = {fallback_doc: 0.0}
            run_aa[q] = {fallback_doc: 0.0}
            continue
        cn_scores: dict[str, float] = defaultdict(float)
        aa_scores: dict[str, float] = defaultdict(float)
        for u in nq:
            deg_u = len(adj[u])
            w = 1.0 / np.log1p(deg_u) if deg_u > 1 else 1.0
            for v in adj[u]:
                if v == q or v in nq:
                    continue
                cn_scores[v] += 1.0
                aa_scores[v] += w
        if cn_scores:
            run_cn[q] = dict(sorted(cn_scores.items(), key=lambda x: -x[1])[:top_k])
            run_aa[q] = dict(sorted(aa_scores.items(), key=lambda x: -x[1])[:top_k])
        else:
            run_cn[q] = {fallback_doc: 0.0}
            run_aa[q] = {fallback_doc: 0.0}
    return run_cn, run_aa, set(adj.keys())


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _paired_bootstrap_p(
    a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = SEED
) -> tuple[float, float, float, float]:
    diff = a - b
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    p = 2.0 * min(float((means <= 0).mean()), float((means >= 0).mean()))
    return (
        float(diff.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
        p,
    )


def _key_findings(uplift: list[dict]) -> list[str]:
    """Data-driven findings — compares Stage 4 (no reranker) vs best text-only."""
    dense, rerank = uplift[1], uplift[2]
    best_text = max(u["ndcg@10"] for u in uplift[:3])
    has_gnn_only = len(uplift) >= 5
    gnn_best = uplift[3] if has_gnn_only else uplift[3]
    gnn_rerank = uplift[4] if has_gnn_only else None

    dense_delta = dense.get("delta_vs_tfidf_ndcg", dense.get("delta_vs_bm25_ndcg", 0.0))
    if dense_delta > 0:
        dense_line = (
            f"- **Dense (BGE-M3) vs TF-IDF**: nDCG@10 {dense_delta:+.4f} "
            f"({dense['total_uplift_pct']:+.1f}%) — semantic title vectors outperform "
            "lexical matching."
        )
    else:
        dense_line = (
            f"- **Dense (BGE-M3) vs TF-IDF**: nDCG@10 {dense_delta:+.4f} "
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

    lines = [dense_line, rerank_line]

    gnn_base = gnn_best.get("delta_vs_tfidf_ndcg", gnn_best.get("delta_vs_bm25_ndcg", 0.0))
    gnn_delta = gnn_best["ndcg@10"] - best_text
    if gnn_delta > 0:
        lines.append(
            f"- **Dense + GNN (no reranker) vs TF-IDF / Best Text**: nDCG@10 "
            f"{gnn_base:+.4f} ({gnn_best['total_uplift_pct']:+.1f}% vs TF-IDF), "
            f"{gnn_delta:+.4f} vs best text-only — GraphSAGE fusion provides the dominant lift "
            "over text-only retrieval."
        )
    else:
        lines.append(
            f"- **Dense + GNN (no reranker) vs TF-IDF / Best Text**: nDCG@10 "
            f"{gnn_base:+.4f} ({gnn_best['total_uplift_pct']:+.1f}% vs TF-IDF), "
            f"{gnn_delta:+.4f} vs best text-only — graph fusion does not beat text-only "
            "retrieval at this candidate depth."
        )

    if gnn_rerank is not None:
        rerank_on_gnn = gnn_rerank["ndcg@10"] - gnn_best["ndcg@10"]
        direction = "demotes" if rerank_on_gnn < 0 else "improves"
        lines.append(
            f"- **Cross-Encoder Rerank on Dense + GNN**: nDCG@10 {rerank_on_gnn:+.4f} "
            f"({gnn_rerank['uplift_vs_prev_pct']:+.1f}% vs Stage 4, "
            f"{gnn_rerank['total_uplift_pct']:+.1f}% vs TF-IDF) — reranking {direction} "
            "co-purchase fusion results."
        )

    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate offline retrieval pipeline (Story 2.7)")
    parser.add_argument(
        "--samples", type=int, default=2000, help="Number of held-out test queries to evaluate"
    )
    parser.add_argument(
        "--reranker-backend",
        choices=["torch", "onnx"],
        default="torch",
        help="score stage 3/5 pairs with eager torch or the int8 ORT graph (DW-2)",
    )
    args = parser.parse_args()
    global RERANKER_BACKEND  # noqa: PLW0603
    RERANKER_BACKEND = args.reranker_backend

    cfg = _cfg()
    search_cfg = cfg.get("search", {})
    candidate_k = int(
        search_cfg.get("rerank_top_k" if DEVICE.type == "cuda" else "rerank_top_k_cpu", 50)
    )
    gpu_name = f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""
    print(f"Device: {DEVICE}{gpu_name}")
    print(f"Candidate pool per query: top-{candidate_k}")

    import gc

    qrels_dict, sampled_queries, asin_to_title, all_asins = load_data(sample_queries=args.samples)
    qrels = Qrels(qrels_dict)
    train_edges = pl.read_parquet(EDGES_PATH).filter(pl.col("split") == "train")
    run_cn_dict, run_aa_dict, train_nodes = _evaluate_graph_heuristics(
        sampled_queries, all_asins, train_edges, top_k=TOP_K
    )
    from offline.stages.neighbors import graph_spaces

    spaces = dict(graph_spaces(train_edges).iter_rows())
    del train_edges
    gc.collect()

    # Run Stage 1 (CPU TF-IDF) before allocating GPU embeddings/reranker
    run_tfidf_dict = evaluate_tfidf(sampled_queries, asin_to_title, all_asins, candidate_k)

    print("Loading text embeddings (1024-d)...", flush=True)
    text_embeddings, text_missing = _load_embedding_matrix(TEXT_PATH, all_asins)
    print(f"  loaded {tuple(text_embeddings.shape)}; {text_missing:,} ASINs missing -> zero vec")

    print("Loading graph embeddings (64-d)...", flush=True)
    graph_embeddings, graph_missing = _load_embedding_matrix(GRAPH_PATH, all_asins)
    print(f"  loaded {tuple(graph_embeddings.shape)}; {graph_missing:,} ASINs missing -> zero vec")

    # Run embedding retrieval stages first, then free GPU tensors before loading the reranker
    run_dense_dict, top_candidates = evaluate_dense(
        sampled_queries, all_asins, text_embeddings, candidate_k
    )
    run_gnn_dict, gnn_candidates = evaluate_dense_gnn(
        sampled_queries,
        all_asins,
        text_embeddings,
        graph_embeddings,
        candidate_k,
        spaces=spaces,
    )
    del text_embeddings, graph_embeddings
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    from core.config.stage_models import verify_reranker

    reranker_path = _resolve_reranker_path()
    verify_reranker(Path(reranker_path), RERANKER_NAME)
    print(f"Loading {RERANKER_NAME} cross-encoder from {reranker_path}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(reranker_path)
    reranker_model = AutoModelForSequenceClassification.from_pretrained(reranker_path)
    if DEVICE.type == "cuda":
        reranker_model = reranker_model.half()
    reranker_model = reranker_model.to(DEVICE).eval()

    print("Reranking dense and fused pools together", flush=True)
    t_rerank = time.time()
    run_rerank_dict, run_gnn_rerank_dict = _rerank_pools(
        sampled_queries, [top_candidates, gnn_candidates], asin_to_title, tokenizer, reranker_model
    )
    print(f"Joint rerank complete in {time.time() - t_rerank:.1f}s")

    # Calculate metrics with ranx
    metrics = ["ndcg@10", "recall@10", "mrr@10"]
    print("\nComputing ranx metrics across all stages + baselines...", flush=True)

    r_tfidf = Run(run_tfidf_dict)
    r_dense = Run(run_dense_dict)
    r_rerank = Run(run_rerank_dict)
    r_gnn = Run(run_gnn_dict)
    r_gnn_rerank = Run(run_gnn_rerank_dict)
    res_tfidf = evaluate(qrels, r_tfidf, metrics)
    res_dense = evaluate(qrels, r_dense, metrics)
    res_rerank = evaluate(qrels, r_rerank, metrics)
    res_gnn = evaluate(qrels, r_gnn, metrics)
    res_gnn_rerank = evaluate(qrels, r_gnn_rerank, metrics)
    res_cn = evaluate(qrels, Run(run_cn_dict), metrics)
    res_aa = evaluate(qrels, Run(run_aa_dict), metrics)

    # Bootstrap 95% CIs + paired significance tests
    pq_tfidf = np.array([r_tfidf.scores["ndcg@10"][q] for q in sampled_queries])
    pq_dense = np.array([r_dense.scores["ndcg@10"][q] for q in sampled_queries])
    pq_gnn = np.array([r_gnn.scores["ndcg@10"][q] for q in sampled_queries])
    in_train_mask = np.array([q in train_nodes for q in sampled_queries])
    cold_mask = ~in_train_mask
    d_vs_t = _paired_bootstrap_p(pq_dense, pq_tfidf)
    g_vs_d = _paired_bootstrap_p(pq_gnn, pq_dense)
    g_vs_t = _paired_bootstrap_p(pq_gnn, pq_tfidf)

    stages_results = [
        {"stage": "1. Lexical TF-IDF Baseline", **res_tfidf},
        {"stage": "2. Dense (BGE-M3 1024-d)", **res_dense},
        {"stage": "3. Dense + Rerank (BGE-Reranker-v2-M3)", **res_rerank},
        {"stage": "4. Dense + GNN (GraphSAGE Fusion, cold-start guarded)", **res_gnn},
        {"stage": "5. Dense + GNN + Rerank (GraphSAGE Fusion)", **res_gnn_rerank},
    ]

    # Calculate uplifts
    uplift_table = []
    base_ndcg = res_tfidf["ndcg@10"]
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
                "delta_vs_tfidf_ndcg": round(delta_base, 4),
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
        f"**Evaluated on:** User-held-out Bought-Together Test Split "
        f"({len(sampled_queries)} sampled queries; "
        f"{int(in_train_mask.sum())} in-train, {int(cold_mask.sum())} cold-start)",
        f"**Candidate pool:** top-{candidate_k} per query, reranked where applicable",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Retrieval Pipeline Performance Comparison",
        "",
        "| Stage | nDCG@10 | Recall@10 | MRR@10 | Δ vs Prev | Uplift vs Prev | Total vs TF-IDF |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in uplift_table:
        report_lines.append(
            f"| {row['stage']} | {row['ndcg@10']:.4f} | {row['recall@10']:.4f} | "
            f"{row['mrr@10']:.4f} | {row['delta_vs_prev_ndcg']:+.4f} | "
            f"{row['uplift_vs_prev_pct']:+.1f}% | {row['total_uplift_pct']:+.1f}% |"
        )

    report_lines.extend(
        [
            "",
            "## Non-Neural Graph Baselines (undirected train graph)",
            "",
            "| Baseline | nDCG@10 | Recall@10 | MRR@10 |",
            "| :--- | :---: | :---: | :---: |",
            f"| Common Neighbors (2-hop) | {res_cn['ndcg@10']:.4f} | "
            f"{res_cn['recall@10']:.4f} | {res_cn['mrr@10']:.4f} |",
            f"| Adamic-Adar (2-hop) | {res_aa['ndcg@10']:.4f} | "
            f"{res_aa['recall@10']:.4f} | {res_aa['mrr@10']:.4f} |",
            "",
            "## Bootstrap 95% CIs & Stratified Slices",
            "",
            f"- **Paired Dense − TF-IDF**: {d_vs_t[0]:+.4f} "
            f"(95% CI `[{d_vs_t[1]:+.4f}, {d_vs_t[2]:+.4f}]`, p={d_vs_t[3]:.4f})",
            f"- **Paired Dense+GNN − Dense**: {g_vs_d[0]:+.4f} "
            f"(95% CI `[{g_vs_d[1]:+.4f}, {g_vs_d[2]:+.4f}]`, p={g_vs_d[3]:.4f})",
            f"- **Paired Dense+GNN − TF-IDF**: {g_vs_t[0]:+.4f} "
            f"(95% CI `[{g_vs_t[1]:+.4f}, {g_vs_t[2]:+.4f}]`, p={g_vs_t[3]:.4f})",
            f"- **In-train queries (`n={int(in_train_mask.sum())}`)**: "
            f"TF-IDF `{pq_tfidf[in_train_mask].mean():.4f}` | "
            f"Dense `{pq_dense[in_train_mask].mean():.4f}` | "
            f"Dense+GNN `{pq_gnn[in_train_mask].mean():.4f}`",
        ]
    )
    if cold_mask.sum() > 0:
        report_lines.append(
            f"- **Cold-start queries (`n={int(cold_mask.sum())}`)**: "
            f"TF-IDF `{pq_tfidf[cold_mask].mean():.4f}` | "
            f"Dense `{pq_dense[cold_mask].mean():.4f}` | "
            f"Dense+GNN (guarded) `{pq_gnn[cold_mask].mean():.4f}`"
        )

    report_lines.extend(["", "## Key Findings"])
    report_lines.extend(_key_findings(uplift_table))
    report_lines.append(
        "- **Honest framing**: absolute values are low by design — ranking the exact "
        "co-purchased partner among 1.36M candidates with no click feedback is a hard "
        "task. Stage 4 fusion falls back to pure Dense for cold-start products absent "
        "from the train graph."
    )
    (EVAL_DIR / "eval_report.md").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 60)
    print(df_uplift)
    print(f"Common Neighbors (2-hop): {res_cn}")
    print(f"Adamic-Adar (2-hop):      {res_aa}")
    print("=" * 60)
    print(f"Artifacts saved to {EVAL_DIR}/uplift_table.parquet and {EVAL_DIR}/eval_report.md")

    # MLflow logging (best-effort; host-side override for MinIO artifact upload)
    try:
        import mlflow
        from dotenv import load_dotenv

        load_dotenv(ROOT / "core" / "config" / ".env")
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://localhost:9000"
        os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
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
            mlflow.log_metric("baseline_cn_ndcg_10", round(res_cn["ndcg@10"], 4))
            mlflow.log_metric("baseline_aa_ndcg_10", round(res_aa["ndcg@10"], 4))
            mlflow.log_artifact(str(EVAL_DIR / "uplift_table.parquet"))
            mlflow.log_artifact(str(EVAL_DIR / "eval_report.md"))
        print("Logged eval metrics and artifacts to MLflow.")
    except Exception as e:
        print(f"MLflow logging skipped (cluster/server not active): {e}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
