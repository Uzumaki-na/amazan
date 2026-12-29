"""Story 2.5 — Per-category GraphSAGE on co-purchase edges + full-corpus embedding.

Two modes (same DVC-visible script):
  train_gnn.py            -> train (writes model.pt + metrics.json + train-gnn.schema.json)
  train_gnn.py --embed    -> full-corpus inference (reads model.pt, writes graph.parquet)

Design (measured 2026-08-02; deviations from the AC recorded here):
- AC says "heterogeneous GraphSAGE", but Story 2.3 materialized ONLY
  product<->product co-purchase edges (single node/edge type). Per decision this
  is a HOMOGENEOUS GraphSAGE (SAGEConv) — the honest re-scope, same spirit as the
  bought_together=0% discovery.
- Node features = the precomputed BGE-M3 text embedding (1024-d, text.parquet).
  Enriched feature columns are ranking/display metadata, not embedding inputs.
- 19 per-category models (the 19 edge categories). Product -> category is a
  PARTITION, asserted to cover all 1,356,431 products exactly once:
    * products appearing in edges -> their edge's category_id (each product is in
      exactly ONE review file, so all its edges share one category).
    * edge-less products -> depth-1 of their fine category_id (taxonomy walk).
  The two taxonomies DISAGREE on ~15% of edge endpoints (measured), so connected
  products are assigned by edge and only edge-less ones by taxonomy.
- Training: link prediction (BCE + in-batch negatives) on the 80% train split.
  Validation recall@10 ranks every validation edge against ALL nodes using embeddings
  from the TRAIN graph only — full-graph embeddings would leak the validation edge.
- Inference embeds from the FULL graph (train+validation+test) — there is no held-out set
  in production.

Outputs:
  models/gnn-product-encoder/model.pt     {categories, config, state_dicts}
  models/gnn-product-encoder/metrics.json per-category loss/recall/time/vram
  graph/train-gnn.schema.json             training slice stats
  embeddings/graph.parquet + graph.schema.json   (--embed mode)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Data(amazan)"
EDGES = DATA / "graph" / "edges-v2.parquet"
TAXONOMY = DATA / "taxonomy" / "category_labels.parquet"
ENRICHED = DATA / "features" / "enriched.parquet"
TEXT = DATA / "embeddings" / "text.parquet"
MODEL_DIR = DATA / "models" / "gnn-product-encoder"
MODEL_PATH = MODEL_DIR / "model.pt"
METRICS_PATH = MODEL_DIR / "metrics.json"
TRAIN_SCHEMA = DATA / "graph" / "train-gnn.schema.json"
GRAPH_OUT = DATA / "embeddings" / "graph.parquet"
GRAPH_SCHEMA = DATA / "embeddings" / "graph.schema.json"

INPUT_DIM = 1024
HIDDEN_DIM = 256
OUT_DIM = 64
N_LAYERS = 2
EPOCHS = 200
LR = 5e-3
SEED = 42
RECALL_K = 10
RECALL_CHUNK = 4096

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


class GraphSAGE(torch.nn.Module):
    """Homogeneous 2-layer GraphSAGE. Isolated nodes yield the root transform only."""

    def __init__(
        self,
        in_dim: int = INPUT_DIM,
        hidden: int = HIDDEN_DIM,
        out_dim: int = OUT_DIM,
        n_layers: int = N_LAYERS,
    ):
        super().__init__()
        from torch_geometric.nn import SAGEConv  # heavy import deferred

        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(in_dim, hidden))
        for _ in range(n_layers - 2):
            self.convs.append(SAGEConv(hidden, hidden))
        self.convs.append(SAGEConv(hidden, out_dim))

    def forward(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index).relu()
        return self.convs[-1](x, edge_index)


def config() -> dict:
    return {
        "input_dim": INPUT_DIM,
        "hidden_dim": HIDDEN_DIM,
        "out_dim": OUT_DIM,
        "n_layers": N_LAYERS,
        "batch_size": "full_batch_gpu_2fold",
        "num_neighbors": "all",
        "epochs": EPOCHS,
        "lr": LR,
        "seed": SEED,
        "recall_k": RECALL_K,
        "features": "bge-m3 text embedding 1024-d fp16 (text.parquet)",
        "objective": (
            "co-purchase link prediction (BCE, 2-fold disjoint full-batch GPU, undirected)"
        ),
    }


def load_partition() -> tuple[pl.DataFrame, pl.DataFrame]:
    """(products, edge_meta): every corpus product -> exactly one model category.

    products: asin + cat (String). edge_meta: asin_a, asin_b, category_id, split.
    Partition invariant is asserted: one category per product, no corpus product
    unassigned, no product double-assigned.
    """
    enriched = pl.read_parquet(ENRICHED, columns=["asin", "category_id"])
    tax = pl.read_parquet(TAXONOMY)
    pmap = {r["category_id"]: r for r in tax.iter_rows(named=True)}
    depth1 = {}
    for r in tax.iter_rows(named=True):
        node = r
        while node["depth"] > 1:
            node = pmap[node["parent_id"]]
        depth1[r["category_id"]] = node["category_id"]
    fine_cids = enriched["category_id"].unique().to_list()
    lookup = pl.DataFrame({"category_id": fine_cids, "d1": [depth1[c] for c in fine_cids]})

    edge_meta = pl.read_parquet(EDGES)
    endpoints = pl.concat(
        [
            edge_meta.select(pl.col("asin_a").alias("asin"), pl.col("category_id").alias("cat")),
            edge_meta.select(pl.col("asin_b").alias("asin"), pl.col("category_id").alias("cat")),
        ]
    ).unique()
    dup = endpoints.group_by("asin").len().filter(pl.col("len") > 1)
    if dup.height:
        raise RuntimeError(f"{dup.height} products in 2+ edge categories — partition invalid")

    # edge-less products -> taxonomy depth-1 of their fine category_id
    edge_less = (
        enriched.join(endpoints.select("asin"), on="asin", how="anti")
        .join(lookup, on="category_id")
        .select("asin", pl.col("d1").alias("cat"))
    )
    products = pl.concat([endpoints, edge_less]).unique()

    gap = enriched.join(products.select("asin"), on="asin", how="anti")
    dups = products.group_by("asin").len().filter(pl.col("len") > 1)
    if gap.height or dups.height:
        raise RuntimeError(
            f"partition invalid: {gap.height} unassigned, {dups.height} double-assigned"
        )
    n_cats = products["cat"].n_unique()
    if n_cats != 19:
        raise RuntimeError(f"expected 19 model categories, got {n_cats}")
    return products, edge_meta


def build_graph(
    cat: str,
    products: pl.DataFrame,
    edge_meta: pl.DataFrame,
    text_df: pl.DataFrame,
    device: torch.device,
) -> tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor]:
    """(asins, x, train_edge_index, validation_edge_index) for one category.

    Nodes = the category's partition slice (connected + edge-less), sorted by
    asin for determinism. x is fp16 text features (cast to fp32 by the caller).
    """
    node_df = products.filter(pl.col("cat") == cat).sort("asin").join(text_df, on="asin")
    asins = node_df["asin"].to_list()
    feats = (
        np.frombuffer(b"".join(node_df["embedding"].to_list()), dtype=np.float16)
        .reshape(len(asins), INPUT_DIM)
        .copy()
    )
    x = torch.from_numpy(np.ascontiguousarray(feats)).to(device)

    idx = {a: i for i, a in enumerate(asins)}
    sub = edge_meta.filter(pl.col("category_id") == cat)

    def edge_tensor(df: pl.DataFrame) -> torch.Tensor:
        a = [idx[r] for r in df["asin_a"].to_list()]
        b = [idx[r] for r in df["asin_b"].to_list()]
        return torch.tensor([a, b], dtype=torch.long, device=device)

    train = edge_tensor(sub.filter(pl.col("split") == "train"))
    validation = edge_tensor(sub.filter(pl.col("split") == "validation"))
    return asins, x, train, validation


def _symmetrize(edge_index: torch.Tensor) -> torch.Tensor:
    """Convert canonical (a < b) edges to undirected message-passing edge_index."""
    if edge_index.shape[1] == 0:
        return edge_index
    rev = edge_index.flip(0)
    return torch.cat([edge_index, rev], dim=1)


def recall_at_k(emb: torch.Tensor, validation: torch.Tensor, k: int = RECALL_K) -> float | None:
    """Symmetric full-ranking recall@k: evaluates both a -> b and b -> a.

    Embeddings come strictly from the TRAIN graph (undirected).
    """
    if validation.shape[1] == 0:
        return None
    sym = _symmetrize(validation)
    # Rank each unique endpoint once. Weight hits by directed edges, as before.
    queries, inverse = torch.unique(sym[0], return_inverse=True)
    x = emb.half() if emb.is_cuda else emb.float()
    k = min(k, len(x) - 1)
    if k <= 0:
        return 0.0
    top = torch.empty((len(queries), k), device=x.device, dtype=torch.long)
    # Bound temporary score storage independently of category size.
    chunk = max(1, min(RECALL_CHUNK, (256 << 20) // (len(x) * x.element_size())))
    with torch.inference_mode():
        for start in range(0, len(queries), chunk):
            ids = queries[start : start + chunk]
            sim = x[ids] @ x.T
            sim.scatter_(1, ids[:, None], -torch.inf)
            top[start : start + len(ids)] = sim.topk(k, dim=1).indices
            del sim
        hits = (top[inverse] == sym[1, :, None]).any(1).sum()
    return hits.item() / sym.shape[1]


def train_category(
    cat: str, products: pl.DataFrame, edge_meta: pl.DataFrame, text_df: pl.DataFrame
) -> dict:
    """Full-batch 100% GPU 2-fold leak-free GraphSAGE training.

    Splits canonical train edges into two disjoint halves (A, B). Each epoch
    runs two exact full-graph updates: MP over undirected A supervising on B,
    and MP over undirected B supervising on A. Zero CPU sampling overhead,
    zero target-edge message-passing leakage, and ~20x faster than the prior
    CPU-sampled mini-batch run on RTX Tensor Cores.
    """
    torch.manual_seed(SEED)
    asins, x, train, validation = build_graph(cat, products, edge_meta, text_df, DEVICE)
    train_sym = _symmetrize(train)
    amp_dtype = torch.bfloat16 if USE_BF16 else torch.float32
    x_input = x.to(amp_dtype) if USE_BF16 else x.float()
    del x

    n_edges = int(train.shape[1])
    if n_edges < 2:
        folds = [(train_sym[:, :0], train)]
    else:
        g = torch.Generator(device="cpu").manual_seed(SEED)
        perm = torch.randperm(n_edges, generator=g).to(DEVICE)
        mid = n_edges // 2
        half_a, half_b = train[:, perm[:mid]], train[:, perm[mid:]]
        folds = [(_symmetrize(half_a), half_b), (_symmetrize(half_b), half_a)]

    # Pre-allocate target tensors on GPU (zero per-epoch alloc overhead)
    n_nodes = x_input.shape[0]
    model = GraphSAGE().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, fused=(DEVICE.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR * 0.05)

    # Evaluate only after the fixed training schedule.
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    losses = torch.zeros(EPOCHS, device=DEVICE)
    model.train()
    for epoch in range(EPOCHS):
        steps = 0
        for mp_sym, sup_canon in folds:
            n_sup = sup_canon.shape[1]
            if n_sup == 0:
                continue
            opt.zero_grad(set_to_none=True)
            # Mix anchor-preserving + random negatives to suppress degree shortcuts
            half_n = n_sup // 2
            neg_src = torch.cat(
                [
                    sup_canon[0, :half_n],
                    torch.randint(0, n_nodes, (n_sup - half_n,), device=DEVICE),
                ]
            )
            neg_dst = torch.randint(0, n_nodes, (n_sup,), device=DEVICE)
            with torch.amp.autocast(device_type=DEVICE.type, dtype=amp_dtype, enabled=USE_BF16):
                out = model(x_input, mp_sym)
                pos_logits = (out[sup_canon[0]] * out[sup_canon[1]]).sum(-1)
                neg_logits = (out[neg_src] * out[neg_dst]).sum(-1)
                logits = torch.cat([pos_logits, neg_logits])
                labels = torch.cat([torch.ones_like(pos_logits), torch.zeros_like(neg_logits)])
                loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            opt.step()
            losses[epoch] += loss.detach()
            steps += 1
        sched.step()
        losses[epoch] /= max(steps, 1)
    per_epoch = losses.tolist()

    model.eval()
    recall = None
    with torch.no_grad():
        with torch.amp.autocast(device_type=DEVICE.type, dtype=amp_dtype, enabled=USE_BF16):
            emb = F.normalize(model(x_input, train_sym).float(), dim=-1)
        if validation.shape[1]:
            recall = recall_at_k(emb, validation)

    train_minutes = (time.time() - t0) / 60.0
    # Note: on Windows WDDM, PyTorch reports logical allocated memory which can
    # exceed dedicated 6 GB VRAM via shared system memory paging.
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9 if DEVICE.type == "cuda" else 0.0

    print(
        f"  {cat:6s} nodes={len(asins):>7,} train_edges={train.shape[1]:>10,} "
        f"(undir={train_sym.shape[1]:>10,}) validation_edges={validation.shape[1]:>10,} "
        f"loss={per_epoch[-1]:.4f} "
        f"recall@10={recall if recall is None else f'{recall:.4f}'} "
        f"vram={peak_vram_gb:.2f}GB ({train_minutes * 60:.1f}s)",
        flush=True,
    )

    state_dict = {name: value.cpu() for name, value in model.state_dict().items()}
    n_train, n_validation = int(train.shape[1]), int(validation.shape[1])
    # free GPU before the next category
    del model, opt, sched, folds, x_input, train, train_sym, validation, emb
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "nodes": len(asins),
        "train_edges": n_train,
        "validation_edges": n_validation,
        "low_support": n_validation < 50,
        "final_loss": per_epoch[-1],
        "per_epoch_loss": per_epoch,
        "val_recall_at_10": recall,
        "train_minutes": round(train_minutes, 3),
        "peak_vram_gb": round(peak_vram_gb, 3),
    }, state_dict


def train(cats: list[str] | None) -> int:
    products, edge_meta = load_partition()
    text_df = pl.read_parquet(TEXT)
    all_cats = sorted(products["cat"].unique().to_list())
    cats = cats or all_cats
    print(f"training {len(cats)}/{len(all_cats)} per-category models on {DEVICE}", flush=True)

    per_cat: dict[str, dict] = {}
    state_dicts: dict[str, dict] = {}
    for cat in cats:
        per_cat[cat], state_dicts[cat] = train_category(cat, products, edge_meta, text_df)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"categories": cats, "config": config(), "state_dicts": state_dicts},
        MODEL_PATH,
    )
    n = sum(m["nodes"] for m in per_cat.values())
    slices = {
        c: {
            "nodes": m["nodes"],
            "train_edges": m["train_edges"],
            "validation_edges": m["validation_edges"],
        }
        for c, m in per_cat.items()
    }
    total_min = sum(m["train_minutes"] for m in per_cat.values())
    total_validation_edges = sum(m["validation_edges"] for m in per_cat.values())
    recalls_valid = [m for m in per_cat.values() if m["val_recall_at_10"] is not None]
    unweighted_r = (
        sum(m["val_recall_at_10"] for m in recalls_valid) / len(recalls_valid)
        if recalls_valid
        else None
    )
    edge_weighted_r = (
        sum(m["val_recall_at_10"] * m["validation_edges"] for m in recalls_valid)
        / total_validation_edges
        if total_validation_edges
        else None
    )
    eligible = [m["val_recall_at_10"] for m in recalls_valid if m["validation_edges"] >= 50]
    filtered_r = sum(eligible) / len(eligible) if eligible else None
    (MODEL_DIR / "metrics.json").write_text(
        json.dumps(
            {
                "config": config(),
                "summary": {
                    "edge_weighted_recall_at_10": edge_weighted_r,
                    "filtered_recall_at_10_min50": filtered_r,
                    "unweighted_recall_at_10": unweighted_r,
                    "eligible_categories_min50": len(eligible),
                    "total_validation_edges": total_validation_edges,
                },
                "per_category": per_cat,
                "total_minutes": round(total_min, 2),
            },
            indent=2,
        )
    )
    (DATA / "graph").mkdir(exist_ok=True)
    TRAIN_SCHEMA.write_text(
        json.dumps(
            {
                "file": "train-gnn.schema.json",
                "model": "amazan/gnn-product-encoder",
                "config": config(),
                "categories": len(cats),
                "slices": slices,
                "products_covered": n,
                "total_train_minutes": round(total_min, 2),
            },
            indent=2,
        )
    )

    rc_str = (
        f"edge-weighted recall@10={edge_weighted_r:.4f} "
        f"(>=50 edges mean={filtered_r:.4f}, unweighted all={unweighted_r:.4f})"
        if edge_weighted_r is not None and filtered_r is not None and unweighted_r is not None
        else "no validation edges anywhere"
    )
    print(f"\nmodel.pt: {MODEL_PATH} ({len(cats)} categories, {n:,} products covered)")
    print(
        f"SUMMARY: trained {len(cats)} per-category GraphSAGE models,"
        f" {rc_str}, total {total_min:.1f}m"
    )
    return 0


def embed(cats: list[str] | None, *, train_only: bool = False) -> int:
    from torch_geometric.data import Data

    products, edge_meta = load_partition()
    text_df = pl.read_parquet(TEXT)
    all_cats = sorted(products["cat"].unique().to_list())
    cats = cats or all_cats
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    cfg = checkpoint["config"]
    out_path = DATA / "embeddings" / "graph_train_only.parquet" if train_only else GRAPH_OUT
    mode = "train-only (eval, leak-free)" if train_only else "full-graph (serving)"
    print(
        f"embedding {len(cats)}/{len(all_cats)} categories [{mode}] -> {out_path} on {DEVICE}",
        flush=True,
    )

    frames: list[pl.DataFrame] = []
    t0 = time.time()
    for cat in cats:
        asins, x, train_edges, _validation = build_graph(cat, products, edge_meta, text_df, DEVICE)
        if train_only:
            edge_index = _symmetrize(train_edges)
        else:
            # full graph: train + validation + test edges (no held-out set in production)
            sub = edge_meta.filter(pl.col("category_id") == cat)
            idx = {a: i for i, a in enumerate(asins)}
            full = (
                [idx[r] for r in sub["asin_a"].to_list()],
                [idx[r] for r in sub["asin_b"].to_list()],
            )
            edge_index = _symmetrize(torch.tensor(full, dtype=torch.long, device=DEVICE))
        data = Data(x=x if USE_BF16 else x.float(), edge_index=edge_index)

        model = GraphSAGE(cfg["input_dim"], cfg["hidden_dim"], cfg["out_dim"], cfg["n_layers"]).to(
            DEVICE
        )
        model.load_state_dict(checkpoint["state_dicts"][cat])
        amp_dtype = torch.bfloat16 if USE_BF16 else torch.float32
        x_in = x.to(amp_dtype) if USE_BF16 else x.float()
        model.eval()
        with (
            torch.no_grad(),
            torch.amp.autocast(device_type=DEVICE.type, dtype=amp_dtype, enabled=USE_BF16),
        ):
            emb = F.normalize(model(x_in, data.edge_index).float(), dim=-1).half()
        rows = [(a, emb[i].cpu().numpy().tobytes()) for i, a in enumerate(asins)]
        frames.append(
            pl.DataFrame({"asin": [r[0] for r in rows], "embedding": [r[1] for r in rows]})
        )
        print(f"  {cat:6s} {len(asins):>7,} nodes embedded ({time.time() - t0:.1f}s)", flush=True)
        del model, data, x, train_edges, _validation, emb
        torch.cuda.empty_cache()

    result = pl.concat(frames).sort("asin")
    (DATA / "embeddings").mkdir(exist_ok=True)
    result.write_parquet(out_path)
    if not train_only:
        GRAPH_SCHEMA.write_text(
            json.dumps(
                {
                    "file": "graph.parquet",
                    "model": "amazan/gnn-product-encoder",
                    "dims": OUT_DIM,
                    "dtype": "fp16",
                    "normalized": True,
                    "input": "text embedding (BGE-M3 1024-d) + co-purchase GraphSAGE",
                    "rows": result.height,
                    "categories": len(cats),
                },
                indent=2,
            )
        )
    print(f"{out_path.name} written: {out_path} ({result.height:,} rows x {OUT_DIM}-d fp16)")
    print(
        f"SUMMARY: {result.height:,} products embedded [{mode}],"
        f" graph {OUT_DIM}-d fp16, normalized, {time.time() - t0:.1f}s"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="GNN training / embedding (Story 2.5)")
    parser.add_argument(
        "--embed", action="store_true", help="run full-corpus inference instead of training"
    )
    parser.add_argument(
        "--embed-train-only",
        action="store_true",
        help="embed using train-split edges only -> graph_train_only.parquet (leak-free eval)",
    )
    parser.add_argument(
        "--cats", default=None, help="comma-separated category ids (default: all 19)"
    )
    args = parser.parse_args()
    cats = args.cats.split(",") if args.cats else None

    if args.embed_train_only:
        return embed(cats, train_only=True)
    if args.embed:
        return embed(cats)
    return train(cats)


if __name__ == "__main__":
    sys.exit(main())
