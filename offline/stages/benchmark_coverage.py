"""Controlled multi-channel candidate coverage experiment on untouched test anchors.

Read-only: evaluates the frozen listwise checkpoint without modifying models,
indexes, or existing benchmark manifests.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch

from core.partners import checksum, graph_id
from offline.stages.bought_together_edges import REVIEWS_DIR, _topo_id_for_file
from offline.stages.partner_graph import align_weights, contributions, load_catalog, vectors
from offline.stages.partner_metrics import (
    DISCOUNTS,
    IDEAL,
    ci,
    load_fit_exclusions,
    manifest,
    sample,
)
from offline.stages.partner_model import (
    FEATURES,
    ProfileFeatures,
    Ranker,
    _log,
    _match,
    aggregate,
)
from offline.stages.partner_pipeline import (
    CATALOG,
    DEVICE,
    IMAGE,
    MODEL,
    OUTPUT,
    TEXT,
    adjacency,
    input_hashes,
)

SAMPLES_DIR = Path("benchmarks/samples")
FIT_MANIFEST = Path("Data(amazan)/eval/listwise-fit.txt")
OUT_JSON = Path("benchmarks/coverage.json")
OUT_SAMPLE = SAMPLES_DIR / "coverage.txt"
SEED = 20261231
NUM_QUERIES = 5000


def _load_truth() -> dict[str, set[str]]:
    edges = (
        pl.scan_parquet(OUTPUT)
        .filter(pl.col("split") == "test")
        .select("asin_a", "asin_b")
        .collect()
    )
    truth: dict[str, set[str]] = {}
    for a, b in edges.iter_rows():
        truth.setdefault(a, set()).add(b)
        truth.setdefault(b, set()).add(a)
    return truth


def _union_ids(channel_scores: list[torch.Tensor], limit: int) -> torch.Tensor:
    """Interleave top candidates across distinct channels until `limit` unique items."""
    batch, width = channel_scores[0].shape
    per_ch = min(width, limit)
    top_lists = [
        sc.argsort(dim=1, descending=True, stable=True)[:, :per_ch] for sc in channel_scores
    ]
    valid_lists = [
        channel_scores[i].gather(1, top_lists[i]).isfinite() for i in range(len(top_lists))
    ]
    out = torch.full((batch, limit), -1, dtype=torch.long)
    top_cpu = [t.cpu().numpy() for t in top_lists]
    val_cpu = [v.cpu().numpy() for v in valid_lists]
    for row in range(batch):
        seen: set[int] = set()
        picked: list[int] = []
        max_len = per_ch
        for rank_idx in range(max_len):
            for ch_idx in range(len(top_cpu)):
                if not val_cpu[ch_idx][row, rank_idx]:
                    continue
                item = int(top_cpu[ch_idx][row, rank_idx])
                if item not in seen:
                    seen.add(item)
                    picked.append(item)
                    if len(picked) == limit:
                        break
            if len(picked) == limit:
                break
        if picked:
            out[row, : len(picked)] = torch.tensor(picked, dtype=torch.long)
    return out.to(channel_scores[0].device)


@torch.inference_mode()
def _score_features(
    pf: ProfileFeatures,
    anchors: np.ndarray,
    ids: torch.Tensor,
    valid: torch.Tensor,
    cached: dict[str, torch.Tensor],
) -> torch.Tensor:
    a = torch.as_tensor(anchors, dtype=torch.long, device=pf.device)
    degree, users = pf.degree, pf.users

    def hop(matrix, x):
        return aggregate(matrix, x.T).T

    safe_ids = ids.clamp_min(0)

    def take(x):
        return x.gather(1, safe_ids)

    def local(x):
        return x[a, None].expand_as(ids)

    walk4 = hop(pf.weighted, cached["walk3"] / users)
    walk5 = hop(pf.weighted, walk4 / users)
    fields = [
        take(cached["text"]),
        take(cached["image"]),
        take(cached["same_store"]),
        take(cached["same_category"]),
        pf.price[safe_ids],
        (pf.price[safe_ids] - local(pf.price)).abs(),
        degree[safe_ids].log(),
        users[safe_ids].log(),
        (users / degree)[safe_ids].log(),
        local(degree).log(),
        local(users).log(),
        take(cached["aa"]).log1p(),
        take(cached["common"]).log1p(),
        _log(take(cached["resource"])),
        _log(take(cached["path3"])),
        _log(take(cached["walk2"])),
        _log(take(cached["walk3"])),
        _log(take(walk4)),
        _log(take(walk5)),
        (_log(take(cached["walk2"])) - take(cached["log_prior"])).clamp(-5, 6),
        take(cached["lift3"]),
        take(cached["nt"]),
        take(cached["tn"]),
        take(cached["tp_tp"]),
        take(cached["ip_im"]),
        take(cached["im_ip"]),
        take(cached["ip_ip"]),
        take(cached["text_kernel"]),
        take(cached["image_kernel"]),
        take(hop(pf.graph, cached["same_store"].float())).log1p(),
        take(hop(pf.graph, cached["same_category"].float())).log1p(),
    ]
    x = torch.stack(fields, dim=-1)
    assert x.shape[-1] == len(FEATURES)
    return x


@torch.inference_mode()
def _compute_channels(pf: ProfileFeatures, anchors: np.ndarray) -> dict[str, torch.Tensor]:
    a = torch.as_tensor(anchors, dtype=torch.long, device=pf.device)
    degree, users = pf.degree, pf.users

    def similarity(left, right):
        return (left[a] @ right.T).float()

    def hop(matrix, x):
        return aggregate(matrix, x.T).T

    seed = torch.zeros((len(a), len(degree)), device=pf.device)
    seed.scatter_(1, a[:, None], 1.0)
    direct = hop(pf.graph, seed)
    excluded = (seed + direct) > 0
    common = hop(pf.graph, direct)
    aa = hop(pf.graph, direct / degree.log1p())
    resource = hop(pf.graph, direct / degree)
    path3 = hop(pf.graph, resource / degree)
    walk1 = hop(pf.weighted, seed)
    walk2 = hop(pf.weighted, walk1 / users)
    walk3 = hop(pf.weighted, walk2 / users)
    log_prior = users[a, None].log() + users.log() - users.sum().log()
    lift3 = (_log(walk3) - log_prior).clamp(-5, 6)
    text = similarity(pf.text, pf.text)
    image = similarity(pf.image, pf.image)
    same_store = _match(pf.store, a)
    same_category = _match(pf.category, a)
    nt = similarity(pf.tp, pf.tx)
    tn = similarity(pf.tx, pf.tp)

    def kernel(cos):
        weights = (14 * (cos - 0.7)).exp().masked_fill_(seed.bool(), 0)
        return _log(hop(pf.weighted, weights / users.pow(0.4)))

    text_kernel = kernel(text)
    image_kernel = kernel(image)

    first = (
        5 * text
        + 1.5 * image
        + 0.3 * degree.log()
        + 0.5 * users.log()
        + 0.6 * same_store
        + aa.log1p()
        + 0.5 * lift3
        + 0.3 * text_kernel.clamp(-3, 3)
        + 1.2 * (nt + tn)
    )
    # Channel scores tailored to complementary vs content retrieval.
    ch_twohop = aa.log1p() + 3.0 * resource.clamp_max(2.0) + 0.1 * degree.log()
    ch_walk3 = 2.0 * _log(walk3).clamp(-12, 0) + 0.8 * lift3 + 2.0 * _log(path3).clamp(-12, 0)
    ch_aff = 2.0 * (nt + tn) + 0.4 * text_kernel.clamp(-3, 3) + 0.3 * users.log()
    ch_content = text + 0.3 * image + 0.15 * same_store

    for sc in (first, ch_twohop, ch_walk3, ch_aff, ch_content):
        sc.masked_fill_(excluded, -torch.inf)

    return {
        "first": first,
        "ch_twohop": ch_twohop,
        "ch_walk3": ch_walk3,
        "ch_aff": ch_aff,
        "ch_content": ch_content,
        "text": text,
        "image": image,
        "same_store": same_store,
        "same_category": same_category,
        "aa": aa,
        "common": common,
        "resource": resource,
        "path3": path3,
        "walk2": walk2,
        "walk3": walk3,
        "log_prior": log_prior,
        "lift3": lift3,
        "nt": nt,
        "tn": tn,
        "tp_tp": similarity(pf.tp, pf.tp),
        "ip_im": similarity(pf.ip, pf.im),
        "im_ip": similarity(pf.im, pf.ip),
        "ip_ip": similarity(pf.ip, pf.ip),
        "text_kernel": text_kernel,
        "image_kernel": image_kernel,
    }


def _row_metrics(ranked: list[str], pool: set[str], truth: set[str]) -> list[float]:
    first = ranked[:100]
    hits = [i for i, b in enumerate(first) if b in truth]
    top = [i for i in hits if i < 10]
    count = len(truth)
    return [
        float(DISCOUNTS[top].sum() / IDEAL[min(count, 10) - 1]) if top else 0.0,
        len(top) / count,
        len(hits) / count,
        1.0 / (top[0] + 1) if top else 0.0,
        1.0 if hits else 0.0,
        1.0 if (pool & truth) else 0.0,
    ]


def _summarize(arr: np.ndarray) -> dict[str, object]:
    names = ("ndcg@10", "recall@10", "recall@100", "mrr@10", "hit@100", "pool_hit")
    means = arr.mean(axis=0)
    return {
        **{n: float(means[i]) for i, n in enumerate(names)},
        "zero_hit@100": float(1.0 - means[4]),
        "ndcg_ci95": ci(arr[:, 0]),
    }


def run(device: str = DEVICE) -> None:
    begin = perf_counter()
    state = json.loads(MODEL.read_text(encoding="utf8"))
    if state["inputs"] != input_hashes() or state["fit_split"] != "validation":
        raise ValueError("Model training inputs changed")
    graph = adjacency("train")
    if graph_id(graph) != state["graph_sha256"]:
        raise ValueError("Graph mismatch")

    truth_all = _load_truth()
    excluded: set[str] = set()
    for p in SAMPLES_DIR.glob("*.txt"):
        if p == OUT_SAMPLE:
            continue
        excluded.update(p.read_text(encoding="utf8").splitlines())
    fit_ids, fit_manifest_sha = load_fit_exclusions(FIT_MANIFEST, state["query_sha256"])
    excluded.update(fit_ids)

    # Warm untouched anchors only (have train graph degree > 0 and test edges).
    warm_pool = [a for a in sorted(truth_all) if a not in excluded and graph.degree(a) > 0]
    queries = sample(warm_pool, NUM_QUERIES, seed=SEED)
    if set(queries) & fit_ids:
        raise ValueError("Fit anchor leaked into coverage sample")
    query_sha = manifest(OUT_SAMPLE, queries)
    truth = {a: truth_all[a] for a in queries}
    print(f"Sampled {len(queries)} untouched warm anchors (pool={len(warm_pool)})", flush=True)

    # Structural reachability decomposition on untouched anchors.
    total_pos = 0
    in_train_nodes = 0
    same_space_pos = 0
    cross_space_pos = 0
    unseen_node_pos = 0
    queries_with_same_space = 0
    for a in queries:
        sp = graph.space(a)
        has_same = False
        for b in truth[a]:
            total_pos += 1
            bsp = graph.space(b)
            if bsp is None:
                unseen_node_pos += 1
            else:
                in_train_nodes += 1
                if bsp == sp:
                    same_space_pos += 1
                    has_same = True
                else:
                    cross_space_pos += 1
        if has_same:
            queries_with_same_space += 1

    reachability = {
        "total_test_edges": total_pos,
        "in_train_nodes_pct": round(100 * in_train_nodes / total_pos, 2),
        "same_partition_pct": round(100 * same_space_pos / total_pos, 2),
        "cross_partition_pct": round(100 * cross_space_pos / total_pos, 2),
        "unseen_node_pct": round(100 * unseen_node_pos / total_pos, 2),
        "queries_with_same_partition_target_pct": round(
            100 * queries_with_same_space / len(queries), 2
        ),
        "structural_zero_hit_floor_pct": round(
            100 * (1 - queries_with_same_space / len(queries)), 2
        ),
    }
    print("Reachability:", reachability, flush=True)

    policies = ("baseline_200", "wider_800", "union_200", "union_800")
    records: dict[str, list[list[float]]] = {p: [] for p in policies}
    degrees: list[int] = []
    ranker = Ranker(state, device)

    q_indices = graph.ids.searchsorted(np.asarray(queries, dtype="S"))
    spaces = graph.spaces[q_indices]
    sources = {_topo_id_for_file(p.stem).encode(): p for p in REVIEWS_DIR.glob("*.parquet")}
    catalog = load_catalog(CATALOG, graph.ids)
    text_vecs = vectors(TEXT, graph.ids, 1024)
    image_vecs = vectors(IMAGE, graph.ids, 512, allow_null=True)

    for space in sorted(set(spaces), key=lambda s: (-int((spaces == s).sum()), s)):
        slots = np.flatnonzero(spaces == space)
        reviews = pl.read_parquet(sources[space], columns=["user_id", "parent_asin"])
        pairs = contributions(reviews, split=graph.split)
        del reviews
        index, offsets, cols, mass = align_weights(graph, space.decode(), pairs)
        pf = ProfileFeatures(
            offsets=offsets,
            cols=cols,
            mass=mass,
            text=text_vecs[index],
            image=image_vecs[index],
            **{k: v[index] for k, v in catalog.items()},
            device=device,
        )
        local_keys = [k.decode() for k in graph.ids[index]]
        del pairs, offsets, cols, mass
        batch_size = 32 if len(index) > 40000 else 64
        for start in range(0, len(slots), batch_size):
            group = slots[start : start + batch_size]
            anchors = np.searchsorted(index, q_indices[group])
            cached = _compute_channels(pf, anchors)
            ch_list = [
                cached["first"],
                cached["ch_twohop"],
                cached["ch_walk3"],
                cached["ch_aff"],
                cached["ch_content"],
            ]
            cand_sets = {
                "baseline_200": cached["first"].argsort(dim=1, descending=True, stable=True)[
                    :, :200
                ],
                "wider_800": cached["first"].argsort(dim=1, descending=True, stable=True)[:, :800],
                "union_200": _union_ids(ch_list, 200),
                "union_800": _union_ids(ch_list, 800),
            }
            ranked_out: dict[str, list[tuple[list[str], set[str]]]] = {}
            for name, ids in cand_sets.items():
                valid = ids >= 0
                if name.startswith("baseline") or name.startswith("wider"):
                    valid = cached["first"].gather(1, ids).isfinite()
                x = _score_features(pf, anchors, ids, valid, cached)
                scores = ranker(x, valid)
                order = scores.argsort(dim=1, descending=True, stable=True)[:, :100]
                chosen = ids.gather(1, order).cpu().numpy()
                chosen_valid = scores.gather(1, order).isfinite().cpu().numpy()
                pool_cpu = ids.cpu().numpy()
                pool_val_cpu = valid.cpu().numpy()
                rows = []
                for r in range(len(group)):
                    ranked_ids = [
                        local_keys[int(chosen[r, c])]
                        for c in range(chosen.shape[1])
                        if chosen_valid[r, c] and chosen[r, c] >= 0
                    ]
                    pool_ids = {
                        local_keys[int(pool_cpu[r, c])]
                        for c in range(pool_cpu.shape[1])
                        if pool_val_cpu[r, c] and pool_cpu[r, c] >= 0
                    }
                    rows.append((ranked_ids, pool_ids))
                ranked_out[name] = rows
            for r, slot in enumerate(group):
                a = queries[slot]
                tset = truth[a]
                known = graph.direct(a) | {a}
                if known & tset:
                    raise ValueError("Known edge in test truth")
                degrees.append(graph.degree(a))
                for name in policies:
                    ranked_ids, pool_ids = ranked_out[name][r]
                    if known.intersection(ranked_ids):
                        raise ValueError("Observed edge leaked into output")
                    records[name].append(_row_metrics(ranked_ids, pool_ids, tset))
        del pf
        print(f"  done {space.decode()} ({len(slots)} anchors)", flush=True)

    arrs = {k: np.asarray(v, dtype=np.float64) for k, v in records.items()}
    deg_arr = np.asarray(degrees, dtype=np.int64)
    results = {k: _summarize(v) for k, v in arrs.items()}
    deltas = {}
    for cand in ("wider_800", "union_200", "union_800"):
        deltas[f"{cand}_vs_baseline_200"] = {
            "ndcg@10": float((arrs[cand][:, 0] - arrs["baseline_200"][:, 0]).mean()),
            "ndcg_ci95": ci(arrs[cand][:, 0] - arrs["baseline_200"][:, 0]),
            "recall@100": float((arrs[cand][:, 2] - arrs["baseline_200"][:, 2]).mean()),
            "recall_ci95": ci(arrs[cand][:, 2] - arrs["baseline_200"][:, 2]),
            "zero_hit_delta_pp": float(
                -100.0 * (arrs[cand][:, 4] - arrs["baseline_200"][:, 4]).mean()
            ),
            "pool_hit_delta_pp": float(
                100.0 * (arrs[cand][:, 5] - arrs["baseline_200"][:, 5]).mean()
            ),
        }
    deltas["union_800_vs_wider_800"] = {
        "ndcg@10": float((arrs["union_800"][:, 0] - arrs["wider_800"][:, 0]).mean()),
        "ndcg_ci95": ci(arrs["union_800"][:, 0] - arrs["wider_800"][:, 0]),
        "recall@100": float((arrs["union_800"][:, 2] - arrs["wider_800"][:, 2]).mean()),
        "recall_ci95": ci(arrs["union_800"][:, 2] - arrs["wider_800"][:, 2]),
        "zero_hit_delta_pp": float(
            -100.0 * (arrs["union_800"][:, 4] - arrs["wider_800"][:, 4]).mean()
        ),
    }

    slices = {}
    for label, mask in [
        ("1-5", (deg_arr > 0) & (deg_arr <= 5)),
        ("6-30", (deg_arr > 5) & (deg_arr <= 30)),
        ("31+", deg_arr > 30),
    ]:
        if mask.any():
            slices[label] = {
                "queries": int(mask.sum()),
                **{
                    name: {
                        "ndcg@10": float(v[mask, 0].mean()),
                        "recall@100": float(v[mask, 2].mean()),
                        "zero_hit@100": float(1.0 - v[mask, 4].mean()),
                        "pool_hit": float(v[mask, 5].mean()),
                    }
                    for name, v in arrs.items()
                },
            }

    elapsed = round(perf_counter() - begin, 2)
    report = {
        "protocol": (
            "Untouched warm test anchors (zero overlap with all 7 prior sample manifests "
            "and listwise-fit.txt). Training-only graph, frozen validation-fitted listwise "
            "ranker, 2,000 query bootstrap resamples. No checkpoint or serving change."
        ),
        "seed": SEED,
        "queries": len(queries),
        "query_sha256": query_sha,
        "fit_manifest_sha256": fit_manifest_sha,
        "model_sha256": checksum(MODEL),
        "edges_sha256": checksum(OUTPUT),
        "device": device,
        "seconds": elapsed,
        "reachability": reachability,
        "results": results,
        "deltas": deltas,
        "degree_slices": slices,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(f"\nSaved {OUT_JSON} in {elapsed}s", flush=True)
    for name, r in results.items():
        print(
            f"  {name:14s} nDCG@10={r['ndcg@10']:.5f} R@100={r['recall@100']:.5f} "
            f"zero_hit@100={100*r['zero_hit@100']:.2f}% pool_hit={100*r['pool_hit']:.2f}%",
            flush=True,
        )
    print("Deltas:", json.dumps(deltas, indent=2), flush=True)


if __name__ == "__main__":
    run()
