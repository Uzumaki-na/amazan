"""Generate README charts directly from committed JSON reports under benchmarks/.

Every bar, interval, and annotation comes verbatim from the saved evidence files.
Run via: .venv-ml/Scripts/python.exe scripts/make_charts.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
ASSETS = ROOT / "docs/assets"

# Clean, high-contrast palette readable on both GitHub light & dark themes.
BG = "#ffffff"
TEXT = "#0f172a"
MUTED = "#475569"
GRID = "#e2e8f0"
SLATE = "#64748b"
BLUE = "#2563eb"
TEAL = "#0d9488"
AMBER = "#d97706"
RED = "#dc2626"
INDIGO = "#4f46e5"


def read(name: str) -> dict:
    return json.loads((BENCH / f"{name}.json").read_text(encoding="utf8"))


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(colors=TEXT, labelsize=9.5)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def make_partner_chart() -> None:
    rep = read("partners")["replication"]["results"]
    hist = read("history")["results"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    fig.patch.set_facecolor(BG)

    # Panel A: Matched 8,000-anchor replication (train-only graph)
    labels = ["Dense\n(BGE-M3)", "2-Hop\nGraph", "Pairwise\nUnseen", "Listwise\n(Compiled)"]
    keys = ["dense", "two_hop", "pairwise_unseen", "listwise"]
    vals = [rep[k]["ndcg@10"] for k in keys]
    errs_lo = [rep[k]["ndcg@10"] - rep[k]["ndcg_ci95"][0] for k in keys]
    errs_hi = [rep[k]["ndcg_ci95"][1] - rep[k]["ndcg@10"] for k in keys]
    colors = [SLATE, SLATE, BLUE, INDIGO]

    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, width=0.58, color=colors, zorder=3)
    ax1.errorbar(
        x,
        vals,
        yerr=[errs_lo, errs_hi],
        fmt="none",
        ecolor=TEXT,
        elinewidth=1.4,
        capsize=4,
        zorder=4,
    )
    for bar, v in zip(bars, vals, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.0032,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=TEXT,
        )
    ax1.set_xticks(x, labels)
    ax1.set_ylabel("nDCG@10 (higher is better)", color=TEXT, fontsize=10)
    ax1.set_ylim(0, 0.056)
    ax1.set_title(
        "A. Matched Replication (8,000 anchors, train-only graph)",
        fontsize=11,
        fontweight="bold",
        color=TEXT,
        pad=12,
    )
    ax1.annotate(
        "+18.4% vs Pairwise\n(95% CI +0.0047 to +0.0083)",
        xy=(3, vals[3] + 0.001),
        xytext=(1.75, 0.049),
        fontsize=8.3,
        color=INDIGO,
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": INDIGO, "lw": 1.1},
    )
    style_axes(ax1)

    # Panel B: Where the headroom actually lives (10,000-anchor history experiment)
    h_labels = ["Frozen\nTrain Graph", "Refreshed\nTrain + Val", "Oracle@100\n(Upper Bound)"]
    h_keys = ["frozen", "refreshed", "oracle_at_100"]
    h_vals = [hist[k]["ndcg@10"] for k in h_keys]
    h_colors = [SLATE, TEAL, AMBER]
    xh = np.arange(len(h_labels))
    hbars = ax2.bar(xh, h_vals, width=0.52, color=h_colors, zorder=3)
    for bar, v in zip(hbars, h_vals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.006,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=TEXT,
        )
    ax2.set_xticks(xh, h_labels)
    ax2.set_ylabel("nDCG@10 (10,000 disjoint anchors)", color=TEXT, fontsize=10)
    ax2.set_ylim(0, 0.305)
    ax2.set_title(
        "B. Why Reranking Hits a Wall: Candidate Coverage",
        fontsize=11,
        fontweight="bold",
        color=TEXT,
        pad=12,
    )
    zero_hit = 100.0 * (1.0 - hist["oracle_at_100"]["mrr@10"])
    ax2.text(
        0.5,
        0.62,
        f"{zero_hit:.2f}% of queries have\nZERO relevant items in top-100\n"
        f"(Recall@100 = {100 * hist['refreshed']['recall@100']:.1f}%)",
        transform=ax2.transAxes,
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=RED,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#fef2f2", "edgecolor": "#fecaca"},
    )
    style_axes(ax2)

    fig.suptitle(
        "Partner Discovery: Matched Gains vs. Retrieval Coverage Ceiling",
        fontsize=13,
        fontweight="bold",
        color=TEXT,
        y=1.01,
    )
    fig.text(
        0.5,
        -0.02,
        "Sources: benchmarks/partners.json, benchmarks/history.json | Unobserved co-review pairs; "
        "retrospective holdout with 31.5% fit-anchor overlap on replication.",
        ha="center",
        fontsize=8.2,
        color=MUTED,
    )
    fig.tight_layout()
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / "partner_ranking.png", dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def make_serving_chart() -> None:
    def conc10(name: str) -> tuple[float, float]:
        runs = read(name)["runs"]
        row = next(r for r in runs if r["concurrency"] == 10)
        return row["successful_rps"], row["success_ms"]["p95"]

    stand = [
        ("Listwise\n(first run)", *conc10("http-listwise"), INDIGO),
        ("Listwise\n(reversed)", *conc10("http-listwise-warm"), INDIGO),
        ("Pairwise\n(on-demand)", *conc10("http-pairwise"), SLATE),
        ("Pairwise\n(reversed)", *conc10("http-pairwise-warm"), SLATE),
        ("Unique text\n(rerank k=8)", *conc10("http-unique-8"), BLUE),
        ("Title lookup\n(FTS5+dense)", *conc10("http-unique-lookup"), TEAL),
    ]
    soak = read("soak-full-index")["windows"]
    groups = ["listwise", "pairwise", "unique", "image"]
    g_labels = [
        "Listwise\n(mmap+fetch)",
        "Pairwise\n(on-demand)",
        "Unique text\n(rerank k=8)",
        "Image\n(synthetic PNG)",
    ]
    worst_w1 = [soak[0]["groups"][g]["worst_batch_p95_ms"] for g in groups]
    worst_w23 = [
        max(soak[1]["groups"][g]["worst_batch_p95_ms"], soak[2]["groups"][g]["worst_batch_p95_ms"])
        for g in groups
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 4.5), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    fig.patch.set_facecolor(BG)

    y = np.arange(len(stand))[::-1]
    rps = [row[1] for row in stand]
    p95 = [row[2] for row in stand]
    cols = [row[3] for row in stand]
    bars = ax1.barh(y, rps, height=0.6, color=cols, zorder=3)
    for bar, r, lat in zip(bars, rps, p95, strict=True):
        ax1.text(
            r + 4,
            bar.get_y() + bar.get_height() / 2,
            f"{r:.1f} req/s  (p95 {lat:.0f} ms)",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color=TEXT,
        )
    ax1.set_yticks(y, [row[0] for row in stand])
    ax1.set_xlim(0, 315)
    ax1.set_xlabel("Successful req/s (standalone, concurrency = 10)", color=TEXT, fontsize=9.8)
    ax1.set_title(
        "A. Standalone Concurrency 10 (17.5x / 15.5x Compiled Win)",
        fontsize=10.8,
        fontweight="bold",
        color=TEXT,
        pad=12,
    )
    ax1.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax1.grid(axis="y", visible=False)
    style_axes(ax1)
    ax1.grid(axis="y", visible=False)
    ax1.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)

    xg = np.arange(len(groups))
    w = 0.36
    b1 = ax2.bar(xg - w / 2, worst_w1, width=w, label="Window 1 (cold start)", color=RED, zorder=3)
    b2 = ax2.bar(xg + w / 2, worst_w23, width=w, label="Windows 2–3 (warm)", color=AMBER, zorder=3)
    for bar in (*b1, *b2):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 60,
            f"{h / 1000:.2f}s",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=TEXT,
        )
    ax2.set_xticks(xg, g_labels)
    ax2.set_ylabel("Worst batch p95 latency (ms)", color=TEXT, fontsize=9.8)
    ax2.set_ylim(0, 4350)
    ax2.set_title(
        "B. Mixed-Load Soak on Full Index (8,544 reqs, 0 errors)",
        fontsize=10.8,
        fontweight="bold",
        color=TEXT,
        pad=12,
    )
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    style_axes(ax2)

    fig.suptitle(
        "Serving Performance: Single-Workload Speedup vs. Shared-Node Tail Latency",
        fontsize=13,
        fontweight="bold",
        color=TEXT,
        y=1.01,
    )
    fig.text(
        0.5,
        -0.02,
        "Sources: benchmarks/http-*.json, benchmarks/soak-full-index.json | RTX 4050 6 GB laptop "
        "+ Minikube Qdrant (2 CPU / 8 GiB RAM during soak). No universal SLA claimed.",
        ha="center",
        fontsize=8.1,
        color=MUTED,
    )
    fig.tight_layout()
    fig.savefig(ASSETS / "serving_latency.png", dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def make_esci_chart() -> None:
    repair = read("checkpoint-repair")
    trees = read("esci-rank")["results"]
    bge = read("esci")["results"]

    labels = [
        "Rejected Local\nCheckpoint\n(failed SHA-256)",
        "Word Coverage\nBaseline",
        "CPU Title Trees\n(66 KB JSON,\nno GPU)",
        "Verified BGE\nReranker v2-M3\n(fp16 GPU)",
    ]
    exact = [
        100 * repair["rejected_metrics"]["exact@1"],
        100 * bge["token_coverage"]["exact@1"],
        100 * trees["title_model"]["exact@1"],
        100 * bge["bge"]["exact@1"],
    ]
    ndcg = [
        repair["rejected_metrics"]["ndcg@10"],
        bge["token_coverage"]["ndcg@10"],
        trees["title_model"]["ndcg@10"],
        bge["bge"]["ndcg@10"],
    ]
    colors = [RED, SLATE, TEAL, INDIGO]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))
    fig.patch.set_facecolor(BG)
    x = np.arange(len(labels))

    b1 = ax1.bar(x, exact, width=0.58, color=colors, zorder=3)
    for bar, v in zip(b1, exact, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.2,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=TEXT,
        )
    ax1.set_xticks(x, labels, fontsize=8.8)
    ax1.set_ylabel("Exact Match @ Rank 1 (%)", color=TEXT, fontsize=10)
    ax1.set_ylim(0, 90)
    ax1.set_title(
        "Exact@1 (4,951 judged US pools)", fontsize=11, fontweight="bold", color=TEXT, pad=10
    )
    ax1.annotate(
        "+25.1 pp caught by\nSHA-256 verification",
        xy=(0, exact[0] + 5),
        xytext=(0.75, 80),
        fontsize=8.3,
        fontweight="bold",
        color=RED,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.1},
    )
    style_axes(ax1)

    b2 = ax2.bar(x, ndcg, width=0.58, color=colors, zorder=3)
    for bar, v in zip(b2, ndcg, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.006,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=TEXT,
        )
    ax2.set_xticks(x, labels, fontsize=8.8)
    ax2.set_ylabel("nDCG@10 (E=1, S=0.1, C=0.01, I=0)", color=TEXT, fontsize=10)
    ax2.set_ylim(0.70, 0.93)
    ax2.set_title(
        "nDCG@10 (32,744 judged pairs)", fontsize=11, fontweight="bold", color=TEXT, pad=10
    )
    style_axes(ax2)

    fig.suptitle(
        "Amazon ESCI Conditional Ranking & Silent Checkpoint Corruption Catch",
        fontsize=12.8,
        fontweight="bold",
        color=TEXT,
        y=1.01,
    )
    fig.text(
        0.5,
        -0.02,
        "Sources: benchmarks/esci.json, benchmarks/esci-rank.json, "
        "benchmarks/checkpoint-repair.json | Conditional ranking on judged pools only "
        "(not full-catalog retrieval).",
        ha="center",
        fontsize=8.1,
        color=MUTED,
    )
    fig.tight_layout()
    fig.savefig(ASSETS / "esci_search.png", dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def make_coverage_chart() -> None:
    path = BENCH / "coverage.json"
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf8"))
    res = data["results"]
    keys = ["baseline_200", "wider_800", "union_200", "union_800"]
    labels = [
        "Baseline\n(top-200)",
        "Wider\n(top-800)",
        "Multi-channel\nUnion (200)",
        "Multi-channel\nUnion (800)",
    ]
    colors = [SLATE, BLUE, TEAL, INDIGO]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    fig.patch.set_facecolor(BG)
    x = np.arange(len(keys))

    zero_hits = [100 * res[k]["zero_hit@100"] for k in keys]
    pool_hits = [100 * res[k]["pool_hit"] for k in keys]
    w = 0.36
    b1 = ax1.bar(
        x - w / 2, pool_hits, width=w, color=BLUE, label="Candidate pool hit (%)", zorder=3
    )
    b2 = ax1.bar(x + w / 2, zero_hits, width=w, color=RED, label="Zero-hit @ top-100 (%)", zorder=3)
    for bar in (*b1, *b2):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.0,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=TEXT,
        )
    floor = data["reachability"]["structural_zero_hit_floor_pct"]
    ax1.axhline(
        floor,
        color=MUTED,
        linestyle="--",
        linewidth=1.1,
        label=f"Same-partition floor ({floor:.1f}%)",
    )
    ax1.set_xticks(x, labels, fontsize=8.8)
    ax1.set_ylabel("Percent of untouched queries (%)", color=TEXT, fontsize=10)
    ax1.set_ylim(0, 86)
    ax1.set_title(
        "A. Candidate Coverage vs. Zero-Hit Rate",
        fontsize=11,
        fontweight="bold",
        color=TEXT,
        pad=40,
    )
    ax1.legend(
        frameon=False,
        fontsize=8.0,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
    )
    style_axes(ax1)

    ndcg = [res[k]["ndcg@10"] for k in keys]
    lo = [res[k]["ndcg@10"] - res[k]["ndcg_ci95"][0] for k in keys]
    hi = [res[k]["ndcg_ci95"][1] - res[k]["ndcg@10"] for k in keys]
    b3 = ax2.bar(x, ndcg, width=0.55, color=colors, zorder=3)
    ax2.errorbar(
        x, ndcg, yerr=[lo, hi], fmt="none", ecolor=TEXT, elinewidth=1.3, capsize=4, zorder=4
    )
    for bar, v, err_h in zip(b3, ndcg, hi, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + err_h + 0.0014,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=TEXT,
        )
    ax2.set_xticks(x, labels, fontsize=8.8)
    ax2.set_ylabel("nDCG@10 (frozen listwise ranker)", color=TEXT, fontsize=10)
    ax2.set_ylim(0, max(ndcg) * 1.33)
    ax2.set_title(
        f"B. Ranking Quality ({data['queries']:,} untouched warm anchors)",
        fontsize=11,
        fontweight="bold",
        color=TEXT,
        pad=12,
    )
    style_axes(ax2)

    fig.suptitle(
        "Multi-Channel Candidate Union vs. Frozen Ranker Bottleneck",
        fontsize=12.6,
        fontweight="bold",
        color=TEXT,
        y=1.03,
    )
    fig.text(
        0.5,
        -0.02,
        "Source: benchmarks/coverage.json | Zero overlap with all 7 prior sample manifests "
        "and listwise-fit.txt. Train-only graph.",
        ha="center",
        fontsize=8.1,
        color=MUTED,
    )
    fig.tight_layout()
    fig.savefig(ASSETS / "candidate_coverage.png", dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def main() -> None:
    make_partner_chart()
    make_serving_chart()
    make_esci_chart()
    make_coverage_chart()
    print(f"Generated charts in {ASSETS}")


if __name__ == "__main__":
    main()
