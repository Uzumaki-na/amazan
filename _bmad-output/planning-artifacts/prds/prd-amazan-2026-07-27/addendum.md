# amazan — Technical Addendum

Companion to `prd.md`. Holds the technical-how, options-considered, mechanism decisions, and sizing data that the PRD body deliberately keeps at capability level. Every claim here is either **grounded** (citable source saved to `research-sources/`) or tagged **[FLOOR]** (reasoned from first principles, not freshly cited this session). Grounded numbers from this session's direct `curl` probes are tagged **[MEASURED]**.

---

## A1. Hardware envelope (the binding constraint)

Dev/demo machine: laptop — **Intel i5-13450HX**, **24 GB system RAM** (shared with the GPU memory window → effective free < 24 GB), **NVIDIA RTX 4050 with 6 GB VRAM**.

The binding constraint is **VRAM (6 GB), not compute throughput**. Every model choice below either fits 6 GB VRAM or is CUT / CPU-offloaded. Recorded as project memory (`dev-hardware.md`).

---

## A2. Architecture — two pipelines, one corpus

### Offline build (runs once on the laptop; outputs persisted to disk)

```
metadata.parquet  (1.36M rows, 11 cols — the asaniczka product backbone)
  + McAuley-Lab/Amazon-Reviews-2023 per-category slices
       (Brands, Users, review text, bought-together edges,
        hierarchical category NAMES, hi-res image URL field)
       │
       ├──[Preprocess]── title cleanup; price normalize; category_id → readable
       │                  taxonomy (McAuley ships the names); imgUrl reachability
       │                  check (mark dead URLs); join keys
       ├──[Text block]── BGE-M3 encodes title (+ desc/reviews) →
       │                 dense 1024-d + sparse + ColBERT multi-vec → embeddings.parquet
       ├──[Image block]── stream imgUrl → decode 224 → ViT-B-16 → 512-d fp16.
       │                 Bytes DISCARDED after embed (zero loose files).
       │                 Demo hot-links m.media-amazon.com CDN for display.
       ├──[Graph block]── heterogeneous graph (product / category / brand / user /
       │                 review nodes + edge types) → per-category heterogeneous
       │                 GraphSAGE (PyG NeighborLoader mini-batch) → product node
       │                 embeddings (64-128-d), PRECOMPUTED → node-vecs.parquet
       └──[Index build]── Qdrant: 1.36M points, HNSW; vectors = fused text+image
                          (+graph). fp16 in system RAM (~2.8 GB base → ~4.5 GB w/ HNSW).
```

### Online demo (hot path — must feel responsive; see NFR-S1)

```
user: text query → BGE-M3 encode (sparse+dense, ~30-60ms)
      OR  image   → ViT-B-16 encode (~8-15ms)
      │
      ├── Qdrant HNSW top-50  (~5ms, RAM-resident)
      ├── bge-reranker-v2-m3 on 20-50 (q, candidate-title) pairs  (~25-60ms)
      └── Vite grid renders candidates: <img src=imgUrl> (CDN hot-link),
          + stars/price/best-seller badges from the parquet

click a product (find-similar):
      └── ANN search using THAT product's stored vector → ranked neighbours
          filtered to same/adjacent category → grid re-renders
```

**Only the two encoders run in the hot path.** The GNN is entirely offline — it produces node vectors that sit in the *same* Qdrant index; the demo never traverses the graph live. This is the line between "graph-aware retriever" (honest) and "live graph reasoning" (a fabricated horizon, excluded by design).

---

## A3. Model ladder (grounded)

Source: `research-sources/openclip_results.csv` (raw open_clip benchmark CSV, fetched this session) + paper abstracts (SigLIP 2303.15343, EVA-02 2303.15389).

| Model | Params | IN-1k zero-shot | 6 GB fit? | Role |
|---|---|---|---|---|
| **ViT-B-16 (dfn2b)** | 149.6 M | 76.24 % | ✅ ~0.6 GB | **PRIMARY image encoder** |
| ViT-B-16-SigLIP-256 | 203 M | 76.53 % | ✅ | alt primary |
| ViT-L-14-quickgelu (dfn2b) | 428 M | 81.41 % | ✅ ≤224 res, tight at 336 | quality-up option |
| EVA02-L-14 (merged2b) | 428 M | 79.77 % | ✅ | quality-up option |
| ViT-SO400M-SigLIP-384 | 877 M | 83.08 % | ⚠️ ceiling-risk (offline-only) | offline-only quality-up |
| EVA-02-CLIP-E/14+ | ~5.0 B | 82.0 % | ❌ ~20 GB fp16 weights alone | **CUT** — confirmed via EVA-02 paper abstract |
| EVA-CLIP-18B | ~18 B | — | ❌ | **CUT** |

**Verdict:** Primary image encoder = **OpenCLIP ViT-B-16 (dfn2b)** — trivially fits 6 GB, frees VRAM for BGE-M3 + reranker to co-reside on the hot path. ViT-L-14 / EVA02-L as quality-up if headroom allows. SigLIP-SO400M only for an offline image pass, never co-resident with text+reranker. **Anything >2 B params is CUT** — grounded by the EVA-02 paper abstract (~5 B / 82 %, not fittable).

---

## A4. Text encoder & cross-encoder reranker

Sources: `research-sources/mc-bge-m3.md/.html`, `mc-bge-reranker-{base,large,v2-m3}.md` + HTML cards.

**Text — BGE-M3 (1024-d):** unified dense + sparse + ColBERT in one pass (the differentiator). Backbone xlm-roberta-large ≈ 560 M, fp16 ~1.1 GB. 8192-token ctx (we use 512 for titles; long-context headroom reserved for descriptions/reviews). bge-large-en-v1.5 (1024/512, ~335 M) is a lighter pure-English fallback.

⚠️ BGE-M3 (~1.1 GB) + ViT-B-16 (~0.6 GB) ≈ 1.7 GB — co-residency with a reranker is the real VRAM test.

**Reranker — bge-reranker-v2-m3 (or base):** cross-encoder; HF card verbatim "more accurate but less efficient" than the embedding model — the canonical quality/speed tradeoff, exactly our use. **Top-k for rerank = 20-50, not 200** (demo NFR is "feels responsive," so rerank stays off the critical-feel path).
- **base reranker (~278 M) on GPU** for the hot path (~25-60 ms for top-50 pairs) — the declared path.
- **large reranker (~560 M) on i5 CPU** as a *deliberate* "refined results" second click (~200-500 ms, visible latency, acceptable only as a toggle).
- Rerank nDCG@10 *uplift* on top of a bi-encoder's top-k is **[FLOOR]** of order +0.01-0.03 absolute on BEIR — a few honest points over our own bi-encoder baseline, NOT a 10-point jump.

---

## A5. Vector ANN at 1.36M × 1024-d

Sources: `research-sources/qdrant-articles.html`, `qdrant-dedicated-vector-search.html`, `faiss-README.md`.

**Memory math (RAM-bound, not VRAM-bound — vectors live in system RAM).** [FLOOR]
- 1.36M × 1024 × 4 B (fp32) ≈ **5.6 GB**. fp16 ≈ **2.8 GB**. Fits 24 GB RAM comfortably. NOT loaded into VRAM — VRAM stays for encoders + reranker.
- HNSW graph adds ~1.3-1.6× base → ~3.6-4.5 GB fp16 total. Still fine in RAM.

**Latency.** [FLOOR — HNSW theory] HNSW search at 1.36M, 1024-d, fp16, RAM-resident, 1 query, ef_search≈128, recall@10 ≈ 0.95-0.98: **~2-8 ms** on the i5. The latency that *feels* slow is everything *around* the ANN (embed + rerank + UI), not the ANN itself.

**Decision:** **Qdrant HNSW (fp16) in system RAM** as default; FAISS HNSW / IVF-PQ as a documented comparison run. GPU ANN (RAFT/cuVS) is tractable but **unnecessary** — RAM-HNSW is already ms-trivial and frees VRAM for models. Honest bar: **p95 search < 300 ms end-to-end**.

---

## A6. GNN feasibility

Source: `research-sources/ogb-products-graphsage-README.md` (verbatim: full-batch GraphSAGE on ogbn-products 2.4M nodes *"will consume large amounts of GPU memory"* — memory-bound even on a 4090).

Our graph is **~1.36M product nodes** scoped to **per-category slices (50-300k nodes)** per the locked data decision — NOT 2.4M. So:
- Heterogeneous GraphSAGE/GATv2/RGCN/HGT on a per-category slice with PyG NeighborLoader **mini-batching fits 6 GB VRAM**. Tractable and honest.
- Full-corpus full-batch is infeasible-by-design (same as ogbn-products); mini-batch is the honest architecture.

**Train time & inference.** [FLOOR] Per-slice train: a few epochs over 50-300k-node heterogeneous graph, 2-3-layer, mini-batch 1024, on the 4050 → **~10 min – ~2 hr/slice** depending on slice size. A funnelled few slices (the demo categories) is demo-realistic — NOT "all 232 categories."

**Inference is PRECOMPUTED, not hot-path.** Embedding a query node + 1-/2-hop subgraph ≈ 10-50 ms [FLOOR], but live edge traversal (pull neighbours from the graph store) is the part that bites at demo time. → **GNN = offline node-embedding producer**; the hot path queries precomputed vectors in the same Qdrant ANN as the others. **No hot-path graph traversal in the demo.**

---

## A7. Image acquisition — mechanism, measurement, verdicts  [MEASURED]

The load-bearing mechanism decision this session. Three verdicts, all grounded:

### A7.1 No safer source than m.media-amazon.com exists — VERIFIED
- **HF `McAuley-Lab/Amazon-Reviews-2023`:** repo = **912 files, ZERO image bytes** (no `.jpg/.png/.tar/.zip`). The `images` mentions in the card are a *feature column name* whose values are external `m.media-amazon.com` URLs — the bytes are not bundled.
- **HF datasets matching "amazon":** the top-25 are all review-text/sentiment (`fancyzhx/amazon_polarity`, the `SetFit/*` family, `amazon_reviews_multi`) — **none is an image mirror**.
- **UCSD upstream `meta_<Category>.jsonl.gz`:** store the same external URLs.
→ The only place these image bytes exist is Amazon's media CDN. There is no HF/UCSD mirror of the product images keyed by ASIN.

### A7.2 Mechanism — Option A (stream → embed → discard; zero loose files)
Download each thumbnail **into memory** → decode to 224 → ViT-B-16 forward → collect the embedding → **discard the JPEG bytes**. The only thing persisted to disk is the embedding tensor. The demo UI hot-links the live `imgUrl` for display, so the result grid is `<img src=imgUrl>` served from Amazon's CDN. **Zero local image files, ever** — directly resolves the "1.36M loose files crashes VS Code/Explorer" pain that motivated this.

### A7.3 Measured probe [MEASURED] — 1000 images, 50 concurrent workers, no auth, no throttle
| Measured | Value |
|---|---|
| Sampled hosts | 20,000/20,000 = `m.media-amazon.com` (pure static CDN, **not** the storefront) |
| HTTP 200s | **1000 / 1000** |
| 429s (throttle) | **0** |
| Other errors | **0** |
| Sustained throughput | **97.3 req/s @ 50 workers** (latency-bound, median 419 ms/img) |
| Per-image | **14.6 KB** avg |
| Over the wire, full 1.36M | **20.2 GB** (matches the user's earlier "20 GB last time" calibration) |
| **Persisted to disk** | **0 GB** loose files + **1.39 GB** embeddings (one file) |

**Risk honesty:** a 1000-image probe cannot prove a throttle *never* triggers later in a 1.36M run. The downloader ships **429 → `Retry-After` backoff as a *recovery* mechanism, not an artificial throttle** (user directive: no rate limit). It only kicks in *if* the CDN ever pushes back, which it did not at 50 workers. The fear of "Amazon banning my IP" does not apply to the static media CDN — it is built to be fetched at volume, no login, no account to ban.

### A7.4 Time projection  [MEASURED → projected]
- **~3.9 hr** at the measured 50-worker rate (~232 min).
- **~1.5-2 hr** at **~150 workers** — safe to bump since zero throttle was measured at 50.
- Total wire cost 20.2 GB; **0 GB persisted**; 1.39 GB embeddings.

### A7.5 Slice DROPPED — user gate, honored
A corpus slice (e.g. top-20 categories = ~23%) would give **same-or-better** ANN recall and GNN-feasibility metrics (smaller graph is easier), but **worse** on coverage-dependent metrics — nDCG@10 / MRR@10 over the held-out bought-together edges — because the candidates across the slice boundary were deleted. By the user's standing gate ("if completely confident the slice gives same-or-better metrics → slice; else don't"), I am **not confident** the slice matches on coverage-dependent metrics → **do not slice. Full 1.36M corpus.** The slice idea was retained only as a *dev-loop* option and then dropped when the probe itself functionally validated the pipeline on 1000 images — full corpus it is.

### A7.6 When it runs
The 1.5-3.9 hr download executes at **story/implementation time** (after epics exist), not during PRD authoring. The PRD captures the decision + measured cost; the build runs later.

---

## A8. Category distribution (sizing data, measured)

From the just-run polars pass on `metadata.parquet`: **232 categories**, median category size **5,753 products**. Top sizes: 28,657 / 24,697 / 19,757 / 18,949 / 18,498 …

Cumulative coverage (recorded for any future scope decisions; the demo uses the full corpus per A7.5):

| Top-N categories | Products | % of corpus |
|---|---|---|
| 5 | 110,558 | 8 % |
| 10 | 197,117 | 14 % |
| 20 | 315,781 | 23 % |
| 40 | 495,204 | 36 % |
| 80 | 818,953 | 60 % |
| 232 | 1,356,431 | 100 % |

---

## A9. Honest quality bars — and what we explicitly do NOT claim

The architecture verdicts the grounding forced:

1. **CUT** EVA-02-bigE (~5 B) / EVA-CLIP-18B / any >2 B image tower — confirmed via the EVA-02 paper abstract.
2. **IN** OpenCLIP ViT-B-16 (primary), SigLIP-SO400M (ceiling-risk, offline-only), BGE-M3 (dense+sparse+ColBERT), bge-reranker-v2-m3/base (GPU top-20-50), Qdrant HNSW fp16 in RAM, per-category heterogeneous GraphSAGE (PyG mini-batch, precomputed embeddings → ANN).
3. **OFF hot path:** GNN graph traversal, large reranker, image at >224 res, EVA02-L, ViT-L at 336.

**Rejected fabricated horizons:** no "we rerank 1M docs sub-second," no "CLIP-18B in the demo," no "BEIR SOTA," no quoting SigLIP/EVA zero-shot accuracy as product-search mAP. Every claim is "defensible on a 4050 + 6 GB + 24 GB RAM, measured on our own eval, offline-load modeled."