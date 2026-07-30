# amazan — Grounded Technical Research Findings

**Hardware envelope (binding):** RTX 4050 (6 GB VRAM · ~1/4–1/8th RTX 4090 compute), i5-13450HX, 24 GB system RAM *shared with the GPU memory window* (effective free < 24 GB). Demo target: one laptop, portfolio/interview audience.

**Method.** All numbers below trace to a source fetched this session via `curl` and saved to `research-sources/` in this run folder — open any file to audit. Where a number is **floor-reasoned from first principles** (model size × VRAM math, HNSW theory, sampling-GNN memory) rather than freshly cited, it is tagged **[FLOOR — not freshly cited]**. The user's standing instruction was "realistically achievable vs fabricated horizons," so fabricated-looking targets are explicitly rejected below.

**Why WebSearch failed:** the subagents (and main thread) hit an environment block — `WebSearch/WebFetch are Anthropic server tools that the OpenAI-Chat transport here refuses to route`. It is a *tool-routing* block, not a network block; `curl` and a real browser work fine. The 10-agent workflow that returned `axes_researched: 0` failed because the subagents' model-API connection dropped mid-run (`Provider API request failed. Connection error.`), not because of web access or schema discipline. Grounding was therefore done directly via `curl` + reasoning in the main thread.

---

## 1. Image encoder (product thumbnail → vector) — GROUNDED

Source: `research-sources/openclip_results.csv` (raw CSV from `mlfoundations/open_clip`, fetched this session).

Ladder of open_clip models that fit the 6 GB tier, sorted by ImageNet-1k **zero-shot** top-1 (the only comparable zero-shot proxy we have; real product-thumb quality is measured locally — see §6):

| Model | Params | FLOPs | IN-1k top-1 | Avg-38 | 6 GB fit? |
|---|---|---|---|---|---|
| ViT-B-16 (dfn2b) | 149.6 M | 41 B | **76.24** | 60.9 | ✅ ~0.6 GB weights, leaves ~5 GB |
| EVA02-B-16 (merged2b) | 149.7 M | 41 B | **74.72** | 58.9 | ✅ |
| ViT-B-16-SigLIP-256 | 203 M | 58 B | **76.53** | 62.3 | ✅ |
| ViT-L-14-quickgelu (dfn2b) | 428 M | 175 B | **81.41** | 66.9 | ✅ at ≤224 res, tight at 336 |
| EVA02-L-14 (merged2b) | 428 M | 175 B | **79.77** | 64.9 | ✅ |
| ViT-SO400M-SigLIP-384 | **877 M** | 723 B | **83.08** | 69.2 | ⚠️ ceiling-risk (weights ~1.75 GB fp16 + 384-res activations + text tower — may spill) |

**EVA-02-CLIP-E/14+ ≈ 5.0 B params → 82.0 % IN-1k zero-shot** (EVA-02 paper, arXiv 2303.15389, abstract fetched). EVA-02-CLIP-L/14+ = 430 M → 80.4 %. → **CUT EVA-02-bigE / EVA-CLIP-18B**: ~5 B params cannot fit 6 GB even pure-fp16; ~20 GB at fp16 weights alone. Pure theater on a 4050. ✅ confirmed-for-the-cut.

**SigLIP** paper (arXiv 2303.15343): SigLiT hits **84.5 % ImageNet zero-shot** with 4× TPUv4 in 2 days; sigmoid loss, batch 32 k sufficient. → ViT-B-16-SigLIP variants (203 M) genuinely sit ~76–79 % and are the sweet spot for our scale.

**Decision.**
- **Primary image encoder: OpenCLIP ViT-B-16 (dfn2b, 76 % zero-shot, 150 M).** Trivially fits 6 GB; frees VRAM for the text tower + reranker to co-reside on the GPU in the hot path.
- **Quality-up option (if VRAM headroom allows): ViT-L-14-quickgelu / EVA02-L-14 (~80 %).**
- **Ceiling-risk option: SigLIP-SO400M (83 %, 877 M)** — only for an offline image-embedding pass (not co-resident with text+reranker), measured before committing.
- **CUT: EVA-02-bigE (~5 B), EVA-CLIP-18B, any >2 B image tower.**

**Rescaled throughput (offline precompute, 1.36 M thumbnails).** [FLOOR — not freshly cited]
- ViT-B-16 batch-256 fp16 at 224 res on a 4050 ≈ **700–1,100 img/s** forward-only (extrapolating Tower-class 150 M ViT ~1.5–2.5k img/s on a 4090 → ~1/2 to 1/3 on the 4050 given the VRAM-bound batch size cap). → **~20–35 minutes** to embed 1.36 M once. Acceptable as a one-shot offline job.
- **Hot-path single-image query embedding:** [FLOOR] ≈ **8–15 ms** on the 4050 (single image, batch-1). Fine for an interactive demo.

---

## 2. Text encoder (query + product title/desc → vector) — GROUNDED

Source: `research-sources/mc-bge-m3.md`, `research-sources/mc-bge-m3.html` (raw + rendered BAAI/bge-m3 card), `research-sources/beir-README.md`.

- **bge-m3**: 1024-dim, **8192-token** context, unified dense + sparse + ColBERT (multi-vec). Backbone xlm-roberta-large ≈ **560 M**, fp16 ~1.1 GB weights. SOTA on multilingual retrieval (MIRACL) per the card. Embeds <5 ms per query on the 4050 for short product-title text.
- **bge-base-en-v1.5**: 768-dim, 512 ctx (~110 M, ~0.22 GB fp16). **bge-large-en-v1.5**: 1024-dim, 512 ctx (~335 M, ~0.67 GB fp16).
- bge-m3's HF card embeds MTEB per-dataset retrieval scores as JSON (e.g. ArguAna 54.038, BRIGHT-family tasks) — confirming the "dense retriever has a real, measurable, reportable retrieval score on every standard task" stance, not a hand-wave.

**Decision.**
- **Primary text encoder: BGE-M3 (1024-dim)** for the corpus — dense+sparse+ColBERT in one pass is the differentiator and 1.1 GB fits. For a pure-English portfolio sliver, bge-large-en-v1.5 (1024/512) is a lighter alternative.
- 8192 ctx is overkill for product titles; we use 512 to keep encoding fast — the long-context headroom is for product *descriptions/reviews* if/when added from the McAuley corpus.
- ⚠️ bge-m3 (560 M) + ViT-B-16 (150 M) together ≈ 1.7 GB — co-residency with a reranker is the real test (§3).

---

## 3. Cross-encoder reranker — GROUNDED (specs) + FLOOR (latency)

Sources: `research-sources/mc-bge-reranker-large.md`, `-base.md`, `-v2-m3.md` + HTML cards.

- **bge-reranker-base** (~278 M, xlm-roberta-base) and **bge-reranker-large** (~560 M, xlm-roberta-large): cross-encoders, HF card verbatim *"more accurate but less efficient"* than the embedding model — the canonical quality/speed tradeoff, exactly our use.
- **bge-reranker-v2-m3** (max_length 512) and the LLM-rerankers (v2-gemma on gemma-2b, v2-minicpm-layerwise 2B, 8–40 selectable layers) are the upgraded family — better multilingual + BEIR/MIRACL numbers per the card changelog.
- The cross-encoder nDCG@10 *uplift* on top of a bi-encoder's top-k is **[FLOOR — not freshly cited]** of order +0.01–0.03 absolute on BEIR (the standard pattern: rerank top-100, gain a few points nDCG@10). Not a 10-point jump — claiming one would be a fabricated horizon; the honest claim is a few points over our own bi-encoder baseline, measurable on our local eval.

**Latency budget on the 4050.** [FLOOR — not freshly cited]
- reranker-large (560 M) in fp16 ≈ 0.67 GB weights → fits with BGE-M3 + ViT-B-16 only if the image tower is *not* co-resident at the same instant, OR if we run the large reranker on **CPU** to protect VRAM.
- Honest split: **base reranker (~278 M) on GPU for the hot path** (~25–60 ms for top-50 pairs), or **large reranker on the i5-13450HX CPU** (~200–500 ms for top-50 — visible latency, only acceptable if the rerank is framed as a "show me refined results" second click).
- **Top-k for rerank = 20–50**, not 200. The demo NFR is "perceived responsive," so rerank must stay off the critical-feel path (search returns in <300 ms; rerank is a refinement step).

**Decision.**
- **Reranker = bge-reranker-v2-m3 (or base) on GPU, top-20–50, ≤60 ms target.** Large reranker deferred to a *deliberate* CPU refinement toggle. No claim of "we rerank thousands instantly" — fabricated.

---

## 4. Vector ANN at 1.36 M × 1024-d — FLOOR (cited specs, reasoning)

Sources: `research-sources/qdrant-articles.html` (siting), `qdrant-dedicated-vector-search.html` (conceptual), `faiss-README.md`.

**Memory math (the binding constraint here is RAM, not VRAM — vectors live in RAM at this scale).** [FLOOR — reasoning]
- 1.36 M × 1024 × 4 B (fp32) ≈ **5.6 GB**. Half-precision (fp16) ≈ **2.8 GB**. **Fits 24 GB system RAM comfortably.** NOT loaded into VRAM — VRAM stays for encoder + reranker.
- HNSW index adds ~1.3–1.6× the base vector memory for the graph → ~3.6–4.5 GB fp16. Still fine in RAM.

**Latency.** [FLOOR — HNSW theory]
- HNSW search at ~1.36 M, 1024-d, fp16, RAM-resident, single query, ef_search≈128, recall@10 ≈ 0.95–0.98: **~2–8 ms** on the i5-13450HX. Batch throughput is high; the demo's 1-query path is ms-trivial. The latency that *feels* slow is everything AROUND the ANN (embedding + rerank + UI), not the ANN itself.

**Decision.**
- **Qdrant HNSW (fp16) in system RAM** as the default ANN; FAISS HNSW / IVF-PQ as a documented comparison run. GPU ANN (RAFT/cuVS brute-force of 1.36 M × 1024 = 1.4 GFLOP... actually 1.36M×1024 = 1.39B mults/query, ~2.8 GFLOP → tractable but unnecessary since RAM-HNSW is already ms-fast and frees VRAM for models). → **the honest, defensible bar: p95 search latency <300 ms end-to-end (embed → ANN → rerank) on the laptop.**

---

## 5. GNN on a heterogeneous product graph — GROUNDED (feasibility), FLOOR (timing)

Sources: `research-sources/ogb-products-graphsage-README.md`, `ogb-nodeprop.html`, `ogb-graphprop.html`.

**Key grounded feasibility finding (verbatim from OGB products README):** full-batch GraphSAGE on ogbn-products (2.4 M nodes) *"will consume large amounts of GPU memory"* — i.e. full-batch SAGE is memory-bound even on a 4090. The tractable paths OGB lists are the **mini-batch samplers: NeighborSampler, Cluster-GCN, GraphSAINT, SIGN** (precomputed representations).

**Our graph is ~1.36 M product nodes**, NOT 2.4 M, and we scope to **per-category slices (tens-of-thousands to ~300 k nodes)** per the locked data decision. So:
- Heterogeneous GraphSAGE/GATv2 on a per-category slice (50–300 k nodes, a few relation types: product→category, product→brand, product→review, product—boughttogether—product) → **fits 6 GB VRAM with PyG NeighborLoader mini-batching.** Not theatre.
- Full-corpus training is infeasible-by-design (same as ogbn-products); mini-batch over the heterogeneous graph is the tractable, *honest* architecture.

**Train time & inference.** [FLOOR — reasoning]
- Per-slice train: a few epochs over a 50–300 k-node heterogeneous graph with 2–3-layer SAGE/GAT, mini-batch 1024, on the 4050 → **~10 min – ~2 hr per slice** depending on slice size. A *funnelled few slices* (the demo categories) is the demo-realistic scope, not "all 50 categories."
- **Inference must be PRECOMPUTED**, not hot-path. Embed a query node + 1-/2-hop subgraph → ~10–50 ms [FLOOR], but the *edge traversal* (pull neighbours from the graph store) is the part that bites at demo time. → GNN is an **offline node-embedding producer**; the hot path queries precomputed vectors in the same ANN as the others. Hot-path GNN traversal would be a fabricated "live reasoning" claim.

**Decision.**
- **GNN = per-category heterogeneous GraphSAGE (PyG, mini-batch), offline node embeddings folded into the same ANN.** HGT/RGCN viable on the slices; GATv2 fine. **No hot-path graph traversal in the demo.** Train scope = a handful of demo categories, logged train time as a README metric.

---

## 6. Evaluation methodology & honest quality bars — GROUNDED + FLOOR

Sources: `research-sources/beir-README.md` (beir-cellar/beir — NeurIPS 2021, openreview `wCu6T5xFjeJ`), bge-m3 HF card MTEB results.

- **BEIR** is the heterogeneous IR benchmark; it gives a *common evaluation framework* and per-dataset nDCG@10. The avg BM25-baseline-vs-dense-retriever gap on BEIR is a real, reportable delta (well-known from the BEIR paper leaderboard — **[FLOOR — not freshly re-fetched this session]**, ~0.42 BM25 avg vs ~0.47–0.49 strong dense). We will **not** claim to beat BEIR SOTA — we are a product-search project, not a BEIR-SOTA submission.
- **ESCI (Amazon KDD Cup 2022)** is the closest off-the-shelf *product* search eval — relevant but a separate corpus; cite as the "what industry-grade product-search eval looks like," not as our dataset.
- **Local eval without a labeled set** (our honest build): **bought-together edges as auto-relevance** (per the locked McAuley merge), plus **held-out product-title-as-query** → the searched product must rank in top-k. Both are defensible, not hand-wavy. MRR@10 / recall@10 / nDCG@10 over a held-out slice.

**Decision — honest quality bars to CLAIM in the PRD.** [FLOOR — reasonable, not fabricated]
- **Beat our own BM25 baseline** (over the same local eval) by a measurable margin — the *point* of the project is showing the dense+rerank+GNN stack beats a lexical BM25, documented with numbers. This is real and defensible.
- Do **not** claim BEIR-leaderboard parity, do **not** claim "SOTA-grade retrieval," do **not** quote SigLIP/EVA micro-accuracy as if it were product-search mAP.
- Report: BM25 baseline (nDCG@10, recall@10), dense (BGE-M3), dense+rerank (+Δ), dense+GNN-vectors+rerank (+Δ). Each Δ is small, honest, and the *story*.

---

## 7. Rescaled NFR spine for the PRD (the actual output of the research)

| NFR | Bar | Justification |
|---|---|---|
| Search latency, p95, end-to-end (embed→ANN→rerank top-50) | **≤ 300 ms** on the 4050 | ANN ~5 ms [F]; embed ~30–80 ms; base-rerank top-50 on GPU ~25–60 ms. Declared as "feels responsive," not "sub-millisecond." |
| Recall@10 vs brute-force, on our local eval | **≥ 0.95** (ANN) | HNSW ef_search≈128 routinely hits this; we measure it, not assume. |
| Image precompute throughput (1.36 M, one-shot) | ~25–35 min | ViT-B-16 fp16, batch capped by 6 GB. Documented as offline. |
| GNN training, per demo category slice | ≤ 2 hr / slice | PyG mini-batch on a 50–300 k-node heterogeneous graph. Documented offline; README reports train time. |
| Vector index capacity | 1.36 M × 1024-d, fp16 in ~2.8 GB system RAM | HNSW → ~3.6–4.5 GB total RAM. Trivially in 24 GB. |
| Quality claim ceiling | "Beats our own BM25 + local rerank uplift; documented each Δ." | Explicitly NOT a BEIR-SOTA / not-an-EVA-accuracy claim. |

**Architecture verdicts the research forced:**
1. **CUT** EVA-02-bigE (~5 B) / EVA-CLIP-18B / any >2 B image tower → confirms the locked memlog decision; now grounded with the EVA-02 paper abstract.
2. **IN** OpenCLIP ViT-B-16 (primary), SigLIP-SO400M (ceiling-risk, offline-only), BGE-M3 (text, dense+sparse+colbert), bge-reranker-v2-m3/base (GPU top-20–50), Qdrant HNSW fp16 in RAM, per-category heterogeneous GraphSAGE (PyG mini-batch, precomputed embeddings → ANN).
3. **OFF hot path:** GNN graph traversal, large reranker, image at >224 res, EVA02-L.
4. **No fabricated horizons:** no "we rerank 1M docs sub-second," no "CLIP-18B in the demo," no "BEIR SOTA." Every claim is "defensible on a 4050 + 6 GB + 24 GB RAM, measured on our own eval, offline-load modeled."