---
title: amazan
status: final
created: 2026-07-27T09:53:15+0530
updated: 2026-07-28T11:46+05:30
---

# amazan

amazan is a multimodal product search and recommendation system: a shopper gives a text query **or** a product image, the system finds the matching product and surfaces ranked, human-legible *similar* products. Built on a 1.36M-row Amazon product metadata corpus, demonstrated on a single 6 GB-VRAM laptop for a portfolio/interview audience.

> Technical-how, model ladders, the architecture diagram, measured image-acquisition numbers, and rejected-alternative rationale live in `addendum.md`. The body of this PRD stays at the capability / requirement level.

---

## 1. Data Sources & Preprocessing

### 1.1 Corpus — two sources, merged

- **`metadata.parquet` (asaniczka/amazon-products-2023):** 1,356,431 product rows × 11 cols — `asin, title, imgUrl, productURL, stars, reviews, price, listPrice, category_id, isBestSeller, boughtInLastMonth`. Verified clean: 0 dup ASINs, 0 null titles, 0 null imgUrls, 232 categories, median category size 5,753. The product backbone.
- **McAuley-Lab/Amazon-Reviews-2023 (per-category slices):** the companion that earns the merge — Brands, Users, review text, **bought-together edges**, hierarchical category **names**, hi-res image URL field. None of these exist in the asaniczka parquet; they are the source of the graph, the ground-truth, and the human-legible taxonomy.

> Identity note (assumption, recorded): the working parquet is `asaniczka`, NOT McAuley — the brief implicitly assumed McAuley. The merge with McAuley slices is what supplies the graph + ground-truth; asaniczka alone is insufficient.

### 1.2 Image capability & the no-loose-file constraint

The system exposes an **image query** capability (search-by-image / find-similar-by-image). Product image pixels exist in **neither** corpus — only `imgUrl`s pointing at `m.media-amazon.com`. The acquisition mechanism, the measured download cost, the "no safer mirror exists" and "no slice" verdicts are specified in `addendum.md §A7`. Two capability-relevant constraints the PRD owns directly:

- **NFR-D1 (hard dev-environment constraint):** ingestion MUST NOT persist ~1.36M individual image files on disk — a directory of that many loose files collapses the editor/explorer on listing. Ingestion stream-decodes and discards image bytes; only the embedding tensor is persisted. (Lives as an NFR because it is a hard dev-environment constraint, not merely an implementation choice.)
- **Display source:** result-grid product images are **hot-linked from the live CDN** (`imgUrl`); the demo serves no image bytes from local disk.

### 1.3 Preprocessing jobs (the system depends on these before any modeling)

- **FR-P1 — Category labeling.** Resolve the opaque `category_id` (232 string values, no names) to a readable, hierarchical, named taxonomy via the McAuley merge; expose it as the browse/filter axis. Without this there is no human-legible category navigation for the demo.
- **FR-P2 — Feature columns.** Normalize `price`/`listPrice`; type-handle `stars`, `reviews` (count), `isBestSeller`, `boughtInLastMonth`. These are **ranking signals and display metadata**, not embedding inputs. Treating improper-price/missing rows (`<1%`) per typed rules. Splitting which signals become reranker features vs. pure display badges is an implementation decision (addendum).
- **FR-P3 — Bought-together edges + ground-truth split.** Build the per-category bought-together edge list from the McAuley merge; hold out a per-category slice as the **evaluation relevance set** (used by the quality bars in §3.4). This same edge list doubles as the system's auto-relevance ground truth — product search with no explicit labels needs a defensible relevance signal, and bought-together is it.
- **FR-P4 — imgUrl reachability.** Probe/flag dead `imgUrl`s at ingest time so image-query candidates lacking a thumbnail degrade gracefully in the UI (a placeholder chip) instead of erroring.

---

## 2. Capabilities & Functional Requirements

The shopper-facing surface is five capabilities. Out-of-scope items are listed in §2.6 with the locked decision each rides on.

### 2.1 C1 — Query & Find (the door)
The entry step: a shopper gives a text or image query; the system identifies the matching product. This is the door into C2, scored as part of the find flow — not a standalone capability (memlog #11).

- **FR-1.1 — Text query.** Accept a free-text query; encode and retrieve the best-matching product from the indexed corpus.
- **FR-1.2 — Image query.** Accept an image by file upload **or** pasted URL; encode and retrieve the best-matching product. `[ASSUMPTION]` no webcam/live capture (out of scope — ponytail).
- **FR-1.3 — Find-exact, confidence-gated.** Return a single top-1 product at high confidence ("this is the product"); at low confidence fall back to an "is it one of these?" shortlist for disambiguation rather than forcing a wrong match. `[ASSUMPTION]` the confidence threshold is an implementation/tuning parameter — tuned on the held-out bought-together slice (FR-P3) and reported as the operating point — not an FR-level value.

### 2.2 C2 — Show-Similar (the room; this is the product)
Given a found product (or any product the shopper clicks), surface a ranked grid of similar products along **named, switchable axes**, each a distinct ranking — so the multimodal + graph/GNN work is visible in the demo, never buried (decision Q1 this round).

- **FR-2.1 — Named similarity axes.** Offer three switchable rankings — **Visual** (image-embedding proximity), **Textual** (title/desc embedding proximity), and **Bought-together** (ranks by the **precomputed GNN product-node embedding** — proximity learned offline from the bought-together edges of FR-P3; no live graph traversal — addendum §A2/A6). The active axis is the shopper's choice.
- **FR-2.2 — Default axis.** A sensible default axis is shown first; switching is one click. `[ASSUMPTION]` default = Textual (or a fused default) — decided cheaply at implementation, not an FR-level call.
- **FR-2.3 — Recursive find-similar, grid-only.** Clicking a result makes it the new query and re-ranks the grid to its neighbours — fluid exploration, no product-detail-page navigation (per the locked architecture diagram, addendum §A2; no PDP by design).
- **FR-2.4 — Category-scoped similar.** Similar candidates are filtered to the same or adjacent categories (the taxonomy from FR-P1) to keep results coherent; a "search all categories" escape is available.
- Recommendations are **triggered only by the current query/product** — no persistent "for-you" profile feed (out of scope, memlog #12; no view/click logs exist in either corpus, so a feed would be synthetic and misleading).

### 2.3 C3 — Explain (separated from the grid)
Per-candidate human-legible explanation (memlog #7), surfaced on demand — never as inline prose on the grid (memlog #14).

- **FR-3.1 — On-click explanation panel.** Clicking a result opens a side/bottom panel with a structured rationale for that candidate (decision Q2 this round): which similarity axis matched, shared brand and/or category, any bought-together linkage, and a visual-similarity score. The grid itself stays clean.
- **FR-3.2 — Axis-aware rationale.** The panel's rationale reflects the currently-active similarity axis (FR-2.1), so explanation is consistent with what ranked the result — on the Visual axis, lead with visual similarity; on Bought-together, lead with the graph linkage.
- **FR-3.3 — Human-legible, not model-jargon.** Explanations use product/brand/category names the shopper recognizes — "same brand, frequently bought together, visual match" — over raw vector scores ("cosine 0.87, node-embedding L2 0.4").
- In-depth GNN/ablation justification lives in interview-prep + README, off-app — not in the demo UI (memlog #14).

### 2.4 C4 — Browse / Filter / Sort
Standard product-search controls over the similar-results grid.

- **FR-4.1 — Category facet.** Filter/zoom within the human-legible category taxonomy (FR-P1).
- **FR-4.2 — Price filter.** Price-range control using normalized price/listPrice (FR-P2).
- **FR-4.3 — Quality/signal filters.** Min-stars threshold; best-seller-only toggle (FR-P2 feature columns as filters).
- **FR-4.4 — Sort.** Sort by similarity score, price (asc/desc), review count, or popularity (`boughtInLastMonth`).
- **FR-4.5 — Visual signal chips.** Compact data-presenting badges on each tile (Best Seller, price/price-drop) that PRESENT data, not explain recommendations — chips are data signals; explanation is C3 (memlog #14).

### 2.5 C5 — Demo Experience (the hero)
The portfolio hook, then the handoff.

- **FR-5.1 — Architecture ride.** One bounded ~15-20 s interactive animated walkthrough of the pipeline (query → embed → Qdrant + GNN vectors → rerank → explained result), motion-driven (GSAP/Framer/Lottie + at most one lightweight WebGL flourish — **not** a bespoke 3D engine).
- **FR-5.2 — Hard handoff.** The ride ends with an immediate, hard transition into the live search tool (C1-C4). Scope guardrail (memlog #15): if the ride expands toward a bespoke 3D explorable graph scene, defer it to v2 — the ride is a bounded wow-moment, not the product.

### 2.6 Explicitly out of scope
- **Persistent "for-you" profile feed** — no view/click logs in either corpus; would be synthetic/misleading. Recs are query/product-triggered only (memlog #12).
- **Training/experiment dashboards as frontend features** — MLflow/pipeline views are dev-facing infra used as-intended, not built into the shopper UI (memlog #13).
- **Product-detail page (PDP)** — grid-only recursive flow by design (addendum §A2).
- **Hot-path graph traversal / "live graph reasoning"** — GNN produces precomputed vectors offline; the demo queries them in the ANN, never traverses the graph live (addendum §A6; rejects a fabricated horizon).
- **Inline explanation prose on the grid** — explanation is separated (C3); the grid is results-only (memlog #14).
- **Image capture via webcam / >2B-param image encoders / BEIR-SOTA / sub-ms rerank over 1M docs** — see addendum §A9, all explicitly rejected as fabricated horizons.

---

## 3. Non-Functional Requirements

### 3.1 Performance — hot path, on target hardware (RTX 4050 / 6 GB VRAM / 24 GB RAM)

| ID | NFR | Target | Basis |
|---|---|---|---|
| **NFR-S1** | Search latency, **p95**, end-to-end (embed → ANN → rerank top-50) | **≤ 300 ms** | Honest sum: embed ~30-80 ms + ANN ~5 ms + base-rerank top-50 ~25-60 ms. Declared "feels responsive," **not** sub-millisecond. Per-stage numbers **[FLOOR]**; the SUM is the grounded bar. |
| **NFR-S2** | Search latency, **p50** (stretch target, not a declared NFR) | **≤ 120 ms** | **Resolved (Finalize):** kept as a stretch target, NOT promoted to a declared NFR — the grounded, *measured* bar is NFR-S1 (p95 ≤ 300 ms); promoting p50 ≤ 120 ms to a hard NFR on floor-only per-stage latencies risks a fabricated-horizon claim. Achievable as p50 with top-20 rerank; never claimed as p95. |
| **NFR-S3** | ANN recall@10 vs brute-force, on our local eval | **≥ 0.95** | HNSW ef_search≈128; **target to be measured** on our held-out eval (FR-P3), not assumed. |

### 3.2 Capacity & offline cost (mostly **[MEASURED]** this session)

| ID | NFR | Target | Basis |
|---|---|---|---|
| **NFR-C1** | Corpus indexed | 1.36M products × 1024-d text vec (+ optional 512-d image, +64-128-d graph), fp16 | Full corpus — see §1.1. |
| **NFR-C2** | Vector index memory | ~2.8 GB base → ~4.5 GB with HNSW, **system RAM** | NOT in VRAM (VRAM reserved for encoders + reranker). **[FLOOR]** memory math. |
| **NFR-C3** | Image precompute, one-shot over full 1.36M | **~3.9 hr @ the measured 50-worker rate; ~1.5–2 hr projected at 150 workers** (network-bound, **no artificial throttle**) | **[MEASURED]** probe: 1000/1000 HTTP 200, **0** throttles, 97 req/s @ 50 workers. The ~1.5 hr end is a *projected* 150-worker rate (never run); 3.9 hr is the measured 50-worker rate extrapolated to 1.36M. See addendum §A7.3/A7.4. |
| **NFR-C4** | Image precompute, **no loose files** persisted | **0 GB** loose images on disk; **1.39 GB** embeddings (one file) | **[MEASURED]** wire+rate (14.6 KB/img × 1.36M = 20.2 GB over the wire); embedding footprint is geometric (1024-d fp16 × 1.36M) extrapolated from the probe. Jointly enforced with NFR-D1. |
| **NFR-C5** | GNN training, per demo category slice | **≤ 2 hr / slice** | PyG mini-batch on 50-300k-node heterogeneous graph; full-batch is infeasible (OGB). **[FLOOR]**. |

### 3.3 Durability / dev-environment data constraint

| ID | NFR | Target |
|---|---|---|
| **NFR-D1** | No loose image files on disk | Ingestion stream-decodes and discards image bytes; persists only the embedding tensor + hot-linked `imgUrl` for display. (Mechanism: addendum §A7.) |

### 3.4 Quality — what we CLAIM, and what we explicitly do NOT

- **Goal-NFR-Q1 — Beat our own BM25 baseline** over the same local eval, by a measurable margin. This is the *point* of the project: a dense + rerank + GNN stack beats a lexical BM25, documented with numbers (nDCG@10, recall@10, MRR@10 over the held-out bought-together slice).
- **Goal-NFR-Q2 — Documented uplift per stage:** BM25 baseline → dense (BGE-M3) → dense + rerank (+Δ) → dense + GNN-vectors + rerank (+Δ). Each Δ small, honest, and the *story* of the project. No single 10-point jump claimed; rerank uplift is expected in the honest +0.01-0.03 absolute band.
- **Goal-NFR-Q3 — BEIR contextualization (context, NOT parity).** Cite BEIR's well-known BM25→dense gap (~0.42 baseline vs ~0.47-0.49 strong dense) as **context** for why beating our own BM25 is a meaningful result. **Resolved (Finalize):** include as context. The hard claim ceiling (next paragraph) already explicitly excludes BEIR-leaderboard parity / SOTA — this is framing that strengthens the portfolio narrative, not a competitive claim. **[FLOOR]** for the cited numbers.

**Hard claim ceiling — rejected fabricated horizons:** we do **NOT** claim BEIR-leaderboard parity, do **NOT** claim "SOTA-grade retrieval," do **NOT** quote SigLIP/EVA zero-shot accuracy as if it were product-search mAP, do **NOT** claim "we rerank 1M docs sub-second" or "live graph reasoning in the demo." Every claim is defensible on a 4050 + 6 GB + 24 GB RAM, measured on our own eval, offline-load modeled. (Verdicts: addendum §A9.)

### 3.5 Hardware / environment

- **NFR-E1:** All inference fits the RTX 4050's 6 GB VRAM, or is CPU-offloaded with **documented latency impact**. Larger models are CUT (addendum §A3).
- **NFR-E2:** **Single-machine** deployment for the demo — one laptop, no GPU cluster required.

---

## 4. Success Metrics

Success Metrics are the goals that, if met, mean the project *succeeded* for its portfolio/interview purpose. Each pairs with a **counter-metric** — the thing we watch to ensure we didn't game the success metric to the detriment of the system. Every metric below is **measured on our own local eval** (the held-out bought-together slice, FR-P3), not assumed or imported.

| ID | Success Metric | Target | Counter-metric (anti-gaming) |
|---|---|---|---|
| **SM-1** | **Beat our own BM25 baseline** (nDCG@10, recall@10, MRR@10 over the held-out slice) | Measurable margin over BM25 (ties to Goal-NFR-Q1) | **Spurious-similar rate** — fraction of top-k "similar" results that are off-topic (manual sample). Pure nDCG-chasing can overfit to bought-together edges and surface odd neighbours. Bar: spurious-similar ≤ documented threshold; no metric-chasing that raises it. |
| **SM-2** | **Documented per-stage uplift** — BM25 → dense → dense+rerank → dense+rerank+GNN, each Δ honest | Each stage shows a measurable Δ over the prior (ties to Goal-NFR-Q2); rerank Δ in the honest +0.01–0.03 band | **No single 10-point jump claimed.** If a stage shows an implausibly large Δ, it's a measurement bug, not a win — re-check the eval before reporting. |
| **SM-3** | **Latency bar met, measured** — p95 search ≤ 300 ms end-to-end on the 4050 | Measured, not assumed (ties to NFR-S1) | **Rerank never breaches p95 for quality.** If pushing rerank to top-200 raises SM-1, latency rises too — that gain is *rejected*; rerank stays capped at top-20–50 (addendum §A4). |
| **SM-4** | **ANN recall@10 ≥ 0.95 vs brute-force** | Measured (ties to NFR-S3) | **Recall measured vs true brute-force top-10**, not vs a faster ANN's own output (circular / self-validating). Bar: the brute-force run is the reference. |
| **SM-5** | **Runs on the single laptop** — whole demo (offline build + online query) executes on 4050 / 6 GB / 24 GB RAM, no cluster | One machine (ties to NFR-E1/E2) | **VRAM peak logged per hot-path stage.** If a stage silently spills past 6 GB and CPU-offloads, the "single-machine" claim degrades. Bar: each stage's VRAM peak is logged and < 6 GB; any CPU-offload (e.g. large reranker) carries documented latency (addendum §A4). |
| **SM-6** | **Demo comprehensibility** — a recruiter "gets it" within the bounded hero ride + a short live session | Qualitative; the portfolio purpose itself | **Ride duration / scope creep.** If the hero ride balloons past ~20 s or toward a bespoke 3D scene, it breaks the guardrail (memlog #15) and the demo *loses* comprehensibility. Bar: ride stays bounded; tracked against FR-5.1/5.2. |

**Counter-metric discipline:** a success metric that can only be hit by breaking its counter-metric is a loss, not a win. We report the pair together.

---

## 5. User Journeys

A consumer product-search product warrants a narrated, end-to-end user session. The *audience* is a recruiter browsing the demo, but the journey is written as a real shopper session so it (a) stress-tests the FRs as a narrative and (b) doubles as the interview demo script. Persona context lives inline; no standalone persona section.

### UJ-1 — "furnish the room around this lamp" (Maya)

**Maya** is refurnishing her first apartment. She saw a brass reading lamp at a friend's place, snapped a photo, and wants to find it — then find everything that *goes* with it. She's on her laptop, ten free minutes.

| Step | What Maya does | What the system does | FRs touched |
|---|---|---|---|
| 1 | Opens the demo. The **architecture ride** plays — a ~15 s animated walkthrough of query → embed → Qdrant + GNN vectors → rerank → explained result. | Rides the pipeline visualization once, then **hard-handoffs** into the live search tool. | FR-5.1, FR-5.2 |
| 2 | Lands on the search surface. She uploads the lamp photo (her snap). | Image is encoded (ViT-B-16); retrieve the best-matching product. **Confidence is marginal** — the lamp is a common shape — so the system returns an **"is it one of these?"** shortlist, not a forced single match. | FR-1.2, FR-1.3 |
| 3 | She taps the right lamp from the shortlist. | That product becomes the anchor; the grid populates with similar products, default axis shown first. | FR-2.2, FR-1.3 |
| 4 | She wants things that *go with* the lamp, not just look like it. She switches the similarity axis to **Bought-together**. | Grid re-ranks by GNN/graph proximity over bought-together edges from FR-P3 — the differentiator is now visible. | FR-2.1, FR-2.4 |
| 5 | The grid shows a side table, a bulb pack, a throw pillow. She filters to the **Home / Lighting** category facet to stay coherent. | Category-scoped filter applies (taxonomy from FR-P1); grid narrows to on-category bought-together neighbours. | FR-4.1, FR-2.4 |
| 6 | A side table catches her eye but she's unsure why it's "similar." She clicks it. | An **on-click explanation panel** opens: "frequently bought together with the lamp · same brand (BrandX) · visual match (low). The grid stays clean. | FR-3.1, FR-3.2, FR-3.3 |
| 7 | She likes the side table. She clicks it. | It becomes the new anchor — grid **recursively re-ranks** to its neighbours (no PDP, no page-away navigation). She's now exploring "furnish around the side table." | FR-2.3 |
| 8 | She sorts by **price (asc)** and toggles **best-seller-only** to find a reliable, cheap version of the table. | Sort + quality filter apply over the grid; **Best Seller** chips signal the data, not an explanation. | FR-4.2, FR-4.3, FR-4.4, FR-4.5 |
| 9 | Done in eight moves. She has a lamp, a side table, and a bulb pack — a furnished reading nook. | Recs were **triggered only by her current query/product** throughout — no profile, no "for you" feed, no tracking. | memlog #12 (out-of-scope) |

**What UJ-1 exercises:** image query → confidence-gated find-exact → named-axis switch (Textual→Bought-together, the GNN differentiator made visible) → category filter → on-click explain panel → recursive grid-only find-similar → sort + quality filter + signal chips → and the no-feed/no-PDP constraints holding throughout. It is also the interview demo script: run steps 1-9 live.

---

## 6. Glossary

Defined once so architecture, story, and sprint workflows can source-extract without ambiguity.

- **Find-exact** (FR-1.3) — the high-confidence single-match return of C1; the *door* into the product. At low confidence falls back to an "is it one of these?" shortlist.
- **Find-similar / Show-similar** (C2) — ranked neighbours of an anchor product, surfaced as a recursive, grid-only flow (no PDP).
- **Similarity axis** — **Visual** (image-embedding proximity), **Textual** (title/desc embedding proximity), **Bought-together** (proximity from the **precomputed GNN product-node embedding**, learned offline from the bought-together edges; no live traversal). Shopper-switchable (FR-2.1).
- **Bought-together edges** (FR-P3) — per-category co-purchase edges from the McAuley merge; both the graph signal AND the auto-relevance ground truth (held-out slice).
- **The ride** (FR-5.1) — the bounded ~15-20 s animated architecture walkthrough; hard-handoffs into the live tool (FR-5.2).
- **Signal chips** (FR-4.5) — compact data-presenting tile badges (Best Seller, price/price-drop) that *present* data, never *explain* recommendations (explanation = C3).
- **GNN-precomputed vector** — the per-product node embedding produced offline by the heterogeneous GraphSAGE; lives in the same Qdrant ANN as the text/image vectors. The hot path queries it; the graph is never traversed live (addendum §A2/A6).
- **[FLOOR] / [MEASURED]** — provenance tags: [FLOOR] = floor-reasoned from first principles, not freshly cited; [MEASURED] = probed this session (A7.3). The §3.4 hard-claim-ceiling governs what we do not assert.

---

## Open items

- **`[NOTE FOR PM]` NFR-S2 — RESOLVED (Finalize triage):** kept as a stretch target, NOT promoted to a declared NFR. Rationale inline in §3.1 — promoting p50 ≤120 ms to a hard NFR on floor-only per-stage latencies risks a fabricated-horizon claim; the grounded, measured bar stays NFR-S1 (p95 ≤300 ms).
- **`[NOTE FOR PM]` Goal-NFR-Q3 — RESOLVED (Finalize triage):** BEIR included as *context* (the well-known BM25→dense gap frames why beating our own BM25 is meaningful), explicitly NOT a parity/SOTA claim. Resolved inline in §3.4.
- **§2 `[ASSUMPTION]` triage — RESOLVED (Finalize triage):** all three are **non-blockers** (none would make the PRD unsafe for UX/architecture/epics), deferred to implementation time with revisit conditions: (a) FR-1.2 webcam capture stays OUT (file-upload only) — revisit if a recruiter-safe in-browser capture lib becomes trivial; (b) FR-1.3 find-exact confidence threshold stays an impl/tuning value, not FR-level — revisit only if the gate behaviour proves UX-meaningful; (c) FR-2.2 default similarity axis stays "settled at impl (Textual or fused)" — revisit at story time once the fused-vector decision is made. `[ASSUMPTION]` tags retained as honest markers.
- **Essential Spine complete** — §4 Success Metrics (counter-metrics SM-1..SM-6) and §5 User Journey (UJ-1, "furnish the room around this lamp", Maya) authored. PRD body §§1-5 drafted; proceeding into Finalize (memlog audit → input reconciliation → reviewer pass → polish → close).
