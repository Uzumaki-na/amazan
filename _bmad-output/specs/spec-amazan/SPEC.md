---
id: SPEC-amazan
companions:
  - '../../planning-artifacts/prds/prd-amazan-2026-07-27/prd.md'
  - '../../planning-artifacts/prds/prd-amazan-2026-07-27/addendum.md'
  - '../../planning-artifacts/architecture/architecture-amazan-2026-07-28/ARCHITECTURE-SPINE.md'
sources: []
---

> **Canonical contract.** This SPEC and the files in `companions:` are the complete, preservation-validated contract for what to build, test, and validate. Source documents listed in frontmatter are for traceability only — consult them only if you need narrative rationale or prose color this contract intentionally omits. The three companions are authored, adopted artifacts (`prd.md` and `addendum.md` from `bmad-prd`, `ARCHITECTURE-SPINE.md` from `bmad-architecture`) — read them alongside this kernel for FR/NFR/SM detail (PRS), model-ladder and measured-number depth (addendum), and the 15 binding invariants AD-1..AD-15 (spine, stable IDs, citable downstream).

# amazan — Multimodal Product Search & Recommendation (portfolio)

## Why

amazan exists to prove, on a single 6 GB-VRAM / 24 GB-RAM laptop, that a dense + rerank + GNN multimodal retrieval stack beats a lexical BM25 baseline on a real 1.36M-row Amazon corpus. It is a portfolio/interview artifact for an ML-engineer audience — built by Kami, judged by recruiters/interviewers. The honesty discipline is itself the point: claims beat our *own* BM25 with measured, per-stage uplift; we assert no BEIR-leaderboard parity, no sub-ms rerank over 1M docs, no "live graph reasoning," and never dress a free single-laptop or HF-Spaces-CPU tier as 300 ms cloud-prod latency. The real perceived gap the demo closes: product search with no explicit labels needs a defensible relevance signal, and per-category bought-together co-purchase edges are it — so the GNN differentiator is surfaced in the demo, never buried.

## Capabilities

- **CAP-1 — Query & Find (the door)**
  - **intent:** A shopper gives a text query or a product image (file upload or pasted URL) and the system returns the single best-matching product at high confidence, or a low-confidence "is it one of these?" shortlist for disambiguation rather than a forced wrong match.
  - **success:** Top-1 product returned when confidence is high; low-confidence queries fall back to a shortlist instead of a wrong match, end-to-end over the indexed 1.36M corpus (confidence threshold tuned on the held-out bought-together slice and reported as the operating point).

- **CAP-2 — Show-Similar (the room; this is the product)**
  - **intent:** For any anchor product, surface a ranked grid of similar products along three named, shopper-switchable axes — Visual (image-embedding proximity), Textual (title/description proximity), and Bought-together (proximity from the precomputed GNN product-node embedding).
  - **success:** All three axes deliver distinct rankings per anchor with one-click switching; the Bought-together axis ranks by the precomputed GNN vector with no live graph traversal; candidates are category-scoped with a "search all categories" escape.

- **CAP-3 — Explain (separated from the grid)**
  - **intent:** On demand, surface a human-legible per-candidate rationale that reflects the currently-active similarity axis.
  - **success:** An on-click panel opens naming the matched axis, shared brand and/or category, any bought-together linkage, and a visual-similarity score — in product terms ("same brand, frequently bought together, visual match"), not model jargon; the grid itself stays clean.

- **CAP-4 — Browse / Filter / Sort**
  - **intent:** The shopper can facet, filter, and sort the similar-results grid over index metadata using the human-legible category taxonomy and normalized feature columns.
  - **success:** Category facet, price range, min-stars / best-seller toggle, and sort by similarity / price / reviews / popularity all apply over the grid; tile signal-chips present data (Best Seller, price/price-drop) and never explain recommendations.

- **CAP-5 — Demo Experience (the hero)**
  - **intent:** Deliver a bounded animated walkthrough of the pipeline that hard-handoffs into the live search tool.
  - **success:** A ~15-20 s architecture ride walks query -> embed -> ANN + GNN vectors -> rerank -> explained result, then immediately transitions into the live CAP-1..CAP-4 tool; the ride stays bounded and never expands toward a bespoke 3D scene.

- **CAP-6 — Offline build pipeline (enabler)**
  - **intent:** The system produces, once as a batch, the searchable corpus — the named category taxonomy, the bought-together edges + held-out eval split, the normalized feature columns, the text/image/graph embeddings over the full 1.36M corpus, and the registered models — without persisting loose image files.
  - **success:** One offline pipeline produces the parquet + embedding artifacts in object storage (0 loose image files; images stream -> decode -> embed -> discard), the model registry holds pinned checkpoints plus the one genuinely-built GNN, and the BM25 -> dense -> +rerank -> +GNN uplift is measured on the held-out slice with each stage's Delta documented honestly.

## Constraints

- **Single-laptop envelope (NFR-E1/E2, SM-5):** the whole demo — offline build + online query — runs on one RTX 4050 6 GB-VRAM / 24 GB-RAM machine. Rules out a GPU cluster and any model that doesn't fit 6 GB (or CPU-offload with documented latency).
- **Honest quality and latency bars (PRD §3.4):** every committed number is grounded or honestly tagged `[FLOOR]`/`[MEASURED]`; the quality claim is "beat our own BM25 baseline by a measured margin with documented per-stage uplift" — explicitly NOT BEIR-leaderboard parity, NOT zero-shot-accuracy-as-mAP, NOT sub-ms rerank over 1M docs, NOT live-graph reasoning, and a free CPU tier is never dressed as 300 ms. Rules out fabricated horizons.
- **Offline owns all artifacts; online reads only (AD-2):** the index, collections, and embeddings are mutated only by the offline pipeline; the online query path exposes read methods only — no live ingest, no hot-path upsert, no hot-path graph traversal. Rules out two owners of the index and live mutation from the hot path.
- **No loose image files (NFR-D1/NFR-C4, AD-12):** ingestion stream-decodes and discards image bytes; only embedding tensors persist, as FEW large parquet objects; display images are hot-linked from the live CDN. Rules out ~1.36M loose files and image bytes served from local disk.
- **Full corpus (PRD §1.1):** all 1.36M products are indexed (the toy slice was dropped). Rules out a 10k-row demonstrator corpus.
- **Secrets never in config/git (AD-4):** all secrets (MinIO keys, HF token, QDRANT_URL, Postgres DSN, HF Spaces vars) live only in a gitignored `.env` loaded by settings, never in YAML or committed. Rules out committed credentials.
- **Two free tiers, one application (AD-3/AD-5/AD-10):** a local k3s GPU tier (canonical) and a free HF Spaces CPU tier (always-on public URL) run the same application, adapter-switched by config; the frontend is a static build on a free host. Rules out a paid cloud cluster and a second codebase.
- **Human-in-the-loop infrastructure (AD-14):** the build delivers infra-as-code (Helm charts, manifests, Dockerfiles); environment bring-up the agent cannot self-run is delivered as an ordered copy-pasteable runbook the user operates. Rules out silently-assumed or auto-run cluster/tool setup.

## Non-goals

- No persistent "for-you" profile feed — no view/click logs exist in either corpus; a feed would be synthetic and misleading.
- No product-detail page (PDP) — a grid-only recursive flow by design.
- No hot-path graph traversal / "live graph reasoning" — GNN vectors are precomputed offline and queried in the ANN.
- No inline explanation prose on the grid — explanation is on-click (CAP-3); the grid is results-only.
- No webcam / live image capture — file upload or pasted URL only.
- No training, experiment, or observability dashboards surfaced as frontend features — MLflow and Grafana are dev-infra, never linked from the shopper UI (AD-11/AD-15).
- No BEIR-leaderboard parity or "SOTA-grade retrieval" claims; no quoted zero-shot accuracy dressed as product-search mAP.
- No >2B-parameter image encoders (EVA-02-bigE ~5B and EVA-CLIP-18B are explicitly CUT).
- No artificial rate-limiting of image download — 429 backoff is recovery only, honoring Retry-After.
- Revisitable deferrals (not v1, each with a revisit condition in the spine's Deferred section): KServe-Triton, ColBERT multi-vec, the full enterprise Kubeflow platform + real cloud k8s, and the p50 ≤ 120 ms stretch (NFR-S2, kept a stretch target, not a declared NFR).

## Success signal

A recruiter opens the public demo URL, watches the bounded architecture ride hard-handoff into the live tool, and runs the full Maya journey (image query -> confidence-gated find -> switch to the Bought-together axis -> category filter -> on-click explain -> recursive grid -> sort + quality filter) — and the demo executes end-to-end on the single 4050 / 6 GB / 24 GB laptop with p95 search ≤ 300 ms measured on a live SLO dashboard, ANN recall@10 ≥ 0.95 vs brute-force on the held-out slice, VRAM peak < 6 GB logged per hot-path stage, and the BM25 -> dense -> +rerank -> +GNN uplift table logged with every Delta honest and beating the lexical BM25 baseline. No fabricated horizons anywhere in the story.

## Assumptions

- The working identity parquet is `asaniczka` (not McAuley); the McAuley per-category merge supplies the graph edges, the held-out ground truth, and the hierarchical category names the asaniczka parquet lacks.
- Image query is file-upload or pasted URL only; no webcam capture (revisit if a recruiter-safe in-browser capture path becomes trivial).
- The find-exact confidence threshold is an implementation/tuning parameter tuned on the held-out slice and reported as the operating point — not a fixed FR-level value.
- The default Show-Similar axis is Textual or a fused default, settled cheaply at implementation — not an FR-level call.

## Open Questions

- Does the text cross-encoder reranker apply per similarity axis (all three axes, or only Visual/Textual)? A query-path logic choice, not a cross-unit contract; decided at story/implementation time (architect open item, `.memlog.md` #26 of the architecture run), not specced here.