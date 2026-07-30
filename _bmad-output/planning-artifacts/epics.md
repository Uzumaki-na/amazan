---
stepsCompleted: ["step-01-validate-prerequisites", "step-02-design-epics"]
inputDocuments:
  - '../prds/prd-amazan-2026-07-27/prd.md'
  - '../prds/prd-amazan-2026-07-27/addendum.md'
  - '../architecture/architecture-amazan-2026-07-28/ARCHITECTURE-SPINE.md'
  - '../../specs/spec-amazan/SPEC.md'
---

# amazan - Epic Breakdown

## Overview

This document provides the complete epic and story breakdown for amazan, decomposing the requirements from the PRD, Architecture spine, and the canonical SPEC into implementable stories. Stable IDs from the PRD (`FR-`, `FR-P`, `NFR-`, `SM-`) and the spine (`AD-`) are preserved verbatim for downstream traceability — stories will cite them rather than renumber. A partial UX design contract (`bmad-ux`) was produced (DESIGN.md frontmatter + EXPERIENCE.md frontmatter stubs, with 18 captured design decisions in the memlog). Frontend stories draw from these UX-DRs; the remaining UX refinement (Stitch handoff) is deferred to after backend completion.

## Requirements Inventory

### Functional Requirements

**C1 — Query & Find (the door)**

- **FR-1.1 — Text query.** Accept a free-text query; encode and retrieve the best-matching product from the indexed corpus. *(CAP-1)*
- **FR-1.2 — Image query.** Accept an image by file upload **or** pasted URL; encode and retrieve the best-matching product. No webcam/live capture (out of scope). *(CAP-1)*
- **FR-1.3 — Find-exact, confidence-gated.** Return a single top-1 product at high confidence ("this is the product"); at low confidence fall back to an "is it one of these?" shortlist for disambiguation. Confidence threshold is an impl/tuning value tuned on the held-out bought-together slice (FR-P3) and reported as the operating point. *(CAP-1)*

**C2 — Show-Similar (the room)**

- **FR-2.1 — Named similarity axes.** Offer three switchable rankings — **Visual** (image-embedding proximity), **Textual** (title/desc embedding proximity), **Bought-together** (ranks by the precomputed GNN product-node embedding; no live graph traversal). Active axis is the shopper's choice. *(CAP-2)*
- **FR-2.2 — Default axis.** A sensible default axis is shown first; switching is one click. Default = Textual (or a fused default), decided at implementation. *(CAP-2)*
- **FR-2.3 — Recursive find-similar, grid-only.** Clicking a result makes it the new query and re-ranks the grid to its neighbours — no product-detail-page navigation. *(CAP-2)*
- **FR-2.4 — Category-scoped similar.** Similar candidates filtered to same/adjacent categories (taxonomy from FR-P1); a "search all categories" escape is available. *(CAP-2)*

**C3 — Explain (separated from the grid)**

- **FR-3.1 — On-click explanation panel.** Clicking a result opens a side/bottom panel with a structured rationale for that candidate; the grid itself stays clean. *(CAP-3)*
- **FR-3.2 — Axis-aware rationale.** The panel's rationale reflects the currently-active similarity axis — on Visual lead with visual similarity; on Bought-together lead with graph linkage. *(CAP-3)*
- **FR-3.3 — Human-legible, not model-jargon.** Explanations use product/brand/category names ("same brand, frequently bought together, visual match") over raw vector scores. *(CAP-3)*

**C4 — Browse / Filter / Sort**

- **FR-4.1 — Category facet.** Filter within the human-legible category taxonomy (FR-P1). *(CAP-4)*
- **FR-4.2 — Price filter.** Price-range control using normalized price/listPrice (FR-P2). *(CAP-4)*
- **FR-4.3 — Quality/signal filters.** Min-stars threshold; best-seller-only toggle (FR-P2 feature columns as filters). *(CAP-4)*
- **FR-4.4 — Sort.** Sort by similarity score, price (asc/desc), review count, or popularity (`boughtInLastMonth`). *(CAP-4)*
- **FR-4.5 — Visual signal chips.** Compact data-presenting badges on each tile (Best Seller, price/price-drop) that PRESENT data, not explain recommendations. *(CAP-4)*

**C5 — Demo Experience (the hero)**

- **FR-5.1 — Architecture ride.** One bounded ~15-20s interactive animated walkthrough of the pipeline (query → embed → Qdrant + GNN vectors → rerank → explained result), motion-driven (GSAP/Framer/Lottie + at most one lightweight WebGL flourish — not a bespoke 3D engine). *(CAP-5)*
- **FR-5.2 — Hard handoff.** The ride ends with an immediate, hard transition into the live search tool (C1-C4). Scope guardrail: if the ride expands toward a bespoke 3D explorable graph scene, defer it to v2. *(CAP-5)*

**Preprocessing (the system depends on these before any modeling; offline, enabler CAP-6)**

- **FR-P1 — Category labeling.** Resolve `category_id` (232 opaque ids) to a readable, hierarchical, named taxonomy via the McAuley merge; expose as the browse/filter axis. *(CAP-6)*
- **FR-P2 — Feature columns.** Normalize `price`/`listPrice`; type-handle `stars`, `reviews`, `isBestSeller`, `boughtInLastMonth`. Ranking signals + display metadata, NOT embedding inputs. Improper-price/missing rows (<1%) per typed rules. *(CAP-6)*
- **FR-P3 — Bought-together edges + ground-truth split.** Build the per-category bought-together edge list from the McAuley merge; hold out a per-category slice as the evaluation relevance set. Doubles as the system's auto-relevance ground truth. *(CAP-6)*
- **FR-P4 — imgUrl reachability.** Probe/flag dead `imgUrl`s at ingest so image-query candidates lacking a thumbnail degrade gracefully (a placeholder chip). *(CAP-6)*

### NonFunctional Requirements

**Performance (hot path, RTX 4050 / 6GB VRAM / 24GB RAM)**

- **NFR-S1 — Search latency, p95, end-to-end (embed → ANN → rerank top-50): ≤ 300 ms.** Honest sum (per-stage [FLOOR]); the SUM is the grounded bar.
- **NFR-S2 — Search latency, p50 (stretch target, NOT a declared NFR): ≤ 120 ms.** Kept as stretch; never claimed as p95.
- **NFR-S3 — ANN recall@10 vs brute-force, local eval: ≥ 0.95.** Measured on held-out (FR-P3), not assumed.

**Capacity & offline cost (mostly [MEASURED])**

- **NFR-C1 — Corpus indexed:** 1.36M × 1024-d text vec (+512-d image, +64-d graph), fp16.
- **NFR-C2 — Vector index memory:** ~2.8 GB base → ~4.5 GB w/ HNSW, **system RAM** (not VRAM). [FLOOR].
- **NFR-C3 — Image precompute, one-shot over full 1.36M:** ~3.9 hr @ measured 50-worker rate (~1.5-2 hr projected @150 workers, never run); network-bound, **no artificial throttle**. [MEASURED] 97 req/s @ 50 workers, 0 throttles.
- **NFR-C4 — Image precompute, 0 loose files:** 0 GB loose images; 1.39 GB embeddings (one file). [MEASURED].
- **NFR-C5 — GNN training, per demo category slice: ≤ 2 hr / slice.** PyG mini-batch on 50-300k-node heterogeneous graph. [FLOOR].

**Durability / dev-environment**

- **NFR-D1 — No loose image files on disk.** Ingestion stream-decodes and discards image bytes; persists only the embedding tensor + hot-linked `imgUrl` for display.

**Hardware / environment**

- **NFR-E1 — All inference fits the RTX 4050's 6 GB VRAM,** or is CPU-offloaded with documented latency. Larger models CUT.
- **NFR-E2 — Single-machine deployment** — one laptop, no GPU cluster.

**Quality (what we CLAIM, and what we do NOT) — Success Metrics SM-1..SM-6 with counter-metrics**

- **Goal-NFR-Q1 — Beat our own BM25 baseline** over the local eval, by a measurable margin (nDCG@10, recall@10, MRR@10 over the held-out slice). *(SM-1; counter: spurious-similar rate)*
- **Goal-NFR-Q2 — Documented uplift per stage:** BM25 → dense (BGE-M3) → dense+rerank (+Δ) → dense+GNN+rerank (+Δ). Each Δ small, honest; rerank uplift expected +0.01-0.03 absolute. *(SM-2; counter: no single 10-point jump)*
- **Goal-NFR-Q3 — BEIR contextualization (context, NOT parity).** Cite the well-known BM25→dense gap (~0.42 vs ~0.47-0.49) as context, NOT a parity/SOTA claim. *(SM-3/SM-4 named below)*
- **SM-3 — Latency bar met, measured — p95 search ≤ 300 ms** on the 4050. *(counter: rerank never breaches p95 for quality; stays top-20-50)*
- **SM-4 — ANN recall@10 ≥ 0.95 vs true brute-force** top-10. *(counter: measured vs true brute-force, not vs a faster ANN's own output)*
- **SM-5 — Runs on the single laptop — whole demo on 4050/6GB/24GB.** *(counter: VRAM peak logged per hot-path stage, < 6 GB)*
- **SM-6 — Demo comprehensibility — recruiter "gets it" within the bounded ride + short live session.** *(counter: ride duration/scope creep; stays bounded)*
- **Hard-claim ceiling (rejected fabricated horizons):** NO BEIR-leaderboard parity, NO "SOTA-grade retrieval," NO SigLIP/EVA zero-shot as product-search mAP, NO "rerank 1M sub-second," NO "live graph reasoning." Every claim defensible on a 4050 + 6GB + 24GB. (Verdicts: addendum §A9.)

### Additional Requirements

**From the Architecture spine (AD-1..AD-15 — each a binding technical decision; stable IDs, cited by stories):**

- **AD-1 — Dual-paradigm topology.** Online = hexagonal (`api/` depends only on ports in `core/`); offline = pipes-and-filters (containerized KFP stages in `offline/`). Both depend on `core/`, never each other. `web/` depends on `api/` over HTTP. **Starter/greenfield seed:** uv workspace root + `pyproject.toml`; source tree `api/ offline/ core/ charts/ deploy/ web/` (embeddings/index/weights NOT in repo — MinIO per AD-12).
- **AD-2 — Offline owns all artifacts; online reads only.** Index mutated only offline; online ANN adapter exposes search/fetch-by-ASIN only, no upsert/create_collection reachable from the hot path. No hot-path graph traversal.
- **AD-3 — Three named ports, config-switched adapters.** ANNPort / EncoderPort / RerankerPort in `core/`; `deployment.tier` selects the adapter. Adding an encoder/reranker/ANN = new adapter in `core/`, never an `api/` change.
- **AD-4 — Shared config contract + pydantic schema; secrets never in YAML.** `core/config/shared.yaml` (dims, ASIN key, collection+vector names, HNSW M/ef, registry names+aliases, `deployment.tier`, Qdrant payload field schema: `category_id`,`category_name`,`price`,`price_normalized`,`stars`,`reviews`,`isBestSeller`,`boughtInLastMonth` + types) backed by ONE pydantic schema imported by both sides. Secrets in gitignored `.env` via pydantic-settings. Offline uses DVC `params.yaml` + `dvc.yaml`.
- **AD-5 — Two free deployment tiers, one app.** Tier 0 = local k3s on the 4050, GPU fp16 (satisfies NFR-S1+E1). Tier 1 = HF Spaces free CPU ~16GB, Qdrant EMBEDDED read-only, weights baked in, CPU adapters; latency honestly `[FLOOR]` above NFR-S1 (never 300ms). Frontend = static Vite build on Vercel free; reads backend URL from config.
- **AD-6 — Local infra = k3s + Helm for everything (docker-compose dropped).** All dev infra + k8s/MLOps layer Helm-managed on one k3s cluster; only query service + model-server pods use GPU. RAM ~12-17GB `[FLOOR]`, single-user, tight.
- **AD-7 — Offline orchestrator = KFP; four concerns not collapsed.** The offline DAG is a Kubeflow Pipelines pipeline; thin amazan CLI is only a dev-ergonomics entrypoint. KFP=DAG, DVC=data/versioning, MLflow=metrics+registry, Katib=HPO.
- **AD-8 — Kubeflow SUBSET, not the full platform.** INCLUDED: KFP, Katib, KServe. EXCLUDED: notebook servers, Training Operator, multi-tenancy, dashboard, Knative (KServe RAW). Full enterprise k8s DEFERRED.
- **AD-9 — Model serving = KServe RAW on k3s; ONNX is quality-up; Triton deferred.** Query service calls KServe InferenceServices over localhost (`[FLOOR]` ~1-5ms). Default = torch fp16 GPU; quality-up = ONNX Runtime GPU (same InferenceService, swapped image). On HF Spaces the SAME model-server image runs STANDALONE behind CPU ports.
- **AD-10 — Qdrant two-tier behind one ANNPort.** Tier 0 = Qdrant SERVER (k3s, config-flip to remote via QDRANT_URL); Tier 1 = Qdrant EMBEDDED read_only, index baked in. One collection, ASIN point-id (string), 3 named vectors (text_dense BGE-M3 1024-d fp16, image ViT-B-16 512-d fp16, graph GNN 64-d fp16); sparse in Qdrant sparse index. ColBERT DEFERRED.
- **AD-11 — MLflow full MLOps; dev infra only, never a frontend feature.** Tracking + Model Registry + artifacts; backend Postgres in k3s; artifact root s3://amazan-mlflow/ on MinIO. Registry: amazan/clip-vit-b16, amazan/bge-m3, amazan/bge-reranker-v2-m3 (HF-commit version), amazan/gnn-product-encoder (aliased production). MLflow UI never linked from frontend.
- **AD-12 — MinIO canonical artifacts; DVC owns datasets, MLflow owns models.** Buckets: s3://amazan-artifacts/embeddings/ (text.parquet, image.parquet, graph.parquet — FEW large, NOT loose files), models/, s3://amazan-mlflow/, s3://amazan-data/ (DVC remote: raw parquet + McAuley slices + held-out split).
- **AD-13 — Eval = ranx as a KFP stage; polars, no pandas; pydantic-settings+YAML not hydra.** Eval (nDCG@10/recall@10/MRR@10 over FR-P3 held-out) → MLflow + Q2 uplift table. Encoders stay HF safetensors; GNN = torch.save(state_dict)+PyG class. pytrec-eval alt.
- **AD-14 — Human-in-the-loop infra; agent codes infra-as-code, human operates via runbook.** Agent delivers Helm charts/manifests/Dockerfiles; for setup it cannot self-run (k3s install/up, `helm install` of dev infra + Kubeflow subset, Katib/KServe controllers, `.env` secrets, HF Spaces deploy) it delivers an **ordered copy-pasteable runbook**: command → what → success signal → report-back. The user runs it; agent resumes on confirmation. Pause+ask when intervention needed.
- **AD-15 — Observability = Prometheus + Grafana, RAM-bounded.** Prometheus v3.13.1 (chart 29.20.0) scrapes k3s /metrics, cAdvisor, FastAPI `/metrics` (prometheus-fastapi-instrumentator); Grafana 13.1.1 (chart 10.5.15) renders two dashboards — SLO p95 latency + RAM+VRAM peak — backing SM-3/SM-5 with LIVE telemetry. RAM-capped retention (short window). Both Helm-managed on k3s, dev infra, never linked from frontend. Full retention/federation DEFERRED to enterprise-k8s.

**Greenfield starter / stack (from spine Structural Seed + Stack — pinned at the version-grounding gate):**

- **Backend (Python 3.12, uv workspace):** FastAPI 0.140.13, uvicorn 0.51.0, httpx 0.28.1, prometheus-client 0.26.0, prometheus-fastapi-instrumentator 8.1.0, pydantic 2.13.4, pydantic-settings 2.14.2, polars 1.43.1 (NO pandas), typer 0.27.0, ruff 0.16.0, pytest 9.1.1.
- **ML / encoders / eval:** torch 2.13.0, transformers 5.14.1, open-clip-torch 3.3.0, FlagEmbedding 1.4.0, torch-geometric 2.8.0.post1, onnxruntime-gpu/onnxruntime 1.28.0, faiss-cpu 1.14.3 (alt ANN adapter), qdrant-client 1.18.0, ranx 0.3.21, pytrec-eval 0.5 (alt), safetensors 0.8.0.
- **MLOps / data / infra:** psycopg 3.3.4, sqlalchemy 2.0.51, mlflow 3.14.0, dvc 3.67.1, s3fs 2026.7.0, minio client 7.2.20, boto3 1.43.58, kfp 2.17.0, kubeflow-katib 0.19.0, kserve 0.19.0.
- **Platform / k8s:** k3s v1.36.2+k3s1, helm v4.2.3, Qdrant server v1.18.3, MinIO RELEASE.2025-09-07, Postgres 17.10-alpine, Prometheus v3.13.1, Grafana 13.1.1, KServe controller v0.19.0, Katib controller :latest (v1beta1 sha-tag), MLflow server self-built (FROM python:3.12-slim, mlflow==3.14.0).
- **Frontend (web/):** Vite 8.1.5, React 19.2.8, Tailwind 4.3.3, framer-motion 12.43.0, gsap 3.15.0 (optional motion).

**Deferred (revisit conditions, from spine — NOT v1, not blocking):** KServe-Triton (second GPU/true concurrency); ColBERT multi-vec (if recall plateaus); full enterprise Kubeflow + real cloud k8s + Argo; GNN/fair-cat10 HPO sweep beyond Katib default; FAISS-vs-Qdrant comparison run (FAISS adapter behind same ANNPort); p50 ≤ 120ms stretch (NFR-S2, not declared).

### UX Design Requirements

A partial `bmad-ux` design contract was produced at `_bmad-output/planning-artifacts/ux-designs/ux-amazan-2026-07-29/` with 18 captured design decisions in the memlog. Key UX-DRs for implementation:

**Visual Foundation:**
- Canvas `#08090a`, surface `#121212`, accent `#7c3aed` (violet-600), border `#1e1e1e`
- Typography: Inter Variable (display/body) + system-ui (UI chrome) + JetBrains Mono (signal chip values)
- shadcn/ui components on Tailwind 4.3 — each component ships as an owned file

**Product Grid:**
- Explanation-forward cards with 3 always-visible signal chips: Category match (blue `#6366f1`), Budget fit (green `#22c55e`), Certification (amber `#f59e0b`)
- Responsive: 3-col >1024px, 2-col 768-1024px, 1-col <768px; CSS grid `auto-fill, minmax(280px,1fr)`, gap 16px
- Card: 14px radius, 1px `#1e1e1e` border, image 16:9 top section
- Chip click → inline explanation panel slides open below card with color-matched accent bar

**Search Entry:**
- Unified bar (text + image upload via paste/drop/upload button) — no mode switch
- Accepts text descriptions and photos; placeholder: "Describe what you're looking for"

**Constellation (CAP-5):**
- 2D Canvas animation (no Three.js), 4 product-category clusters orbiting centroids
- Full-viewport hero, search bar always visible; on query → matched cluster brightens → reorganizes into matrix → slides down revealing grid
- Hard handoff to grid (never explorable graph); `prefers-reduced-motion` fallback to static hero card

**Voice & Tone:**
- Minimal, precise, ML-credible. No e-commerce language ("shop now", "add to cart")
- Deadpan errors ("Couldn't reach the search engine" not "Oops")
- CTA: "Describe what you're looking for"

**State:**
- Constellation never stops; searching = cluster→matrix transition (no spinner); empty = constellation returns + message; error = inline Alert + constellation keeps running

These UX-DRs are consumed by Epic 4 (Search Web UI) and Epic 5 (The Ride). A Google Stitch producer prompt exists at the UX workspace for later design refinement when frontend work begins.

### FR Coverage Map

| FR ID | Description | Epic |
|-------|-------------|------|
| **Infrastructure & Observability** | | **Epic 1: Infra Foundation** |
| AD-6, AD-8, AD-9, AD-14, AD-15 | k3s, KFP subset, KServe, runbook, Prometheus/Grafana | Epic 1 |
| AD-11 | MLflow tracking + registry | Epic 1 |
| AD-12 | MinIO buckets + artifact layout | Epic 1 |
| NFR-E1, NFR-E2| GPU fit, single-machine deployment | Epic 1 |
| **CAP-6 — Preprocessing** | | **Epic 2: Offline Data Pipeline** |
| FR-P1 | Category labeling (McAuley merge → named taxonomy) | Epic 2 |
| FR-P2 | Feature columns normalization (price, stars, reviews, etc.) | Epic 2 |
| FR-P3 | Bought-together edges + ground-truth split | Epic 2 |
| FR-P4 | imgUrl reachability probe | Epic 2 |
| **CAP-1, CAP-2, CAP-3, CAP-4 API** | | **Epic 3: Search & Explain API** |
| FR-1.1 | Text query → encode → retrieve best match | Epic 3 |
| FR-1.2 | Image query → encode → retrieve best match | Epic 3 |
| FR-1.3 | Find-exact, confidence-gated (top-1 vs shortlist) | Epic 3 |
| FR-2.1 | Named similarity axes (Visual, Textual, Bought-together) | Epic 3 |
| FR-2.2 | Default similarity axis | Epic 3 |
| FR-2.3 | Recursive find-similar, grid-only | Epic 3 |
| FR-2.4 | Category-scoped similar candidates | Epic 3 |
| FR-3.1 | On-click explanation endpoint | Epic 3 |
| FR-3.2 | Axis-aware rationale data | Epic 3 |
| FR-3.3 | Human-legible explanation formatter | Epic 3 |
| FR-4.1 | Category facet (API) | Epic 3 |
| FR-4.2 | Price filter (API) | Epic 3 |
| FR-4.3 | Quality/signal filters (API) | Epic 3 |
| FR-4.4 | Sort by score/price/reviews/popularity (API) | Epic 3 |
| **CAP-4 display, CAP-1/2/3 frontend** | | **Epic 4: Search Web UI** |
| FR-4.1 | Category facet (frontend: filter pill + Command palette) | Epic 4 |
| FR-4.2 | Price filter (frontend: range widget) | Epic 4 |
| FR-4.3 | Quality filters (frontend: min-stars/best-seller toggles) | Epic 4 |
| FR-4.5 | Visual signal chips (frontend: always-visible pills) | Epic 4 |
| FR-1.1/1.2/1.3 | Search bar + results display (frontend) | Epic 4 |
| FR-2.1/2.2/2.3/2.4 | Similarity axis switcher + similar results (frontend) | Epic 4 |
| FR-3.1/3.2/3.3 | Explanation panel (frontend: inline slide-out) | Epic 4 |
| **CAP-5** | | **Epic 5: The Ride** |
| FR-5.1 | Bounded architecture ride (constellation vignette) | Epic 5 |
| FR-5.2 | Hard handoff to live search grid | Epic 5 |

## Epic List

### Epic 1: Infra Foundation

**Goal:** Establish the working k3s cluster with all backing services (MinIO, Postgres, Qdrant, MLflow) so that pipeline artifacts have a place to live, the vector index has a server to target, and experiment tracking is available from day one. All hardware-bound setup steps are delivered as copy-pasteable runbook commands per AD-14.

**FRs covered:** AD-6, AD-8, AD-9, AD-11, AD-12, AD-14, AD-15; NFR-E1, NFR-E2

**Dependencies:** None — this is the first epic. The user executes runbook commands on their laptop; the agent provides the ordered procedure and resumes on confirmation.

**Deliverable:** Running k3s cluster with MinIO, Postgres, Qdrant, MLflow; `.env` configured; DVC remote pointing at `s3://amazan-data/`; master runbook exported to `deploy/runbook.md`

---

#### Story 1.1: Project Scaffolding & Shared Config

As a developer, I want the project workspace initialized with all dependencies and shared configuration, so that every subsequent story has a consistent, reproducible foundation to build on.

**Acceptance Criteria:**

**Given** an empty project root at `c:\Users\panav\proj\amazan`
**When** the project scaffolding is initialized
**Then** the following structure exists:

```
amazan/
  pyproject.toml          # uv workspace root with [tool.uv.workspace] members = ["core", "offline", "api"]
  uv.lock
  core/
    __init__.py
    pyproject.toml        # depends on no workspace sibling
    config/
      __init__.py
      shared.yaml         # dims, ASIN key, vector names, HNSW params, deployment.tier, Qdrant payload schema
      schema.py           # ONE pydantic BaseSettings model (SharedConfig) importing shared.yaml + .env
      .env.example        # annotated template: MINIO_ROOT_USER, QDRANT_URL, HF_TOKEN, etc.
    ports/
      __init__.py
      ann.py              # ANNPort protocol/ABC
      encoder.py          # EncoderPort protocol/ABC
      reranker.py         # RerankerPort protocol/ABC
  offline/
    __init__.py
    pyproject.toml        # depends on core
    stages/               # one module per pipeline stage
    pipeline.yaml         # KFP DAG definition
  api/
    __init__.py
    pyproject.toml        # depends on core
    main.py               # FastAPI app entry point
    routers/
  charts/                 # Helm charts (pre-populated with skeleton values.yaml per service)
  deploy/                 # Dockerfiles + KServe InferenceService YAMLs
  web/                    # Vite + React SPA (scaffolded later in Epic 4)
```

**And** `uv sync` succeeds from the workspace root (all dependencies from the pinned version list resolve, no conflicts)
**And** `pydantic-settings` loads `shared.yaml` and falls back to `.env` for secrets (never YAML for secrets per AD-4)
**And** the `deployment.tier` field in shared.yaml accepts exactly `["k3s-gpu", "hf-spaces-cpu"]` and defaults to `k3s-gpu`
**And** `ruff check . --quiet` passes on all scaffolded files

---

#### Story 1.2: k3s Cluster Setup (Runbook-led)

As a developer, I want a working k3s cluster installed on the laptop with GPU support, so that Helm-deployed services and model-serving pods have a Kubernetes target. The agent provides the ordered commands; the user runs them and reports back (AD-14).

**Runbook commands (copy-pasteable, one at a time):**

```bash
# Step 1: Install k3s (curl → sh, standard single-node)
curl -sfL https://get.k3s.io | sh -
# Success signal: kubectl get nodes → single node in Ready state
kubectl get nodes

# Step 2: Verify k3s is healthy
kubectl get pods -A
# Expect: all pods Running/Completed (coredns, local-storage-provisioner, metrics-server, traefik)

# Step 3: Install Helm CLI (if not already present)
curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
# Success signal: helm version shows v4.2.3+

# Step 4: Label node for GPU workloads (required for NVIDIA device plugin)
kubectl label node $(hostname | tr '[:upper:]' '[:lower:]') nvidia.com/gpu=true --overwrite

# Step 5: Install NVIDIA device plugin (daemonset)
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin
helm repo update
helm install nvidia-device-plugin nvdp/nvidia-device-plugin \
  --namespace kube-system \
  --set runtimeClassName=nvidia
# Success signal: kubectl -n kube-system get pods -l app.kubernetes.io/name=nvidia-device-plugin → Running
kubectl -n kube-system get pods -l app.kubernetes.io/name=nvidia-device-plugin

# Step 6: Verify GPU is visible to k8s
kubectl describe node $(hostname | tr '[:upper:]' '[:lower:]') | grep nvidia.com/gpu
# Expect: nvidia.com/gpu: 1
```

**Acceptance Criteria:**

**Given** a Windows laptop with NVIDIA RTX 4050 + WSL2 or direct Linux environment
**When** the runbook commands above are executed sequentially
**Then** `kubectl get nodes` reports a single node in `Ready` state
**And** `kubectl describe node` shows `nvidia.com/gpu: 1` as allocatable resource
**And** `helm version` reports v4.2.3+
**And** the NVIDIA device plugin pod is `Running`
**And** `kubectl get pods -A` shows all system pods healthy (no CrashLoopBackOff)

> **Report-back signal:** user runs `kubectl get nodes && kubectl describe node | grep nvidia.com/gpu` and shares output; agent resumes.

---

#### Story 1.3: Core Services — MinIO, Postgres, Qdrant

As a developer, I want MinIO (S3-compatible storage), Postgres (MLflow backend), and Qdrant (vector ANN) deployed on the k3s cluster via Helm, so that pipeline stages have storage targets and the index build has a Qdrant server to connect to.

**Runbook commands (one service at a time):**

```bash
# ── MinIO ──────────────────────────────────────────────────
helm repo add minio https://charts.min.io/
helm repo update
helm install minio minio/minio \
  --namespace amazan-infra --create-namespace \
  --set persistence.size=20Gi \
  --set resources.requests.memory=2Gi \
  --set resources.requests.cpu=500m \
  --set rootUser=minioadmin,rootPassword=$(openssl rand -base64 32)
# Success signal:
kubectl -n amazan-infra wait --for=condition=available deployment/minio --timeout=120s
kubectl -n amazan-infra get pods -l app=minio
# Port-forward to verify:
kubectl -n amazan-infra port-forward svc/minio 9000:9000 &
# Open http://localhost:9000 in browser → MinIO console loads

# ── Postgres ───────────────────────────────────────────────
helm install postgres oci://registry-1.docker.io/bitnamicharts/postgresql \
  --namespace amazan-infra \
  --set auth.database=mlflow \
  --set auth.username=mlflow \
  --set auth.password=$(openssl rand -base64 24) \
  --set persistence.size=10Gi \
  --set primary.resources.requests.memory=1Gi
# Success signal:
kubectl -n amazan-infra wait --for=condition=ready pod -l app.kubernetes.io/name=postgresql --timeout=120s
kubectl -n amazan-infra exec deployment/postgresql -- psql -U mlflow -d mlflow -c '\l'
# Expect: mlflow database listed

# ── Qdrant ──────────────────────────────────────────────────
helm repo add qdrant https://qdrant.github.io/qdrant-helm
helm repo update
helm install qdrant qdrant/qdrant \
  --namespace amazan-infra \
  --set resources.requests.memory=4Gi \
  --set persistence.size=10Gi
# Success signal:
kubectl -n amazan-infra wait --for=condition=available deployment/qdrant --timeout=120s
kubectl -n amazan-infra port-forward svc/qdrant 6333:6333 &
curl http://localhost:6333/collections
# Expect: {"result":{"collections":[]}} — Qdrant is alive
```

**Acceptance Criteria:**

**Given** a running k3s cluster (from Story 1.2)
**When** the commands above are executed sequentially for each service
**Then** `kubectl -n amazan-infra get pods` shows `minio-*`, `postgresql-*`, `qdrant-*` all `Running`
**And** MinIO is reachable at port 9000 (S3 API responds)
**And** Postgres is reachable and `mlflow` database exists
**And** Qdrant REST API responds at port 6333 (`GET /collections` returns empty list)

---

#### Story 1.4: MLflow Tracking Server + DVC Remote Config

As a developer, I want MLflow deployed (Postgres-backed, MinIO artifact store) and DVC configured with MinIO as the remote, so that pipeline runs are tracked and data artifacts are versioned.

**Runbook commands:**

```bash
# ── MLflow Server ──────────────────────────────────────────
# Extract Postgres credentials from the Helm-installed secret
kubectl -n amazan-infra get secret postgresql -o jsonpath='{.data.password}' | base64 -d
# Build and deploy MLflow server via Helm chart or direct deployment
# (Self-built image: FROM python:3.12-slim, pip install mlflow==3.14.0 psycopg2-binary boto3)
kubectl -n amazan-infra apply -f deploy/mlflow-deployment.yaml    # provided by agent
kubectl -n amazan-infra apply -f deploy/mlflow-service.yaml
# Success signal:
kubectl -n amazan-infra wait --for=condition=available deployment/mlflow --timeout=120s
kubectl -n amazan-infra port-forward svc/mlflow 5000:5000 &
curl http://localhost:5000/api/2.0/mlflow/experiments/list
# Expect: {"experiments":[{"experiment_id":"0","name":"Default","lifecycle_stage":"active"}]}

# ── MinIO Buckets ──────────────────────────────────────────
# Install mc (MinIO client)
curl -sL https://dl.min.io/client/mc/release/linux-amd64/mc -o /usr/local/bin/mc
chmod +x /usr/local/bin/mc
# Configure alias from k8s secret
MINIO_POD=$(kubectl -n amazan-infra get pod -l app=minio -o jsonpath='{.items[0].metadata.name}')
kubectl -n amazan-infra exec $MINIO_POD -- env | grep MINIO_ROOT
# Create buckets
mc alias set amazan http://localhost:9000 minioadmin <password>
mc mb amazan/amazan-data
mc mb amazan/amazan-artifacts
mc mb amazan/amazan-mlflow
# Success signal:
mc ls amazan/
# Expect: amazan-artifacts/  amazan-data/  amazan-mlflow/

# ── DVC Remote ──────────────────────────────────────────────
cd /path/to/amazan  # workspace root
uv run dvc init
uv run dvc remote add -d minio s3://amazan-data
uv run dvc remote modify minio endpointurl http://localhost:9000
uv run dvc remote modify minio access_key_id minioadmin
# access_key_secret is read from .env at runtime, NOT stored in DVC config
# Success signal:
uv run dvc remote list
# Expect: minio	s3://amazan-data
```

> **Note on secrets:** MinIO credentials extracted from k8s at setup time are written into `.env` (Story 1.5), NOT hardcoded in `dvc config`. The `dvc remote modify` access_key_id above is for initial setup verification; the final config uses env-var-based auth via `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` in `.env`.

**Acceptance Criteria:**

**Given** a running k3s cluster with MinIO and Postgres (from Story 1.3)
**When** MLflow is deployed and DVC is configured
**Then** `curl localhost:5000/api/2.0/mlflow/experiments/list` returns the Default experiment
**And** `mc ls amazan/` shows three buckets: `amazan-data`, `amazan-artifacts`, `amazan-mlflow`
**And** `dvc remote list` shows `minio` as the default remote pointing to `s3://amazan-data`
**And** the `.env` file has `MLFLOW_TRACKING_URI=http://localhost:5000` plus MinIO credentials

---

#### Story 1.5: Secrets Management & .env Configuration

As a developer, I want all secrets gathered into a single `.env` file (gitignored, never committed) and the `.env.example` template completed with annotations, so that every service and pipeline stage authenticates correctly without secrets leaking into source control.

**Acceptance Criteria:**

**Given** the workspace scaffolded (Story 1.1) and MinIO/Postgres/Qdrant deployed (Stories 1.2-1.4)
**When** the `.env` file is populated from the `.env.example` template
**Then** the following variables exist with real values (not placeholders):

```env
# MinIO (from Story 1.3 Helm install output)
MINIO_ROOT_USER=minioadmin
MINIO_ROOT_PASSWORD=<from-helm-output>
MINIO_ENDPOINT=http://localhost:9000
AWS_ACCESS_KEY_ID=minioadmin
AWS_SECRET_ACCESS_KEY=<from-helm-output>

# Postgres / MLflow (from Story 1.3 Helm output)
PG_HOST=postgresql.amazan-infra.svc.cluster.local
PG_PORT=5432
PG_DATABASE=mlflow
PG_USER=mlflow
PG_PASSWORD=<from-helm-output>
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_S3_ENDPOINT_URL=http://minio.amazan-infra.svc.cluster.local:9000

# Qdrant (from Story 1.3)
QDRANT_URL=http://localhost:6333

# HuggingFace (user-provided token for model download)
HF_TOKEN=<user-provided>

# Deployment tier (defaults to k3s-gpu)
DEPLOYMENT_TIER=k3s-gpu
```

**And** `.gitignore` contains `.env` (it is NEVER committed)
**And** `.env.example` is updated to match the final variable list with comments for each field
**And** a verification script (`uv run python core/config/verify_env.py`) checks reachability of each service and reports OK/FAIL per endpoint

---

#### Story 1.6: Platform Services — KFP, KServe, Prometheus/Grafana

As a developer, I want the Kubeflow Pipelines control plane, KServe model-serving controller, and Prometheus/Grafana observability stack deployed on k3s, so that the offline DAG can run as a KFP pipeline and the hot path has latency/VRAM monitoring.

**Runbook commands:**

```bash
# ── KFP (Kubeflow Pipelines — standalone, no full Kubeflow) ─────
# Deploy KFP v2 standalone (MinIO-backed, already have MinIO)
kubectl apply -k "github.com/kubeflow/pipelines//manifests/kustomize/cluster-scoped-resources?ref=2.17.0"
kubectl wait --for=condition=established crd --all --timeout=60s
kubectl apply -k "github.com/kubeflow/pipelines//manifests/kustomize/env/platform-agnostic-pns?ref=2.17.0"
# Success signal:
kubectl -n kubeflow wait --for=condition=available deployment/ml-pipeline --timeout=180s
kubectl -n kubeflow port-forward svc/ml-pipeline-ui 8080:80 &
# Open http://localhost:8080 → KFP dashboard loads

# ── KServe (RAW deployment, no Knative) ──────────────────────────
helm repo add kserve https://kserve.github.io/helm-charts
helm repo update
helm install kserve kserve/kserve \
  --namespace kserve --create-namespace \
  --set kserve.controller.deploymentMode=RAW_DEPLOYMENT \
  --set kserve.modelagent.enabled=false
# Success signal:
kubectl -n kserve wait --for=condition=available deployment/kserve-controller-manager --timeout=120s

# ── Prometheus + Grafana ──────────────────────────────────────────
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update
helm install prometheus prometheus-community/kube-prometheus-stack \
  --namespace monitoring --create-namespace \
  --set grafana.adminPassword=admin \
  --set prometheus.prometheusSpec.resources.requests.memory=1Gi
# Success signal:
kubectl -n monitoring wait --for=condition=available deployment/prometheus-grafana --timeout=120s
kubectl -n monitoring port-forward svc/prometheus-grafana 3000:80 &
# Open http://localhost:3000 (admin/admin) → Grafana loads
```

**Acceptance Criteria:**

**Given** a running k3s cluster with MinIO and Postgres (Stories 1.2-1.4)
**When** the commands are executed sequentially
**Then** KFP UI is accessible at port 8080
**And** KServe controller is running (`kubectl -n kserve get pods` shows `kserve-controller-manager-* Running`)
**And** Prometheus is scraping the cluster (`kubectl -n monitoring get pods` shows prometheus and grafana pods Running)
**And** Grafana dashboards can be imported for p95 latency and RAM/VRAM peak (AD-15)

---

#### Story 1.7: HF Spaces Tier 1 Config & Master Runbook

As a developer, I want the CPU-only deployment configuration for HF Spaces (Tier 1) prepared alongside a compiled master runbook that ties all Epic 1 stories together into one ordered document.

**Acceptance Criteria:**

**Given** the workspace root and all Epic 1 outputs
**When** the HF Spaces config is prepared
**Then** `deploy/hf-spaces/` contains:
- `Dockerfile` (FROM python:3.12-slim, pip install torch --index-url https://download.pytorch.org/whl/cpu, plus all CPU-only deps)
- `requirements.txt` (CPU-only: torch cpu build, onnxruntime not onnxruntime-gpu, qdrant-client, etc.)
- `qdrant-export.sh` (script to export Qdrant snapshot → baked-in for EMBEDDED read-only mode)
- `README.md` with deploy steps for HF Spaces UI (point at GitHub repo, set env vars)

**And** `deploy/runbook.md` is compiled from all Epic 1 stories in order:
1. Story 1.1 → Scaffold project (done by agent)
2. Story 1.2 → Install k3s and verify GPU
3. Story 1.3 → Deploy MinIO, Postgres, Qdrant via Helm
4. Story 1.4 → Deploy MLflow, create buckets, init DVC
5. Story 1.5 → Configure `.env` and verify connectivity
6. Story 1.6 → Deploy KFP, KServe, Prometheus/Grafana (parallel-safe)
7. Story 1.7 → (this story — HF Spaces prep, not user-run)

**And** each step in `deploy/runbook.md` includes: the exact command, what it does, the success signal to watch for, and the report-back command the user runs to confirm

---

### Epic 2: Offline Data Pipeline

**Goal:** Prepare the 1.36M-product corpus for search — resolve taxonomy, normalize features, build bought-together graph, validate image URLs, generate text/image/graph embeddings, train the GNN, build Qdrant index, and evaluate per-stage uplift. Delivers processed artifacts + indexes in MinIO for consumption by the search API.

**FRs covered:** FR-P1, FR-P2, FR-P3, FR-P4

**Dependencies:** Epic 1 — needs MinIO running (S3 bucket), Qdrant running (index target), MLflow running (tracking), `.env` configured (credentials), DVC remote configured
**Deliverable:** Processed artifacts + Qdrant index in MinIO; DVC-versioned datasets; per-stage eval numbers logged to MLflow

---

#### Story 2.1: Category Taxonomy Pipeline

As a developer running the offline pipeline, I want to resolve opaque `category_id` values to a named hierarchical taxonomy, so that the search API can surface human-readable category names and filter options.

**Acceptance Criteria:**

**Given** the raw parquet corpus containing products with `category_id` column (231 distinct values)
**When** the category labeling pipeline executes
**Then** it produces a category taxonomy mapping table with columns: `category_id`, `category_name`, `parent_id`, `hierarchy_path`, `depth`

**And** all 231 category IDs resolve to named entries (zero nulls in `category_name`)
**And** the hierarchy forms a valid tree (no orphan children, single root)
**And** the output is written as parquet to `s3://amazan-data/taxonomy/category_labels.parquet` with a DVC stage tracking the artifact
**And** a summary is logged: "231 categories resolved, X levels deep, Y orphan children detected (if any)"

---

#### Story 2.2: Feature Normalization Pipeline

As a developer, I want `price`, `stars`, `reviews`, `isBestSeller`, and `boughtInLastMonth` fields normalized to consistent types, so that the search API and filters operate on clean, typed data without surprises.

**Acceptance Criteria:**

**Given** the raw parquet corpus with raw price/star/review columns
**When** the feature normalization pipeline executes
**Then** it produces a cleaned features parquet at `s3://amazan-data/features/features.parquet` containing:

| Column | Type | Rules |
|--------|------|-------|
| `asin` | string | Primary key, non-null, unique |
| `price_normalized` | float32 | `coalesce(price, listPrice * 0.85)`; NULL if both missing (<1% of rows) |
| `stars` | float32 | Clamped to [0.0, 5.0]; out-of-range logged |
| `reviews` | int32 | Non-negative; negatives coalesced to 0 |
| `isBestSeller` | boolean | True/false from raw bestseller flag |
| `boughtInLastMonth` | int32 | NULLs coalesced to 0 |

**And** rows with ambiguous price data (both `price` and `listPrice` missing or non-positive) are counted in a quality log rather than silently dropped
**And** schema metadata is written alongside the parquet for downstream consumption

---

#### Story 2.3: Bought-Together Edges & Eval Split

As a developer, I want a per-category bought-together edge list from the McAuley merge, so that the GNN can learn product co-purchase patterns and the evaluation pipeline has held-out ground truth.

**Acceptance Criteria:**

**Given** the cleaned features parquet and the McAuley merge data with `also_bought` lists
**When** the bought-together pipeline executes
**Then** it produces:

- Edge parquet at `s3://amazan-data/graph/bought-together-edges.parquet`: columns `asin_a`, `asin_b`, `category_id`, with both ASINs existing in the corpus
- Per-category random 80/20 train/test split stored alongside the edge list

**And** multiple edges referencing the same ASIN pair are deduplicated
**And** edge count per category is logged (min/mean/max)
**And** the eval split is stratified — each category's held-out slice preserves its edge distribution

---

#### Story 2.4: Image URL Probe & Embedding Generation

As a developer, I want text and image embeddings computed for the full corpus, so that the Qdrant index enables multi-modal search (text + image queries).

**Acceptance Criteria:**

**Given** the cleaned features parquet and raw image URLs in the `imgUrl` column
**When** the embedding pipeline executes
**Then** it produces:

- Text embeddings (BGE-M3, 1024-d fp16) from concatenated title + description → `s3://amazan-artifacts/embeddings/text.parquet` with `asin` + `embedding` columns
- Image embeddings (CLIP ViT-B/16, 512-d fp16) for reachable images → `s3://amazan-artifacts/embeddings/image.parquet` with `asin` + `embedding` columns

**And** each image URL is probed via HEAD request (timeout 10s); unreachable URLs are logged with ASIN and HTTP status
**And** no loose image files are stored on disk — image bytes are stream-decoded to tensor and discarded (per NFR-D1)
**And** unreachable-image rows get a null embedding in the image parquet (for graceful degradation in search)
**And** a summary log reports: total products, text embedding dims, image embedding dims, reachable image count, dead URL count, throughput (rows/sec)

---

#### Story 2.5: GNN Training Pipeline

As a developer, I want a heterogeneous GraphSAGE model trained on the bought-together graph (per-category slices), so that product node embeddings capture co-purchase proximity and the Bought-together similarity axis (FR-2.1) produces coherent results.

**Acceptance Criteria:**

**Given** the bought-together edge split (Story 2.3) and cleaned features (Story 2.2)
**When** the GNN training pipeline executes for each demo-relevant category slice
**Then** it trains a heterogeneous GraphSAGE model (PyG, 2-3 layers, NeighborLoader mini-batch, 64-d output) on each category's 80% train split

**And** per-category training metrics are logged to MLflow:
- Training loss (final + per-epoch)
- Validation recall@10 on the held-out 20% test edges
- Training time (minutes)
- Peak VRAM usage

**And** full-corpus inference produces `s3://amazan-artifacts/embeddings/graph.parquet` with columns `asin` + `embedding` (64-d fp16) for all ~1.36M products
**And** the model state_dict is saved to `s3://amazan-artifacts/models/gnn-product-encoder/model.pt`
**And** the model is registered in MLflow Model Registry as `amazan/gnn-product-encoder` (aliased "production")
**And** training is feasible within NFR-C5 (≤ 2 hr / slice, per-category mini-batch not full-corpus batch)

---

#### Story 2.6: Index Build & Pipeline Wiring

As a developer, I want a Qdrant index built with all three vectors (text, image, graph) and the full pipeline orchestrated as a KFP DAG, so that the search API can query production indexes and the pipeline is reproducible.

**Acceptance Criteria:**

**Given** all embedding parquets (text, image, graph from Stories 2.4-2.5), taxonomy (Story 2.1), and features (Story 2.2) in MinIO
**When** the index build stage executes
**Then** it creates a Qdrant collection named `amazan-products` with:

| Vector name | Dims | Dtype | Source |
|-------------|------|-------|--------|
| `text_dense` | 1024 | fp16 | BGE-M3 |
| `image` | 512 | fp16 | CLIP ViT-B/16 |
| `graph` | 64 | fp16 | GNN (from Story 2.5) |

**And** each point has ASIN as string ID and a payload containing: `category_id`, `category_name`, `price_normalized`, `stars`, `reviews`, `isBestSeller`, `boughtInLastMonth`
**And** HNSW index is built with configurable M (default 16) and ef_construction (default 200)
**And** the KFP DAG is wired as a pipeline with stages: `load_raw → category_labels → normalize_features → bought_together_edges → probe_urls → embed_text → embed_images → train_gnn → embed_graph → build_index`
**And** the pipeline is executable via DVC (`dvc repro`) and/or KFP (`kfp run submit`)
**And** the index build logs total points indexed, indexing throughput (points/sec), total index size (GB), and per-vector stats

---

#### Story 2.7: Evaluation Pipeline (ranx + MLflow)

As a developer, I want a reproducible evaluation stage that measures per-stage retrieval quality on the held-out bought-together slice, so that the documented uplift story (SM-1, SM-2) is backed by numbers rather than claims.

**Acceptance Criteria:**

**Given** the held-out eval split (from Story 2.3) and the built Qdrant index (Story 2.6)
**When** the evaluation pipeline executes
**Then** it computes the following metrics using `ranx` over the held-out bought-together slice:

| Stage | nDCG@10 | recall@10 | MRR@10 |
|-------|----------|-----------|--------|
| BM25 baseline (TfidfVectorizer over titles) | | | |
| Dense (BGE-M3 text_dense vector, Qdrant ANN) | | | |
| Dense + rerank (BGE-Reranker-v2-M3 on top-50) | | | |
| Dense + GNN + rerank (graph vector + text fusion) | | | |

**And** each metric is logged to MLflow as a nested run under the eval experiment, with stage name as tag
**And** the per-stage uplift (Δ between rows) is computed and written as a summary table to `s3://amazan-artifacts/eval/uplift_table.parquet`
**And** `pytrec_eval` output is generated alongside ranx as a cross-check (AD-13 allows either)
**And** a human-readable report (`eval_report.md`) is written to `s3://amazan-artifacts/eval/` summarizing the numbers

---

### Epic 3: Search & Explain API

**Goal:** Build the full API surface — text query, image query, similarity axes, explanation endpoint, filter/sort — behind the hexagonal online architecture. Usable via curl or any HTTP client.

**FRs covered:** FR-1.1, FR-1.2, FR-1.3, FR-2.1, FR-2.2, FR-2.3, FR-2.4, FR-3.1, FR-3.2, FR-3.3, FR-4.1, FR-4.2, FR-4.3, FR-4.4

**Dependencies:** Epic 2 — needs built Qdrant index, processed features parquet, taxonomy in MinIO, and GPU VRAM available for encoders
**Deliverable:** FastAPI server serving search/similar/explain/filter with all adapters; p95 ≤ 300ms on k3s GPU

---

#### Story 3.1: Port Adapters — Shared Config Wiring

As a developer, I want the three hexagonal ports (ANNPort, EncoderPort, RerankerPort) wired into the FastAPI app via `deployment.tier`-switched dependency injection, so that the API loads the right adapters (GPU vs CPU) without code changes.

**Acceptance Criteria:**

**Given** the SharedConfig pydantic model from `core/config/schema.py`
**When** the FastAPI app starts
**Then** it reads `deployment.tier` from shared.yaml (or .env override) to select adapters

**And** for `tier = "k3s-gpu"`:
- ANNPort → QdrantClient(host=QDRANT_URL, prefer_grpc=True)
- EncoderPort → BGE-M3 (GPU fp16) + CLIP ViT-B/16 (GPU fp16)
- RerankerPort → BGE-Reranker-v2-M3 (GPU fp16, top-50)

**And** for `tier = "hf-spaces-cpu"`:
- ANNPort → QdrantClient(location=":memory:", prefer_grpc=False) — embedded mode
- EncoderPort → BGE-M3 (CPU fp32) + CLIP ViT-B/16 (CPU fp32)
- RerankerPort → BGE-Reranker-v2-M3 (CPU fp32, top-20)

**And** swapping the tier requires only changing `shared.yaml` (no code changes, no new deploy)
**And** `ruff check . --quiet` passes on all port/adapter files

---

#### Story 3.2: ANNPort — Qdrant Adapter

As a developer, I want a Qdrant-backed ANN adapter implementing the ANNPort protocol, so that similarity search queries against the production Qdrant index are exposed through the port interface.

**Acceptance Criteria:**

**Given** the ANNPort protocol/ABC from `core/ports/ann.py`
**When** the Qdrant adapter is implemented
**Then** it implements: `search(vector, top_k, filter, params) -> list[ScoredCandidate]`

**And** the adapter supports two modes configured by `deployment.tier`:
- **k3s-gpu (server):** `QdrantClient(url=QDRANT_URL)` — remote gRPC to k3s service
- **hf-spaces-cpu (embedded):** `QdrantClient(location=":memory:")` — local, index pre-loaded

**And** `search()` accepts optional filter dict mapping payload fields (`category_id`, `price_normalized`, `stars`, `isBestSeller`)
**And** it supports multi-vector search: specify which named vector to query against (`text_dense`, `image`, `graph`)
**And** the interface returns: `(asin, score, payload)` tuples with all stored payload fields
**And** error handling covers: connection refused → retry (3×, exponential backoff), collection not found → clear error message, timeout → graceful degradation fallback

---

#### Story 3.3: EncoderPort — BGE-M3 Text Adapter

As a developer, I want a BGE-M3 text encoder implementing the EncoderPort protocol, so that free-text queries are encoded to 1024-d dense vectors (plus optional sparse vectors) for ANN search.

**Acceptance Criteria:**

**Given** the EncoderPort protocol/ABC from `core/ports/encoder.py`
**When** the BGE-M3 text adapter is implemented
**Then** it implements: `encode_text(text: str) -> DenseVector` (1024-d fp16)

**And** GPU mode (`k3s-gpu`): model loaded in fp16, batch size 1 (hot path), latency ~30-80ms per query
**And** CPU mode (`hf-spaces-cpu`): model loaded in fp32, latency honestly documented (expected 2-4× GPU)
**And** input truncation at 512 tokens (model supports 8192 but titles are short)
**And** the adapter is warm-loaded at app startup (no cold-start lag on first query)
**And** model is loaded from HF cached weights (stored at `~/.cache/huggingface/`, downloaded on first run)
**And** Modelscope/FlagEmbedding is used as the loading mechanism (per tech stack, FlagEmbedding 1.4.0)

---

#### Story 3.4: EncoderPort — CLIP Image Adapter

As a developer, I want a CLIP ViT-B/16 image encoder implementing the EncoderPort protocol, so that uploaded images are encoded to 512-d vectors for image-query search.

**Acceptance Criteria:**

**Given** the EncoderPort protocol/ABC from `core/ports/encoder.py`
**When** the CLIP image adapter is implemented
**Then** it implements: `encode_image(image_bytes: bytes) -> DenseVector` (512-d fp16)

**And** the adapter accepts raw image bytes (JPEG/PNG), decodes to 224×224, normalizes, and runs inference
**And** GPU mode: fp16, latency ~8-15ms per image (measured from bytes→vector)
**And** CPU mode: fp32, latency documented (expected 30-80ms)
**And** the adapter handles: corrupt image bytes → graceful error, oversized images → resize before decode, unsupported format → clear error message
**And** model loaded via `open_clip` (open-clip-torch 3.3.0) with `ViT-B-16` architecture and `dfn2b` checkpoint
**And** model is warm-loaded at app startup alongside the BGE-M3 text adapter, sharing GPU VRAM (combined ~0.6 GB + ~1.1 GB = ~1.7 GB, fits 6 GB with headroom for reranker)

---

#### Story 3.5: RerankerPort — BGE-Reranker-v2-M3 Adapter

As a developer, I want a BGE-Reranker-v2-M3 cross-encoder implementing the RerankerPort protocol, so that top-N ANN candidates are reranked by query-candidate relevance for improved precision.

**Acceptance Criteria:**

**Given** the RerankerPort protocol/ABC from `core/ports/reranker.py`
**When** the reranker adapter is implemented
**Then** it implements: `rerank(query: str, candidates: list[Candidate]) -> list[ScoredCandidate]`

**And** GPU mode: reranks top-50 candidate pairs, latency ~25-60ms, fp16 (stays within p95 ≤ 300ms budget)
**And** CPU mode: reranks top-20 candidate pairs (reduced k to keep latency tolerable), latency honestly documented
**And** the adapter returns scores sorted descending (high = relevant), with the original candidate payload attached
**And** the adapter is warm-loaded at app startup alongside encoders (~278M params, fp16 ~0.55 GB → total GPU VRAM ~2.25 GB for encoder+reranker, well within 6 GB)
**And** FlagEmbedding `AutoModelForRanking` is used as the loading mechanism

---

#### Story 3.6: Search Endpoint — Text Query

As a user of the API, I want a `/api/v1/search` endpoint accepting free-text queries, so that I can find products by describing what I'm looking for.

**Acceptance Criteria:**

**Given** a running FastAPI app with all adapters loaded
**When** I `POST /api/v1/search` with `{"query": "walnut armchair mid-century"}`
**Then** the response contains:
- `found`: the top-1 product (ASIN, title, price, image URL, category)
- `confidence`: a float [0.0, 1.0] — if below the threshold, `found` is replaced by a `shortlist` array of candidates for disambiguation (FR-1.3)
- `similar`: ranked list of top-50 similar products with signal data
- `total`: total candidate count (before rerank)

**And** the query flow is: `free text → BGE-M3 encode → ANN search text_dense vector → rerank top-50 → return response with signal data`

**And** the endpoint accepts optional query parameters: `category_id`, `price_min`, `price_max`, `min_stars`, `isBestSeller` (filters applied before rerank)
**And** the endpoint accepts optional query parameter: `sort` (values: `similarity`, `price_asc`, `price_desc`, `review_count`, `popularity`)
**And** the response is fully typed (pydantic response model), documented with OpenAPI
**And** the endpoint is instrumented with prometheus-fastapi-instrumentator (latency histogram, request count, error rate)

---

#### Story 3.7: Search Endpoint — Image Query

As a user of the API, I want the same `/api/v1/search` endpoint to accept image uploads or image URLs, so that I can find products by showing a photo.

**Acceptance Criteria:**

**Given** a running FastAPI app with CLIP image adapter loaded
**When** I `POST /api/v1/search` with `{"image": "<base64-encoded-image-bytes>"}` or `{"image_url": "https://m.media-amazon.com/images/I/..."}`
**Then** the response has the same structure as text search: `found`, `confidence`, `similar`, `total`

**And** the query flow is: `image bytes → CLIP ViT-B/16 encode → ANN search image vector → rerank top-50 → return`

**And** when `image_url` is provided, the server fetches the URL bytes (timeout 15s), decodes, encodes
**And** when both `query` and `image` are provided, the server prefers `query` (text is primary search mode per UX-DRs)
**And** the endpoint accepts the same filter/sort parameters as text search
**And** image payload size is limited to 10 MB (rejected with 413 if exceeded)
**And** unsupported image formats are rejected with 400 and an informative message

---

#### Story 3.8: Similar Endpoint — Find-Similar with Axis Selection

As a user of the API, I want a `/api/v1/similar/{asin}` endpoint that returns products similar to a given product, with selectable similarity axis, so that I can explore the catalogue from any anchor product.

**Acceptance Criteria:**

**Given** a running FastAPI app with ANNPort and EncoderPort loaded
**When** I `GET /api/v1/similar/{asin}?axis=textual&limit=20`
**Then** the response contains ranked similar products with signal data

**And** the endpoint supports three `axis` values:
- `textual` — ANN search on the `text_dense` vector of the given ASIN
- `visual` — ANN search on the `image` vector of the given ASIN
- `bought-together` — ANN search on the `graph` vector of the given ASIN

**And** the default axis when omitted is `textual` (configurable via shared.yaml per FR-2.2)
**And** results are filtered to the same or adjacent categories by default; a `search_all=true` escape disables it (FR-2.4)
**And** clicking a result makes it the new query anchor — `similar` links in the response provide the recursive navigation URL (FR-2.3)
**And** the same filter/sort params as search are accepted
**And** the response includes the active axis name so the UI can display which ranking is shown

---

#### Story 3.9: Explain Endpoint — Per-Candidate Rationale

As a user of the API, I want a `/api/v1/explain/{asin}` endpoint that returns structured human-legible rationale for why a product was recommended, so that the explanation panel (FR-3.x) has data to render.

**Acceptance Criteria:**

**Given** a running FastAPI app with ANNPort and feature data loaded
**When** I `GET /api/v1/explain/{asin}?anchor_asin=B000XXXX&axis=textual`
**Then** the response contains structured rationale fields:

```json
{
  "asin": "B000XXXX",
  "anchor_asin": "B00YYYYYY",
  "axis": "textual",
  "category_match": {"name": "Home > Furniture > Armchairs", "score": 0.94},
  "signals": {
    "same_brand": true,
    "same_category": true,
    "price_range": {"anchor": 249.99, "candidate": 189.99},
    "budget_fit": {"percent_under": 24},
    "bought_together_frequency": 0.15,
    "visual_similarity": 0.42,
    "rerank_score": 0.87
  },
  "summary": "Same category (Home > Furniture > Armchairs), frequently bought together, similar price range."
}
```

**And** the rationale is axis-aware (FR-3.2): when axis is `visual`, lead with visual similarity score; when axis is `bought-together`, lead with graph linkage
**And** the explanation uses human-legible field names, not raw vector scores (FR-3.3)
**And** missing data (e.g., image not available) produces `null` for that signal field rather than an error
**And** the endpoint is instrumented (latency histogram, request count)

---

#### Story 3.10: Deployment Tier Switching & Verification

As a developer, I want the API to start correctly under both `k3s-gpu` and `hf-spaces-cpu` tiers with observable fallbacks, so that a single codebase deploys to both environments.

**Acceptance Criteria:**

**Given** the deployed FastAPI app on k3s with `deployment.tier = "k3s-gpu"`
**When** all adapters load at startup
**Then** the `/health` endpoint shows per-adapter readiness:
- `ann: "qdrant_server_connected"`, `encoder_text: "loaded_gpu_fp16"`, `encoder_image: "loaded_gpu_fp16"`, `reranker: "loaded_gpu_fp16"`

**And** VRAM usage across all three models is logged at startup and reported on `/metrics` (must be < 6 GB)
**And** when `deployment.tier = "hf-spaces-cpu"`, the same health checks show CPU variants:
- `ann: "qdrant_embedded"`, `encoder_text: "loaded_cpu_fp32"`, etc.

**And** when Qdrant server is unreachable (k3s-gpu mode), the API logs a CRITICAL error and fails fast at startup (no silent degraded mode for Tier 0)
**And** the `/metrics` endpoint exposes: request latency (p50/p95/p99), request count by endpoint, error rate by status code, and per-adapter VRAM usage gauge

**And** p95 latency is verified (measured, not assumed) against NFR-S1: end-to-end text search ≤ 300 ms on k3s GPU

---

### Epic 4: Search Web UI

**Goal:** Build the React SPA frontend — search bar, product grid with signal chips, inline explanation panel, similarity axis switcher, filter controls, and responsive layout.

**FRs covered:** FR-4.1 (frontend), FR-4.2 (frontend), FR-4.3 (frontend), FR-4.4 (frontend), FR-4.5, plus frontend for FR-1.x, FR-2.x, FR-3.x

**Dependencies:** Epic 3 API; Epic 5 for the landing hero (rides in the same SPA, shares router)
**Deliverable:** Deployable SPA (Vite build) — connects to Epic 3 API, full search + discovery experience

---

#### Story 4.1: Frontend Scaffolding & Theme Foundation

As a developer, I want the Vite + React + Tailwind 4.3 project scaffolded with shadcn/ui components and the dark theme tokens applied, so that all subsequent UI stories have a consistent, pre-configured foundation.

**Acceptance Criteria:**

**Given** the `web/` directory at the project root
**When** the scaffolding is initialized
**Then** `uv create vite@latest web --template react-ts` (or equivalent) produces a working SPA skeleton

**And** Tailwind 4.3 is configured with the project color tokens as CSS variables:
```css
:root {
  --canvas: #08090a;
  --surface: #121212;
  --border: #1e1e1e;
  --accent: #7c3aed;
  --accent-hover: #8b5cf6;
  --text-primary: #fafafa;
  --text-secondary: #a1a1aa;
  --signal-blue: #6366f1;
  --signal-green: #22c55e;
  --signal-amber: #f59e0b;
  --destructive: #ef4444;
}
```

**And** shadcn/ui is initialized with the `@shadcn/ui` CLI (Tailwind 4.3 compatible config)
**And** Inter Variable (Google Fonts, wght 100-900) is loaded for headings/body
**And** JetBrains Mono (wght 400-700) is loaded for price/confidence text
**And** system-ui is the fallback font stack for UI chrome
**And** `npm run dev` starts the dev server without errors
**And** the base HTML includes `<meta name="theme-color" content="#08090a">` for address-bar theming

---

#### Story 4.2: API Client Layer

As a developer, I want a typed API client module that wraps all Epic 3 endpoints, so that UI components call `searchProducts()`, `getSimilar()`, `getExplanation()` instead of raw fetch calls.

**Acceptance Criteria:**

**Given** the `web/` SPA scaffold
**When** the API client layer is implemented
**Then** `src/lib/api.ts` exports typed async functions for every endpoint:

```typescript
searchByText(params: SearchParams): Promise<SearchResponse>
searchByImage(file: File): Promise<SearchResponse>
getSimilar(asin: string, axis: SimilarityAxis, params?: FilterParams): Promise<SimilarResponse>
getExplanation(asin: string, anchorAsin: string, axis: SimilarityAxis): Promise<ExplanationResponse>
```

**And** all request/response types are defined as TypeScript interfaces matching the OpenAPI spec
**And** the base URL is configurable via `VITE_API_BASE_URL` env var (defaults to `http://localhost:8000`)
**And** error responses (4xx/5xx) are wrapped in a typed `ApiError` with status code and message
**And** network failures are caught and surfaced as a `NetworkError` type (for the error state UI)

---

#### Story 4.3: Product Card Component

As a user, I want a product card that shows the product image, title, price, and three signal chips, so that I can scan results quickly.

**Acceptance Criteria:**

**Given** a product data object from the API
**When** the ProductCard component renders
**Then** it displays:
- Product image (16:9 aspect ratio, rounded-top 14px, hot-linked from `imgUrl`)
- Title (2-line clamp, Inter 15px `#fafafa`)
- Price (JetBrains Mono, 16px `#a1a1aa`)
- Three signal chips always visible:
  - "Category match" → `#6366f1` blue pill
  - "Budget fit" → `#22c55e` green pill
  - "Certified" → `#f59e0b` amber pill
- "Show more like this" text link (`#a1a1aa`, hover: `#fafafa`)

**And** missing images show a placeholder (product icon on `#1e1e1e` background, no broken image icon)
**And** the card has a `1px #1e1e1e` border, `14px` radius, `#121212` surface
**And** click on the card body navigates to make this product the anchor (recursive find-similar)
**And** click on a signal chip opens the explanation panel (separate handler, Story 4.7)
**And** click on "Show more like this" triggers find-similar on this product's ASIN

---

#### Story 4.4: Product Grid Component

As a user, I want the search results displayed as a responsive CSS grid, so that products are easy to browse and scan.

**Acceptance Criteria:**

**Given** a list of product cards from the search API
**When** the ProductGrid renders
**Then** it uses CSS grid: `grid-template-columns: repeat(auto-fill, minmax(280px, 1fr))`, gap 16px

**And** breakpoints:
- 3 columns on viewport > 1024px
- 2 columns on viewport 768–1024px
- 1 column on viewport < 768px

**And** cards animate in with staggered fade-up (50ms stagger per card, max 300ms total)
**And** a brief shimmer pulse plays on cards as content populates (300ms)
**And** empty state: centered message "No products found" with a subdued icon
**And** loading state: skeleton shimmer cards (same dimensions as real cards, pulsing animation)
**And** error state: inline shadcn Alert (destructive variant) with retry button

---

#### Story 4.5: Search Bar Component

As a user, I want a unified search bar that accepts both text and image input (paste, drag-drop, or upload), so that I can search by either modality without toggling modes.

**Acceptance Criteria:**

**Given** the landing page / results page
**When** the SearchBar renders
**Then** it shows:
- Text input field with placeholder "Describe what you're looking for" (Inter, center-aligned on hero, left-aligned on results)
- Image upload button (icon-only, violet `#7c3aed` accent, tooltip "Upload a photo")
- Submit button / Enter key triggers text search
- The input accepts pasted images (Ctrl+V / Cmd+V)

**And** when an image is dropped/pasted/uploaded:
- The bar pulses with violet glow (processing indicator, CSS animation)
- The image thumbnail appears inline in the input area
- A dismiss button (X) lets the user remove the image before submitting

**And** drag-drop zone: the entire bar area accepts `dragover` (shows dashed violet border) and `drop` events
**And** file picker accepts: `.jpg`, `.jpeg`, `.png`, `.webp` (max 10 MB)

---

#### Story 4.6: Results Page — Grid + State Handling

As a user, I want a full results page that fetches from the search API, shows loading/empty/error states, and handles the full query flow.

**Acceptance Criteria:**

**Given** the search bar and product grid
**When** a query is submitted (text or image)
**Then** the results page transitions from hero to grid view

**And** loading state: shimmer skeleton cards (8 cards, same dimensions as real cards) pulse for 300ms
**And** empty state: centered message "Nothing quite matches that. Try a different description or drop a photo." with a subdued icon
**And** error state: inline shadcn Alert (destructive variant) "Couldn't reach the search engine" with a "Retry" button
**And** the result count is displayed: "142 results" next to the facet pill
**And** pagination / infinite scroll: "Load more" button at grid bottom (loads next page of results)
**And** the URL updates with query params so the page is shareable (`?q=walnut+armchair` or `?img=<base64>`)
**And** the constellation hero (when present) has already transitioned away — the grid IS the results view

---

#### Story 4.7: Signal Chip + Explanation Panel

As a user, I want to click any signal chip on a product card and see an inline panel explaining that signal, so that I understand why a product was recommended.

**Acceptance Criteria:**

**Given** a product card with signal chips
**When** I click a signal chip (e.g., "Category match")
**Then** an inline explanation panel slides open below the card (200ms ease-out animation)

**And** the panel shows:
- Color-matched left accent bar (blue for category, green for budget, amber for certification)
- Specific signal value: "Category match: 94% — Home > Furniture > Armchairs"
- "Budget fit: $42.50 — 12% under your $50 cap"
- "Verified refurbished — Amazon Renewed" (for certification)

**And** the panel fetches from `/api/v1/explain/{asin}` for the data (Story 3.9)
**And** a close button (X) dismisses the panel
**And** only one panel is open at a time (opening a new one closes the previous)
**And** the panel is keyboard-accessible: Enter/Space to open, Escape to close
**And** focus is trapped inside the panel when open

---

#### Story 4.8: Similarity Axis Switcher

As a user, I want to switch between Visual, Textual, and Bought-together similarity axes, so that I can see different dimensions of similarity for the same product.

**Acceptance Criteria:**

**Given** a results grid populated for an anchor product
**When** the similarity axis switcher renders
**Then** it shows three tabs: "Visual", "Textual", "Bought-together"

**And** the default active axis is "Textual" (configurable, per FR-2.2)
**And** clicking a different tab re-fetches the grid from `/api/v1/similar/{asin}?axis=<selected>`
**And** the grid re-populates with a brief shimmer animation (no full page reload)
**And** the active tab is highlighted with the accent color `#7c3aed`
**And** the URL updates: `?axis=visual` so the state is shareable

---

#### Story 4.9: Filter Bar + Sort Dropdown

As a user, I want to filter results by category, price range, minimum rating, and best-seller status, and sort by score/price/reviews/popularity, so that I can narrow down results.

**Acceptance Criteria:**

**Given** a populated results grid
**When** the filter bar renders
**Then** it shows:
- "Narrow by Category" pill next to the result count — click opens shadcn Command palette (searchable list of categories)
- Price range input (min/max, JetBrains Mono)
- Min-stars dropdown (1-5, selectable)
- Best-seller-only toggle switch
- Sort dropdown (options: "Best match", "Price: Low to High", "Price: High to Low", "Most reviews", "Most popular")

**And** any filter change re-fetches the grid with the new params (debounced 300ms for price input, immediate for others)
**And** active filters are shown as removable chips below the filter bar ("Category: Furniture ×", "Min stars: 4 ×")
**And** the filter bar collapses to a single "Filters" button on mobile (opens a sheet overlay from bottom)

---

#### Story 4.10: Responsive Layout & Accessibility

As a developer, I want the entire SPA to be responsive across breakpoints and keyboard-accessible, so that the demo works on any device and meets basic accessibility standards.

**Acceptance Criteria:**

**Given** the complete SPA with all components
**When** tested across breakpoints
**Then** the layout adapts per breakpoint table:

| Breakpoint | Grid | Facet | Hero |
|---|---|---|---|
| < 768px (mobile) | 1 column | Sheet overlay from bottom | Full viewport, compact search |
| 768-1024px (tablet) | 2 columns | Collapsible drawer left | Full viewport, normal search |
| > 1024px (desktop) | 3 columns | Command palette (⌘K) | Full viewport, normal search |

**And** keyboard navigation works:
- All interactive elements are reachable via Tab
- Focus indicator is visible (2px `#7c3aed` outline, not `outline: none`)
- Escape closes any open panel/modal/dropdown
- Enter/Space activates buttons and links
- Arrow keys navigate within tab groups (axis switcher)

**And** screen reader support:
- All images have `alt` text (product title or "Product image")
- Signal chips have `aria-label` (e.g., "Category match: 94 percent")
- Dynamic content updates (grid re-fetch, panel open) use `aria-live` regions
- Status messages (loading, error, empty) are announced via `role="status"`

---

### Epic 5: The Ride

**Goal:** Create the cinematic landing experience — full-viewport Canvas-2D constellation vignette that serves as the portfolio's hero moment.

**FRs covered:** FR-5.1, FR-5.2

**Dependencies:** Epic 4 (ride hands off to the grid; lives in the same SPA, shares router)
**Deliverable:** Hero component + constellation module (~400-500 lines Canvas-2D, no Three.js), integrated into the frontend SPA

---

#### Story 5.1: Canvas-2D Constellation Engine

As a developer, I want a pure Canvas-2D module that renders product-category dot clusters with orbital motion and proximity connection lines, so that the hero animation is self-contained, performant, and dependency-free (~400-500 lines, no Three.js).

**Acceptance Criteria:**

**Given** a `<canvas>` element in the hero layout
**When** the constellation engine initializes
**Then** it renders:
- 4 clusters of ~16 dots each, representing product categories (Electronics, Home & Kitchen, Sports & Outdoors, Books/Media)
- Dots are `#a1a1aa` at idle, `#fafafa` on approach (mouse proximity or camera approach)
- Connection lines between proximal dots within each cluster (thin, 0.5px, `#1e1e1e`)
- Each cluster orbits a centroid with independent orbital parameters (radius, speed, phase offset)

**And** the engine runs at a stable 60fps on integrated graphics (RAF loop, no setInterval)
**And** the canvas auto-resizes to match the container dimensions (ResizeObserver)
**And** the module exports: `init(canvas)`, `start()`, `stop()`, `setMode(mode: 'idle'|'searching'|'transition'|'done')`
**And** no Three.js or any 3D library is used — pure Canvas-2D API only (per UX-DRs)
**And** the total module is ~400-500 lines of TypeScript

---

#### Story 5.2: Hero Layout & Entry/Idle Animations

As a user landing on the demo, I want a full-viewport hero with the amazan logo, a centered search bar, and a constellation animation that builds from screen edges into orbital motion, so that I'm drawn into the experience.

**Acceptance Criteria:**

**Given** the SPA loads at the root URL `/`
**When** the hero renders
**Then** it occupies full viewport (100vh × 100vw) with `#08090a` canvas background

**And** the layout is centered:
- Logo "amazan" — Inter Variable 48px `#fafafa`, positioned above center
- Search bar below logo (uses the same SearchBar component from Epic 4, Story 4.5)

**And** entry animation (0-2s):
- 4 dot clusters drift in from screen edges (staggered, each from a different edge)
- Dots settle into orbital positions around their centroids by t=2s

**And** idle animation (2s onward):
- Clusters orbit their centroids continuously (gentle, ~15s period)
- Dots pulse subtly (opacity oscillation ±15%, slow ~4s period)
- Connection lines fade in and out as dots move in and out of proximity

**And** the constellation never stops animating until the user navigates away (no dead states per UX-DRs)
**And** the search bar is always visible and interactive during idle mode

---

#### Story 5.3: Query → Constellation Transition → Grid Handoff

As a user submitting a query, I want the constellation to react to my search and smoothly transition into the product grid, so that the loading IS the animation (no spinner, no separate loading bar).

**Acceptance Criteria:**

**Given** the hero constellation in idle orbital mode
**When** a query is submitted (text or image)
**Then** the constellation transitions over ~1.5s:

1. **0-0.3s:** The category cluster that best matches the query brightens to `#7c3aed` (all dots), other clusters dim to `#27272a`
2. **0.3-0.8s:** The matched cluster's dots reorganize from orbital pattern into a tight 4×4 matrix formation
3. **0.8-1.5s:** The matrix slides downward, expanding as it exits the canvas area
4. **t=1.5s:** The canvas fades out and the product card grid scrolls into view from below

**And** the transition IS the loading indicator (FR-5.1) — no separate spinner, no progress bar
**And** the transition is ~1.5s total (within the bounded ~15-20s ride budget)
**And** the handoff is hard and complete (FR-5.2): the grid is the live search tool, not another animation — the constellation is gone and never returns during the session
**And** the ride never becomes an explorable graph scene (scope guardrail per FR-5.2)

---

#### Story 5.4: Accessibility — prefers-reduced-motion Fallback

As a user who prefers reduced motion, I want a static hero card with logo and search bar instead of the animated constellation, so that the experience does not trigger vestibular issues.

**Acceptance Criteria:**

**Given** the browser has `prefers-reduced-motion: reduce` set
**When** the hero renders
**Then** it shows a static hero card (same layout: logo, search bar, centered, full viewport)

**And** no canvas/constellation module initializes (zero animation overhead)
**And** the static hero is a pure CSS layout with the same `#08090a` background, centered logo and search bar
**And** on query submit, the static hero immediately transitions to the product grid (fade-out, ~300ms, no constellation matrix animation)
**And** no dots, connection lines, or orbital motion are rendered at any point
**And** the `matchMedia('prefers-reduced-motion: reduce')` listener is checked at mount and respected dynamically if the preference changes mid-session

---

#### Story 5.5: Responsive Hero + SPA Integration

As a developer, I want the hero to work across all breakpoints and integrate cleanly with the Epic 4 SPA's router and state management, so that the ride is a seamless entry to the full app.

**Acceptance Criteria:**

**Given** the full SPA with router
**When** the hero is rendered at different viewport sizes
**Then** the layout adapts:
- Mobile (< 768px): full viewport hero, compact search bar (smaller input, icon-only upload button)
- Tablet (768-1024px): full viewport hero, normal search bar
- Desktop (> 1024px): full viewport hero, normal search bar, logo 48px

**And** the constellation canvas resizes proportionally (fewer connection lines on mobile for performance)
**And** the SPA routing works:
- `/` → hero (the ride)
- On query → navigates to `/search?q=...` (results page, hero is replaced by grid)
- Browser back from `/search` → returns to hero (constellation restarts from idle mode)

**And** the hero component is lazy-loaded (React.lazy + Suspense) so it doesn't block initial paint
**And** the constellation module is also lazy-imported (dynamic `import()` only when `prefers-reduced-motion` is not set)
**And** total bundle size impact of the ride is < 10 KB gzipped (~5 KB for Canvas-2D module + React wrapper)