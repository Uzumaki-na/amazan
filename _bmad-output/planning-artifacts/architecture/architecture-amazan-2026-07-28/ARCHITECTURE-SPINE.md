---
name: 'amazan'
type: architecture-spine
purpose: build-substrate
altitude: feature
paradigm: 'hexagonal (online query service) + pipes-and-filters (offline batch ETL)'
scope: 'whole-system architecture for amazan — the system-level stack, boundaries, topology, and interfaces. Component-level model choices (encoders, reranker, Qdrant HNSW fp16, per-category PyG GraphSAGE precomputed offline, the CUT list) are inherited read-only from the finalized PRD addendum A1-A9 and are not re-derived here.'
status: final
created: '2026-07-28'
updated: '2026-07-29'
binds: ['C1', 'C2', 'C3', 'C4', 'C5', 'FR-P1', 'FR-P2', 'FR-P3', 'FR-P4']
sources:
  - '../prds/prd-amazan-2026-07-27/prd.md'
  - '../prds/prd-amazan-2026-07-27/addendum.md'
companions:
  - '../prds/prd-amazan-2026-07-27/prd.md'
---

# Architecture Spine — amazan

## Design Paradigm

Two named sub-paradigms, because the system's two flows are genuinely different — a stateless request/response service is not a once-per-batch ETL, and forcing one model onto both is the divergence this prevents.

- **Online = hexagonal (ports & adapters).** The query service in `api/` never depends on a concrete encoder, ANN, or reranker; it depends only on three ports defined in `core/`. Adapters behind those ports are config-switched, which is what makes the two deployment tiers one application instead of two codebases.
- **Offline = pipes-and-filters (multi-stage batch ETL).** Each transform (preprocess → embed → train → convert → index → eval) is an independent containerized stage; the pipeline owns the ordering, stages do not know each other.

Namespace map: `api/` (online) and `offline/` (KFP component containers) both depend on `core/` (shared contract + ports + adapters + `config/shared.yaml`), never on each other. `web/` (the SPA) depends on `api/` over HTTP, not on `core/`. AD-1 carries the dependency-direction rule as a diagram.

## Inherited Invariants

This spine **inherits** the component-level model stack, the NFRs, and the out-of-scope list from the finalized PRD (`prd-amazan-2026-07-27` + addendum A1-A9). They are **read-only, binding constraints**, not re-derived here; a local decision that contradicts one is a conflict to surface, not a local override.

| Inherited | From parent | Binds here |
| --- | --- | --- |
| Component model stack (addendum A1-A9) | finalized PRD | encoders = OpenCLIP ViT-B-16 dfn2b 150M + BGE-M3 1024-d (dense+sparse+ColBERT); reranker = bge-reranker-v2-m3 (GPU top-20-50; large on CPU as toggle); ANN = Qdrant HNSW fp16 in SYSTEM RAM (~2.8-4.5GB); GNN = per-category heterogeneous GraphSAGE via PyG, precomputed OFFLINE → vectors in the same ANN, NO hot-path traversal; CUT = EVA-02-bigE ~5B, EVA-CLIP-18B, any >2B co-resident tower. Read-only. |
| NFRs (PRD §3) | finalized PRD | search p95≤300ms e2e (NFR-S1; p50≤120ms stretch NOT declared); recall@10≥0.95 measured on held-out (NFR-S3); single-machine + 6GB-VRAM fit or CPU-offload with documented latency (E1/E2); no loose image files, Option A stream→decode→embed→discard (D1); full 1.36M corpus (slice dropped); quality = beat own BM25 + per-stage uplift (Q1/Q2), NOT BEIR-SOTA. |
| Out-of-scope (PRD §2.6) | finalized PRD | no PDP (grid-only recursive); no persistent for-you feed; no hot-path graph traversal; no webcam capture; no training/dashboards-as-frontend-features; no inline explanation prose (on-click panel only); no artificial rate-limit on image download (429-backoff is recovery only). |

## Invariants & Rules

### AD-1 — Dual-paradigm topology: online hexagonal, offline pipes-and-filters

- **Binds:** all
- **Prevents:** forcing the stateless request/response model onto the batch ETL (or the batch model onto the hot path); retrofitting swappable seams instead of designing them first-class.
- **Rule:** `api/` is a hexagonal query service that depends only on three ports in `core/` (ANNPort, EncoderPort, RerankerPort); it has zero direct dependency on a concrete encoder/ANN/reranker implementation or on `offline/`. `offline/` is a sequence of containerized transform stages; stages depend on `core/` and the artifact store, never on `api/`.

```mermaid
graph TD
  WEB[web: Vite SPA] -->|HTTP| API[api: FastAPI query service]
  API --> CORE[core: contract + ports + adapters + shared.yaml]
  OFF[offline: KFP component containers] --> CORE
  API --> PORTS{ANNPort / EncoderPort / RerankerPort}
  PORTS --> ADANN[Qdrant / FAISS adapters]
  PORTS --> ADENC[encoder adapters: torch GPU / onnx / CPU]
  PORTS --> ADRR[reranker adapters: GPU base / CPU large]
  API -.never.-> OFF
  OFF -.never.-> API
```

### AD-2 — Offline owns all artifacts; online reads only [ADOPTED]

- **Binds:** all, the index, the access boundary
- **Prevents:** two builders disagreeing on who writes the index; live ingest, collection-create, or upsert reachable from the hot path; hot-path graph traversal (PRD §2.6).
- **Rule:** the index, collections, and embeddings are MUTATED ONLY by `offline/`. The online ANN adapter exposes read methods only (search, fetch by ASIN); `upsert` and `create_collection` live in the offline adapter and are not importable by `api/`. Holds across both deployment tiers.

### AD-3 — Three named ports are the only cross-paradigm seam; adapters are config-switched

- **Binds:** the query service, both deployment tiers
- **Prevents:** encoder/ANN/reranker choice hardwired into the query path; the two deployment tiers folding into two codebases; the FAISS-vs-Qdrant comparison run and the base/large-reranker GPU/CPU toggle bolted on as retrofit.
- **Rule:** ANNPort, EncoderPort, RerankerPort are the only interface the query service depends on; each has at least one adapter; `deployment.tier` in the shared contract selects the adapter (GPU-Qdrant-server on k3s vs CPU-Qdrant-embedded on HF Spaces). Adding an encoder, reranker, or ANN is a new adapter in `core/`, never an `api/` change.

### AD-4 — Shared config contract backed by one pydantic schema; secrets never in YAML

- **Binds:** `api/`, `offline/`, `core/`
- **Prevents:** online and offline disagreeing on embedding dim / ASIN key / collection name / vector names / HNSW params (a 1024-d vs 768-d mismatch surfacing as a runtime bug); secrets committed to YAML or git.
- **Rule:** `core/config/shared.yaml` is the online↔offline contract (embedding dims, ASIN key field, collection + vector names, HNSW M/ef, model-registry names+aliases, `deployment.tier`, and the **Qdrant payload field schema** — the FR-P1 taxonomy field + the FR-P2 feature columns written by `offline/` preprocess and read by the `api/` C4 filter: `category_id`, `category_name`, `price`, `price_normalized`, `stars`, `reviews`, `isBestSeller`, `boughtInLastMonth` with their types) and is backed by ONE pydantic schema in `core/` imported by BOTH sides — a disagreement is a type error at import. SECRETS (MinIO keys, HF token, QDRANT_URL, Postgres DSN, HF Spaces vars) live in a gitignored `.env` loaded by pydantic-settings, never in YAML. Each service keeps its own `config.yaml` for its own knobs; the offline pipeline uses DVC-native `params.yaml` + `dvc.yaml`.

### AD-5 — Two free deployment tiers, one application, config-switched [ADOPTED]

- **Binds:** deployment, NFR-S1, NFR-E1, NFR-E2
- **Prevents:** dressing a free single-laptop demo as cloud-prod; claiming the HF Spaces CPU tier hits the 300ms NFR-S1 (a fabricated horizon).
- **Rule:** Tier 0 (canonical) = a local k3s cluster on the 4050, GPU fp16, real latency that satisfies NFR-S1 + NFR-E1; "deploy at this tier" = run the cluster. Tier 1 (free always-on public URL) = HF Spaces free CPU ~16GB running the SAME FastAPI query service + Qdrant EMBEDDED read-only with weights+index baked into the image, behind CPU adapters (the NFR-E1 offload branch); its latency is honestly `[FLOOR]`-reasoned above NFR-S1 (to be measured at deploy — never dressed as 300ms). Frontend = a static Vite build on Vercel free; it reads the backend URL from config, not a hardcoded value, and degrades gracefully if the backend is asleep.

### AD-6 — Local infra = k3s + Helm for everything; docker-compose is dropped

- **Binds:** all local infra (dev services + the k8s/MLOps layer)
- **Prevents:** a split (compose-for-infra + k3s-for-workflow-only) where KServe cannot live in the same k8s that runs the models; two orchestration substrates to maintain.
- **Rule:** ALL stateless dev infra (MinIO + Postgres + MLflow server + Qdrant-server) AND the k8s/MLOps layer (KFP control plane + Katib + KServe controller) are Helm-managed on the one k3s cluster; only the FastAPI query service + model-server pods use the GPU. Honest RAM on 24GB: ~12-17GB `[FLOOR]` (~11-15GB pre-observability + Prometheus+Grafana within the headroom, RAM-capped per AD-15), single-user-at-a-time, tight but workable — the Kubeflow-SUBSET call (AD-8) and the AD-15 RAM-cap are what keep it tractable.

### AD-7 — Offline orchestrator = KFP; four concerns are not collapsed

- **Binds:** the offline pipeline
- **Prevents:** the amazan-build-CLI becoming the orchestrator (one-off scripts mislabeled as a DAG); DVC / MLflow / KFP / Katib concerns merged into one tool's surface.
- **Rule:** the offline DAG (preprocess → text-embed → image-embed stream→decode→embed→discard per NFR-D1 → gnn-train+embed → onnx-convert → index-build → eval) is a Kubeflow Pipelines pipeline; each transform is a containerized KFP component. A thin amazan CLI survives ONLY as a dev-ergonomics entrypoint (run one stage locally), never as the orchestrator. KFP owns the DAG; DVC owns data/versioning; MLflow owns metrics + Model Registry; Katib owns HPO.

### AD-8 — Kubeflow SUBSET, not the full platform [ADOPTED]

- **Binds:** the k8s/MLOps layer, scope
- **Prevents:** bloat on a single-user/single-machine; the guardrail drift where free local k3s gets talked up as cloud-prod.
- **Rule:** INCLUDED = KFP (offline DAG), Katib (HPO), KServe (serving). EXCLUDED = notebook servers, Training Operator, multi-tenancy/profile, the Kubeflow dashboard web-app, Knative (KServe RAW mode avoids it). Full enterprise k8s (a real cloud cluster, the full Kubeflow platform, Argo-at-cluster-scale) is DEFERRED — the k8s skill credit comes honestly from running real KFP+Katib+KServe on a real (local) cluster plus a portable Helm + model-server image that deploys to free cloud.

### AD-9 — Model serving = KServe RAW on k3s; ONNX is the quality-up; Triton is deferred [ADOPTED]

- **Binds:** online encoders/reranker, NFR-S1, both deployment tiers
- **Prevents:** KServe bleeding into Knative version-coupling and scale-to-zero RAM cost (unused for a single-user-always-warm service); a third inference server (Triton) unearned on one 4050.
- **Rule:** the query service calls KServe InferenceServices (clip-vit-b16, bge-m3, bge-reranker-v2-m3) over localhost (`[FLOOR]` hop ~1-5ms, inside the 300ms budget). KServe runs RAW deployment mode (NO Knative). The default model-server is torch fp16 on GPU; the quality-up alternative is ONNX Runtime GPU (the SAME InferenceService swaps to the ONNX model-server image; ONNX export runs as a KFP stage). On HF Spaces (KServe operator absent) the SAME model-server image runs STANDALONE behind EncoderPort→CPU / RerankerPort→CPU-base. Triton is DEFERRED.

### AD-10 — Qdrant two-tier behind one ANNPort, config-switched

- **Binds:** ANNPort, both deployment tiers, the online query path
- **Prevents:** two ANN codebases for the two tiers; the online path reaching a mutating Qdrant API.
- **Rule:** Tier 0 = Qdrant SERVER mode in k3s (Helm) — stateless app + externalized store, one-config flip to remote/cloud via QDRANT_URL. Tier 1 = Qdrant EMBEDDED read-only (path=read_only), index+weights baked into the image. SAME ANNPort; `deployment.tier` switches. FAISS is the alternate ANNAdapter for the addendum comparison run only. Vector schema: one collection, one ASIN point-id space, three named vectors per point (text_dense BGE-M3 1024-d fp16, image ViT-B-16 512-d fp16, graph GNN 64-d fp16); sparse vectors in the Qdrant sparse index; ColBERT multi-vec is DEFERRED. The online adapter exposing only read methods enforces AD-2.

### AD-11 — MLflow is full MLOps (tracking + registry + artifacts); dev infra only, never a frontend feature

- **Binds:** metrics, the Model Registry, artifacts, eval
- **Prevents:** MLflow surfaced as a demo-frontend feature (memlog #13); a metrics-only store losing the registry/artifact surface; a second registry for the hand-built GNN.
- **Rule:** MLflow (in k3s via Helm) is the canonical model + metrics + artifact store. Tracking logs params (encoder checkpoint pin, GNN hyperparams, HNSW M/ef, rerank top_k), metrics (nDCG@10 / recall@10 / MRR@10 over the FR-P3 held-out slice, per-stage latency), and artifacts (eval plots, the BM25→dense→+rerank→+GNN uplift table, config dumps, held-out split ref). Model Registry: amazan/clip-vit-b16, amazan/bge-m3, amazan/bge-reranker-v2-m3 (pinned HF checkpoints, version = HF commit) + amazan/gnn-product-encoder (the one genuinely-built model, per-category-slice versions, aliased production pointer). Backend = Postgres in k3s; artifact root = s3://amazan-mlflow/ on MinIO. The MLflow UI is operator/dev infra and is never linked from the application frontend.

### AD-12 — MinIO is the canonical artifact location; DVC owns datasets, MLflow owns models

- **Binds:** storage, NFR-D1
- **Prevents:** 1.36M loose image files (the NFR-D1 violation) at the storage layer; datasets and models versioned by the same tool and losing the data-version→embedding-version lineage.
- **Rule:** MinIO (S3-compatible, in k3s via Helm) is the canonical artifact location. Buckets: s3://amazan-artifacts/embeddings/ holds text.parquet, image.parquet, graph.parquet as FEW large parquet objects (not 1.36M loose files — NFR-D1 honored at the storage layer; image embeddings ≈ the ~1.39GB object from NFR-C4); s3://amazan-artifacts/models/; s3://amazan-mlflow/ (MLflow root); s3://amazan-data/ (raw parquet + McAuley slices + held-out eval split = the DVC data-registry objects). DVC remote = s3://amazan-data/. DVC owns DATASETS (dvc.yaml deps/outs so dvc repro captures the data-version→embedding-version lineage); MLflow owns MODELS. Chosen over a JSON-manifest + git-tags (lineage is the point).

### AD-13 — Eval harness = ranx as a KFP stage; serialization + data tool pinned

- **Binds:** eval, Goal-NFR-Q1/Q2, SM-1..4
- **Prevents:** eval as an ad-hoc notebook; the quality claim (beat-BM25 + per-stage uplift) asserted rather than measured on the held-out slice; pandas creeping into the pipeline.
- **Rule:** eval (nDCG@10 / recall@10 / MRR@10 over the FR-P3 held-out bought-together slice) runs via ranx as a KFP stage, results to MLflow + the rendered Q2 uplift table; pytrec-eval is the alt. Encoders stay HF safetensors (referenced by the registry, not re-serialized); the GNN is torch.save(state_dict) + the PyG model class, registered as an MLflow model. The data tool is polars for every Parquet stage — no pandas. Offline config is pydantic-settings + YAML, not hydra (a 5-stage pipeline does not earn it).

### AD-14 — Implementation is human-in-the-loop for environment provisioning; the agent codes infra-as-code, the human operates the environment [ADOPTED]

- **Binds:** the build phase; epics/stories touching k3s, Helm, the Kubeflow subset, Katib/KServe, `.env`/secrets, HF Spaces deploy
- **Prevents:** the agent stalling on (or silently skipping) setup it cannot autonomously run; opaque, un-reproducible environment bring-up; setup-epics authored as full-agent-automation when parts are genuinely human-run.
- **Rule:** the agent delivers infra-as-code (Helm charts in `charts/`, Dockerfiles, KFP/Katib manifests). For anything it cannot or should not self-run — k3s install/up, `helm install` of dev infra + the Kubeflow subset, Katib/KServe controller setup, `.env` secrets materialization, HF Spaces deploy — it delivers an **ordered copy-pasteable runbook**: command → what it does → success signal → what to report back. The user runs it, confirms, and the agent resumes coding against the confirmed environment. More generally, whenever implementation needs the user's intervention, the agent pauses and asks or guides rather than stalling or silently assuming completion.

### AD-15 — Observability = Prometheus + Grafana, RAM-bounded; ops telemetry is dev infra, never a frontend feature

- **Binds:** the operations dimension (live SLO / RAM / VRAM telemetry), SM-3, SM-5
- **Prevents:** the "operations" dimension of this altitude left silent (only MLflow experiment-metrics was pinned); a free single-laptop demo dressed with cloud-prod-grade full-retention telemetry; a future builder bolting on unbounded Prometheus retention that quietly breaks the 24GB fit.
- **Rule:** Prometheus (image v3.13.1, Helm via prometheus-community `prometheus` chart 29.20.0) scrapes k3s /metrics, cAdvisor, and the FastAPI query service's `/metrics` endpoint (exposed by prometheus-fastapi-instrumentator); Grafana (image 13.1.1, Helm via the `grafana` chart 10.5.15) renders two dashboards — SLO p95 latency, and RAM+VRAM peak — backing SM-3 ("latency bar met, measured") and SM-5 ("VRAM peak logged per hot-path stage") with LIVE telemetry, not only MLflow logs. Retention is RAM-capped (short window — a single-user demo, not a 30-day prod store); the 24GB RAM budget is the binding constraint, so the cap is explicit. Both are Helm-managed on the one k3s cluster (per AD-6) and are operator/dev infra — the Grafana URL is NEVER linked from the application frontend (consistent with AD-11's MLflow-UI discipline). DEFERRED to the enterprise-k8s revisit (AD-8): full retention / multi-node federation, only if this moves beyond a free single-laptop portfolio.

## Consistency Conventions

| Concern | Convention |
| --- | --- |
| Naming (entities, files, interfaces, events) | Point-id space = the ASIN (string, one space shared by all three vectors). Collection, vector names, and registry names+aliases live in `core/config/shared.yaml` and are the single source of truth for both sides. InferenceServices and registry models are named `amazan/<model>` (clip-vit-b16, bge-m3, bge-reranker-v2-m3, gnn-product-encoder). |
| Data & formats (ids, dates, error shapes) | All embeddings persisted as FEW large parquet objects in MinIO, never as per-ASIN loose files (NFR-D1). Vectors are fp16 offline and in the ANN. Datasets are versioned by DVC, models by the MLflow registry; both keyed by the same ASIN space. The shared pydantic schema fixes embedding dims and the ASIN key field so a mismatch is a type error, not a runtime bug. |
| State & cross-cutting (mutation, errors, logging, config, auth) | Offline mutates artifacts; online reads. Config = `shared.yaml` (contract) + per-service `config.yaml` + DVC `params.yaml`; secrets in `.env` only, never in YAML. 429 handling is recovery-only (honor Retry-After), never an artificial throttle. Metrics/log lines and the BM25→dense→+rerank→+GNN uplift artifacts are produced offline and read by MLflow, never re-derived on the query path. |

## Stack

| Name | Version |
| --- | --- |
| Python | 3.12 |
| FastAPI | 0.140.13 |
| uvicorn | 0.51.0 |
| httpx | 0.28.1 |
| prometheus-client | 0.26.0 |
| prometheus-fastapi-instrumentator | 8.1.0 |
| pydantic | 2.13.4 |
| pydantic-settings | 2.14.2 |
| polars | 1.43.1 |
| typer | 0.27.0 |
| ruff | 0.16.0 |
| pytest | 9.1.1 |
| torch | 2.13.0 |
| transformers | 5.14.1 |
| open-clip-torch | 3.3.0 |
| FlagEmbedding | 1.4.0 |
| torch-geometric | 2.8.0.post1 |
| onnxruntime-gpu / onnxruntime | 1.28.0 |
| faiss-cpu (alt ANN adapter) | 1.14.3 |
| qdrant-client | 1.18.0 |
| ranx | 0.3.21 |
| pytrec-eval (alt eval) | 0.5 |
| safetensors | 0.8.0 |
| psycopg | 3.3.4 |
| sqlalchemy | 2.0.51 |
| mlflow | 3.14.0 |
| dvc | 3.67.1 |
| s3fs | 2026.7.0 |
| minio (client) | 7.2.20 |
| boto3 | 1.43.58 |
| kfp | 2.17.0 |
| kubeflow-katib | 0.19.0 |
| kserve | 0.19.0 |
| k3s | v1.36.2+k3s1 |
| helm | v4.2.3 |
| Qdrant (server image) | v1.18.3 |
| MinIO (server image) | RELEASE.2025-09-07T16-13-09Z |
| Postgres (MLflow backend image) | 17.10-alpine |
| Prometheus (image) | v3.13.1 |
| Grafana (image) | 13.1.1 |
| KServe controller | v0.19.0 |
| Katib controller image | :latest (v1beta1 sha-tag, Kaniko-style) |
| MLflow server image | self-built (FROM python:3.12-slim, mlflow==3.14.0) |
| Vite | 8.1.5 |
| React | 19.2.8 |
| Tailwind | 4.3.3 |
| framer-motion | 12.43.0 |
| gsap (optional motion) | 3.15.0 |

## Structural Seed

Deployment + environment topology — the operational envelope this altitude owns (two free tiers, one application):

```mermaid
graph TB
  subgraph T0["Tier 0 - local canonical, GPU fp16, satisfies NFR-S1 + NFR-E1"]
    K3S[k3s cluster on the 4050] --> HELM[Helm]
    HELM --> KS[KServe RAW InferenceServices: clip / bge-m3 / reranker]
    HELM --> QD[Qdrant SERVER mode]
    HELM --> INF[MinIO + Postgres + MLflow]
    HELM --> MLPIPE[KFP control plane + Katib]
    APP0[FastAPI query service] --> KS
    APP0 --> QD
  end
  subgraph T1["Tier 1 - HF Spaces free CPU ~16GB, always-on public URL"]
    IMG[One image: query svc + Qdrant EMBEDDED read-only + baked weights/index] --> ADP[EncoderPort CPU + RerankerPort CPU-base adapters]
  end
  FE[Vite SPA on Vercel free] -->|backend URL via config| APP0
  FE -.->|degrades if backend asleep| IMG
```

Minimal source tree (embeddings, index, and weights are NOT in the repo — AD-12 puts them in MinIO):

```text
amazan/
  web/                 # Vite 8 + React 19 + TS + Tailwind 4.3 SPA (npm) -> Vercel
  pyproject.toml       # uv workspace root
  api/                 # FastAPI query service (online). depends on core only.
  offline/             # KFP component containers + DAG (offline). depends on core only.
  core/                # shared contract: pydantic schema, ports, adapters, config/shared.yaml
  charts/              # Helm charts for ALL k8s infra (minio, postgres, mlflow, qdrant, kfp, katib, kserve, app)
  deploy/              # HF Spaces Dockerfile for the Tier 1 image (the portable model-server artifact)
  params.yaml          # DVC pipeline params (datasets owned by DVC; remote = MinIO s3://amazan-data/)
  dvc.yaml             # DVC stage graph (deps/outs) -> data-version to embedding-version lineage
```

## Capability → Architecture Map

| Capability / Area | Lives in | Governed by |
| --- | --- | --- |
| C1 Query & Find (text/image → find-exact confidence gate) | api query service, EncoderPort, ANNPort read, KServe encoders | AD-1, AD-2, AD-3, AD-9, AD-10 |
| C2 Show-Similar (axes Visual/Textual/Bought-together, precomputed GNN vector) | ANNPort read of the three named vectors, axis-select in api | AD-2, AD-3, AD-10 (GNN precompute inherited, offline) |
| C3 Explain (on-click, axis-aware, jargon-free) | api explanation service from retrieved neighbors | AD-1 (online only); inherited no-inline-prose |
| C4 Browse / Filter / Sort (signal chips) | api facet/filter/sort against index metadata | AD-1, AD-10 |
| C5 Demo (bounded ride, hard handoff) | web frontend, Framer Motion | inherited FR-5.1/5.2; SM-6 bound |
| FR-P1 taxonomy | offline KFP preprocess | AD-7, AD-12 |
| FR-P2 feature columns | offline KFP preprocess | AD-7, AD-12 |
| FR-P3 bought-together edges + held-out split (offline) | offline GNN-train+embed KFP stage | AD-7; feeds AD-13 eval |
| FR-P4 imgUrl reachability → placeholder chip | offline KFP preprocess | AD-7 |
| NFR-S1 p95≤300ms | KServe localhost hop + RAM-resident HNSW; CPU tier honestly above NFR-S1; live SLO dashboard | AD-5, AD-9, AD-10, AD-15 |
| NFR-E1/E2 6GB-VRAM fit-or-offload, single-machine | GPU model-server fp16 / CPU adapters | AD-5, AD-9 |
| NFR-C1/C2 1.36M×1024-d fp16 in SYSTEM RAM | Qdrant HNSW fp16 (schema fixed) | AD-10 (inherited stack) |
| NFR-D1 no loose image files | stream→decode→embed→discard (offline) + few large parquet (storage) | AD-7, AD-12 |
| Goal-NFR-Q1/Q2, SM-1..4 (beat BM25, per-stage uplift, recall@10) | ranx eval KFP stage → MLflow + uplift table | AD-13, AD-11 |
| SM-5 VRAM peak | logged as a metric; live RAM+VRAM dashboard | AD-11, AD-15 |
| SM-6 bounded ride | frontend duration guard | inherited |

## Deferred

- **Triton Inference Server** — revisit if a second GPU or true multi-model concurrency makes it earned; one 4050 serving one user does not.
- **ColBERT multi-vec in Qdrant** — revisit if recall@10 misses the target and the dense+sparse+rerank stack plateaus; it adds RAM and a second index.
- **Full enterprise Kubeflow platform** (notebook servers, Training Operator, multi-tenancy, dashboard) + real cloud k8s + Argo-at-cluster-scale — revisit only if this project moves beyond a free single-laptop portfolio; the guardrail that k8s is LOCAL-FREE k3s, never dressed as cloud-prod, holds until then.
- **GNN-architecture / fair-cat10 HPO sweep beyond Katib's default search** — revisit if Katib's default search underperforms the recall target; not a spine call.
- **The FAISS-vs-Qdrant addendum comparison run** — implemented as the FAISS ANNAdapter behind the same ANNPort; the final ANN choice is revisited after that run is logged to MLflow.
- **p50≤120ms stretch (NFR-S2)** — not declared; revisit only if the canonical tier shows large headroom under the 300ms p95.