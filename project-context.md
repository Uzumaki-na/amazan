---
project_name: 'amazan'
user_name: 'Kami'
date: '2026-09-06'
sections_completed: ['technology_stack', 'critical_rules']
existing_patterns_found: 24
---

# Project Context for AI Agents

_Unobvious rules AI agents must follow when implementing code. NOT a general README._

## Technology Stack & Versions

### Backend (Python 3.12 ML / 3.14 light — TWO venvs, never mix)
- **Light `.venv/`** (`uv run`): core (pydantic/pyyaml) + api (FastAPI/httpx) + offline control plane (polars) + pytest + ruff + dvc. Plain `uv run pytest` runs the light config and registry suite.
- **ML `.venv-ml/`** (explicit `.venv-ml\Scripts\python.exe`, Python 3.12 + CUDA): torch, transformers, FlagEmbedding, open-clip, torch-geometric, onnxruntime-gpu, qdrant-client, ranx, mlflow. API server + all other tests + ML DVC stages run here.
- **API**: FastAPI 0.140.13, uvicorn 0.51.0, httpx 0.28.1 — `api/main.py` (lifespan: ANN probe → warmup → VRAM gauge), `api/deps.py` (port DI), `api/schemas.py` (Search/Similar/Explain models), `api/metrics.py` (`amazan_vram_bytes`, `amazan_api_request_seconds`), `api/routers/{search,similar,explain}.py`
- **Validation**: pydantic 2.13.4, pydantic-settings 2.14.2
- **Data**: polars 1.43.1 (NO pandas — import polars as pl, never pd)
- **Observability**: prometheus-fastapi-instrumentator 8.1.0
- **Testing**: pytest 9.1.1, ruff 0.16.0 — `uv run pytest -q` (light suite: 8 tests); `.venv-ml\Scripts\python.exe -m pytest core/tests api/tests offline/tests -q` (full ML suite: 102 tests)

### ML / Encoders / Eval
- torch 2.13.0, transformers 5.14.1
- open-clip-torch 3.3.0 (ViT-B/16)
- FlagEmbedding 1.4.0 (BGE-M3, BGE-Reranker-v2-M3)
- torch-geometric 2.8.0.post1 (GNN)
- onnxruntime 1.28.0 (CPU; `SERVING_BACKEND=onnx` is CPU-tier only)
- faiss-cpu 1.14.3 (alt ANN)
- qdrant-client 1.19.0 (server + embedded modes; embedded index must be built and served by the SAME minor version; Qdrant server pod is v1.20.3)
- ranx 0.3.21 (eval), pytrec-eval 0.5 (alt)
- safetensors 0.8.0

### MLOps / Data / Infra
- mlflow 3.15.0 (tracking + registry + artifacts; server uses `sqlalchemy==2.0.51` + `psycopg2-binary==2.9.10`), dvc 3.67.1 — **10 DVC stages** in `dvc.yaml`: category_labels → normalize_features → embed_text / embed_images → bought_together_edges → train_gnn → embed_graph (`train_gnn.py --embed`) → embed_graph_train_only (`train_gnn.py --embed-train-only`) → build_index → evaluate. One-shots (not in repro): `acquire_reviews.py`, 72GB meta download, `register_gnn.py`, `export_onnx.py`.
- s3fs, minio client 7.2.20, boto3 1.43.58
- psycopg 3.3.4, sqlalchemy 2.0.51
- kfp 2.17.0, kubeflow-katib 0.19.0, kserve 0.19.0 — **deferred (Epic 1.6 in-progress)**; DAG runs on DVC today
- **Minikube 1.38.1+ (Docker driver, `--gpus nvidia`) + Helm v4.2.3** — NOT k3s (project-context previously said k3s; actual runbook/README/deploy target is minikube). Tier names `k3s-gpu`/`cpu` are legacy labels for GPU-server vs CPU-embedded modes.

### Frontend (web/ — Epic 4/5 BACKLOG, no React app yet)
- **Today: static HTML prototypes only** in `web/prototypes/` (`amazan.html`, `search.html`, `A_constellation.html`, `B_instrument.html`, `C_depth.html`, `exhibit.html`). No Vite/React/Tailwind scaffold exists.
- Target stack when Epic 4 starts: Vite 8.1.5, React 19.2.8, Tailwind 4.3.3
- framer-motion 12.43.0, gsap 3.15.0 (optional)
- **shadcn/ui components on Tailwind 4.3** (locked; every component ships as owned file)
- Constellation vignette: **native Canvas-2D, NOT three.js** (~5KB, no library)
- Typography: Inter Variable (headings/body) + system-ui (UI chrome) + JetBrains Mono (signal values)
- Inter Variable from Google Fonts, wght 100-900; JetBrains Mono 400-700

## Critical Implementation Rules

### Architecture — MUST follow (stable ADs from ARCHITECTURE-SPINE)
- **AD-1 — Dual-paradigm topology**: Online = hexagonal (`api/` depends only on `core/` ports); Offline = pipes-and-filters (`offline/`). Both depend on `core/`, never each other. `web/` depends on `api/` over HTTP only.
- **AD-2 — Offline owns all artifacts, online reads only**: Index mutated only offline. No upsert/create collection reachable from hot path.
- **AD-3 — Three named ports, config-switched adapters**: ANNPort / EncoderPort / RerankerPort in `core/`. Adding an adapter = new adapter in `core/`, never an `api/` change.
- **AD-4 — Shared config + secrets**: `core/config/shared.yaml` (dims, HNSW params, deployment.tier, Qdrant field schema). Secrets in gitignored `.env` via pydantic-settings. NEVER in YAML.
- **AD-5 — Two deployment tiers**: Tier 0 = local Minikube/k3s GPU fp16 (`k3s-gpu` legacy label); Tier 1 = CPU (`tier: cpu`, Qdrant EMBEDDED read-only, CPU adapters; cloud host TBD — HF Spaces deferred 2026-08, Azure declined for now). Same codebase, adapter-switched.
- **AD-10 — Qdrant two-tier**: One collection, UUIDv5(ASIN) point IDs (`asin` stored in payload), 3 dense `float16` vectors: `text_dense` 1024-d (BGE-M3), `image` 512-d (ViT-B/16), `graph` 64-d (GNN). No sparse vectors in Qdrant (lexical TF-IDF is offline-eval baseline only).

### Hardware binding constraint
- **RTX 4050 6GB VRAM** — ALL inference must fit this. Larger models CUT.
- **24GB system RAM** — Qdrant + HNSW index ~4.5GB in system RAM.
- NFR: p95 search ≤ 300ms (verified warm `157.53 ms`, cold `287.46 ms`). ANN recall@10 ≥ 0.95 vs brute-force (verified `0.9920`).

### Code conventions
- **No pandas** — use polars (`import polars as pl`)
- **Source tree**: `api/ offline/ core/ deploy/ web/ Data(amazan)/`
- **Two venvs**: light `.venv` via `uv run` (lint, DVC control plane, registry tests, verify_env); ML `.venv-ml` via explicit path (API, ML stages, other tests). Stage model artifacts with `.venv-ml\Scripts\python.exe -m core.config.stage_models` before serving or running model-backed tests.
- **No loose image files** — stream-decode at ingest, discard bytes, persist only embedding tensor + hot-linked imgUrl
- **Type hints required** on all public functions. pydantic for config schemas.
- **Stop using bare `python` on Windows** — use `uv run python` (light) or `.venv-ml\Scripts\python.exe` (ML)

### UX / Frontend rules
- shadcn/ui components are owned files, not re-exported — each component is a separate file in components/
- Constellation vignette is Canvas-2D (no Three.js), 400-500 lines
- Hard handoff: constellation → grid after animation, never explorable graph
- Signal chips always visible: Category match (blue #6366f1), Budget fit (green #22c55e), Certification (amber #f59e0b)
- Colors: Canvas #08090a, Surface #121212, Border #1e1e1e, Accent #7c3aed → hover #8b5cf6
- Text: primary #fafafa, secondary #a1a1aa

### Infrastructure
- All dev infra = Minikube + Helm (runbook `deploy/runbook.md` steps 1-10); docker-compose dropped (AD-6)
- Offline DAG = DVC today (KFP deferred with Epic 1.6); DVC = data/versioning; MLflow = metrics+registry
- MinIO buckets: s3://amazan-artifacts/ (embeddings/models), s3://amazan-mlflow/, s3://amazan-data/ (DVC remote)
- Prometheus + Grafana on Minikube for p95 latency + RAM/VRAM dashboards
- Human-in-the-loop (AD-14): agent codes infra-as-code, delivers runbooks for steps it cannot self-run (minikube install, helm install, .env config). Never assume infra is running.

### Model / evaluation rules
- Encoders stay HF safetensors; GNN = torch.save(state_dict) + PyG class
- Eval via ranx: nDCG@10, recall@10, MRR@10 over user-held-out bought-together split (2,000 queries; train-only GNN embeddings).
- Reported: Lexical TF-IDF baseline → dense (BGE-M3) → +rerank → Dense+GNN (cold-start guarded, no rerank) → +rerank, plus Common Neighbors & Adamic-Adar 2-hop baselines. Each Δ honest, with bootstrap 95% CIs. No SOTA claims.
- Model registry: `amazan-clip-vit-b16`, `amazan-bge-m3`, `amazan-bge-reranker-v2-m3`, `amazan-gnn-product-encoder` (aliased `"production"`).

### Do NOT (rejected/out-of-scope)
- No BEIR-leaderboard parity claims
- No SOTA-grade retrieval claims
- No ColBERT multi-vec (deferred)
- No docker-compose (Minikube/Helm only)
- No pandas
- No secrets in YAML
- No live graph traversal on hot path
- No "shop now" / "add to cart" — this is a discovery engine
