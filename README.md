# amazan

Multimodal product search & recommendation demo — 1.36M Amazon products on a laptop.

Query by text or image, switch between similarity axes (Visual / Textual / Bought-together), get human-legible explanations. One laptop (RTX 4050 6GB), one command to start.

---

## Verified Benchmarks & Evaluation

- **Index & Corpus (`amazan-products`):** `1,356,431` products across `19` categories (`1,356,431` text `1024-d` + `1,356,205` image `512-d` + `1,356,431` graph `64-d` = `4,069,067` indexed vectors in Qdrant, `~8.08 GB`).
- **Retrieval Quality — Leak-Free Held-Out ([`Data(amazan)/eval/eval_report.md`](Data(amazan)/eval/eval_report.md), 500 held-out co-purchase queries, `train`-only GNN message passing, top-50 pool):**
  - `1. Lexical TF-IDF Baseline`: `0.0178` nDCG@10 | `0.0178` Recall@10 | `0.0332` MRR@10
  - `2. Dense (BGE-M3 1024-d)`: `0.0190` nDCG@10 (`+6.4%` vs TF-IDF) | `0.0189` Recall@10 | `0.0373` MRR@10
  - `3. Dense + Rerank (BGE-Reranker-v2-M3)`: `0.0077` nDCG@10 (`-56.6%` vs TF-IDF) | `0.0082` Recall@10 | `0.0151` MRR@10
  - `4. Dense + GNN (GraphSAGE Fusion, no reranker)`: **`0.0288` nDCG@10 (`+61.6%` vs TF-IDF, `+51.6%` vs Dense BGE-M3)** | **`0.0283` Recall@10** | **`0.0583` MRR@10**
  - `5. Dense + GNN + Rerank`: `0.0132` nDCG@10 (`-54.1%` vs Stage 4) | `0.0144` Recall@10 | `0.0279` MRR@10 *(relevance cross-encoder demotes complementary co-purchase items, validating why `/api/v1/similar?axis=bought-together` skips reranking)*
- **Serving Latency (`k3s-gpu`, RTX 4050 6 GB, N=100 warm sequential text searches):** `min 163.5 ms` | `p50 200.0 ms` | **`p95 251.0 ms`** (`≤ 300 ms` NFR-S1 PASS) | `p99 272.0 ms` | `max 281.8 ms` | `~2.45 GB` VRAM.

---

## Prerequisites

| Tool | Version | Check |
|------|---------|-------|
| Windows 11 | 25H2 | — |
| Docker Desktop | latest (WSL2 backend) | `docker info` |
| Minikube | 1.38.1+ | `minikube version` |
| Helm | 4.2.3+ | `helm version` |
| uv | 0.11.24+ | `uv version` |
| Python | 3.12+ | `python --version` |

NVIDIA RTX 4050 + [Docker Desktop GPU support](https://docs.docker.com/desktop/gpu/) enabled.

---

## Quick Start

### 1. Start the cluster

```powershell
minikube start --driver=docker --gpus nvidia
```

> `--gpus nvidia` enables CUDA inside containers (Docker Desktop Windows proxy). First start pulls the base image ~1-2 min.

### 2. Verify cluster is healthy

```powershell
kubectl get nodes                     # → minikube Ready
kubectl get pods -A                   # all system pods Running
kubectl -n amazan-infra get pods      # → all services Running
```

### 3. Start service tunnels (one terminal, keep open)

```powershell
kubectl -n amazan-infra port-forward svc/minio 9000:9000
kubectl -n amazan-infra port-forward svc/mlflow 5000:5000
kubectl -n amazan-infra port-forward svc/qdrant 6333:6333
```

Each in its own terminal, or use `Start-Process` / `&` (PowerShell 7+):
```powershell
Start-Process powershell -ArgumentList "-NoExit kubectl -n amazan-infra port-forward svc/minio 9000:9000"
Start-Process powershell -ArgumentList "-NoExit kubectl -n amazan-infra port-forward svc/mlflow 5000:5000"
Start-Process powershell -ArgumentList "-NoExit kubectl -n amazan-infra port-forward svc/qdrant 6333:6333"
```

### 4. Access dashboards

| Service | Port | URL | Login |
|---------|------|-----|-------|
| **MinIO Console** | 9001 | http://localhost:9001 | `minioadmin` / `minioadmin` |
| **MinIO S3 API** | 9000 | `http://localhost:9000` | same credentials |
| **Qdrant API** | 6333 | `http://localhost:6333/collections` | — |
| **MLflow UI** | 5000 | http://localhost:5000 | — |

To get MinIO console:
```powershell
kubectl -n amazan-infra port-forward svc/minio-console 9001:9001
```
(`svc/minio-console` is a dedicated Service on port 9001. The `minio` Service on 9000 is the S3 API — don't port-forward a pod.)

---

## Architecture

```
┌──────────┐     ┌──────────┐     ┌──────────┐
│  api/    │     │ offline/ │     │  web/    │
│ FastAPI  │     │ KFP+DVC  │     │ React    │
│ 6 ports  │     │ 9 stages │     │ SPA      │
└────┬─────┘     └────┬─────┘     └────┬─────┘
     │                │                │
     └──────┬─────────┴──────┬─────────┘
            │                │
     ┌──────▼──────┐  ┌─────▼──────┐
     │   core/     │  │  MinIO     │
     │ 3 ports +   │  │  Postgres  │
     │  SharedCfg  │  │  Qdrant    │
     └─────────────┘  │  MLflow    │
                      └────────────┘
```

- **core/** — shared library: config, ports (ANNPort, EncoderPort, RerankerPort)
- **api/** — FastAPI server, hexagonal architecture
- **offline/** — pipeline stages (KFP + DVC)
- **web/** — frontend SPA (React + Vite + Tailwind)
- **deploy/** — k8s manifests & Helm charts

---

## Services

| Service | Namespace | Chart | Port | Purpose | Status |
|---------|-----------|-------|------|---------|--------|
| MinIO | amazan-infra | minio/minio | 9000 | S3 object storage | ✅ |
| Postgres | amazan-infra | bitnami/postgresql | 5432 | MLflow backend DB | ✅ |
| Qdrant | amazan-infra | qdrant/qdrant | 6333 | Vector ANN index | ✅ |
| MLflow | amazan-infra | custom deploy | 5000 | Experiment tracking | ✅ |
| Prometheus | monitoring | kube-prometheus-stack | 9090 | Metrics | ✅ |
| Grafana | monitoring | kube-prometheus-stack | 3000 | Dashboards | ✅ |
| KFP | kubeflow | — | 8080 | Pipeline orchestrator | ⏳ deferred |
| KServe | kserve | — | — | Model serving | ⏳ deferred |

### Credentials (dev, saved in `.env`)

| Variable | Value | Source |
|----------|-------|--------|
| `MINIO_ROOT_USER` | `minioadmin` | Helm install |
| `MINIO_ROOT_PASSWORD` | `minioadmin` | Helm install |
| `PG_USER` | `mlflow` | Helm install |
| `PG_PASSWORD` | `$pgpass` | Helm install (literal string) |
| `QDRANT_URL` | `http://localhost:6333` | Helm install |

---

## Deploy Commands Cheatsheet

### Cluster lifecycle

```powershell
# Start
minikube start --driver=docker --gpus nvidia

# Stop (preserves state)
minikube stop

# Delete (loses everything in cluster)
minikube delete

# SSH into minikube VM
minikube ssh
```

### Service management

```powershell
# Check everything
kubectl -n amazan-infra get pods

# Restart a service (deletes pod, k8s recreates)
kubectl -n amazan-infra rollout restart deployment/<name>

# Watch pod logs
kubectl -n amazan-infra logs deployment/<name> --tail=50 -f

# Describe pod (debug startup failures)
kubectl -n amazan-infra describe pod -l app=<name>

# Redeploy after manifest change
kubectl apply -f deploy/<manifest>.yaml
```

### Common restarts

```powershell
# MLflow (e.g. after config change)
kubectl apply -f deploy/mlflow-deployment.yaml

# MinIO
helm upgrade minio minio/minio --namespace amazan-infra --set mode=standalone --reuse-values

# Re-run bucket creation
kubectl delete job minio-buckets -n amazan-infra
kubectl apply -f deploy/minio-buckets-job.yaml
```

### Access tunnels (one terminal per service)

```powershell
kubectl -n amazan-infra port-forward svc/minio 9000:9000
kubectl -n amazan-infra port-forward svc/postgres-postgresql 5432:5432
kubectl -n amazan-infra port-forward svc/mlflow 5000:5000
kubectl -n amazan-infra port-forward svc/qdrant 6333:6333
kubectl -n amazan-infra port-forward svc/qdrant 6334:6334
kubectl -n amazan-infra port-forward svc/minio-console 9001:9001   # MinIO UI
kubectl -n monitoring port-forward svc/prometheus-grafana 3000:80  # Grafana
kubectl -n monitoring port-forward svc/prometheus-operated 9090:9090  # Prometheus
```

### Verify each service

```powershell
# MinIO
curl -s http://localhost:9000/minio/health/live
# → {"status":"alive"}

# Postgres
kubectl -n amazan-infra run pg-test --rm -it --restart=Never `
  --image bitnami/postgresql:latest --env="PGPASSWORD=\$pgpass" `
  --command -- psql --host postgres-postgresql -U mlflow -d mlflow -c "SELECT 1;"

# Qdrant
curl -s http://localhost:6333/collections
# → {"result":{"collections":[]},"status":"ok"}

# MLflow
curl -s http://localhost:5000/health
# → OK
curl -s "http://localhost:5000/api/2.0/mlflow/experiments/get?experiment_id=0"
# → {"experiment":{"experiment_id":"0","name":"Default",...}}

### Quick verification script

```powershell
uv run python core/config/verify_env.py
# → Pings MinIO, Qdrant, MLflow; reports OK/FAIL per service
```
```

---

## DVC

```powershell
# DVC is already initialized with MinIO remote
uv run dvc remote list
# → minio  s3://amazan-data  (default)

# Push/pull data
uv run dvc push
uv run dvc pull
```

Credentials come from `.env` (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`). Port-forward MinIO (port 9000) before running locally.

---

## Python Environments (two venvs — do not mix)

| Env | Python | Contents | Use for |
|-----|--------|----------|---------|
| `.venv/` (default `uv run`) | 3.14, light | `core` (pydantic/pyyaml), `api` (fastapi/httpx), `offline` (polars), ruff, dvc | lint, `verify_env.py`, DVC control-plane stages (`category_labels`, `normalize_features`, `bought_together_edges`), `test_registry.py` |
| `.venv-ml/` (explicit path) | 3.12 + CUDA torch | torch, transformers, FlagEmbedding, open-clip, torch-geometric, onnxruntime-gpu, qdrant-client, ranx, mlflow | ML stages (`embed_text`, `embed_images`, `train_gnn`, `embed_graph`, `build_index`, `evaluate`, `export_onnx`), API server, `core/tests/test_{bge,clip,qdrant,reranker}.py`, all `api/tests/` |

```powershell
# Default (light) env
uv sync
uv run ruff check .
uv run pytest                                  # light config and registry tests
uv run python core/config/verify_env.py

# ML env — always via explicit path, never `uv run`
.venv-ml\Scripts\python.exe -m core.config.stage_models
.venv-ml\Scripts\python.exe -m pytest core/tests api/tests offline/tests -q
.venv-ml\Scripts\python.exe -m uvicorn api.main:app --port 8000          # GPU tier
$env:DEPLOYMENT_TIER="cpu"; .venv-ml\Scripts\python.exe -m uvicorn api.main:app --port 8000
```

The root pytest command defaults to the light suite. Pass the ML suite paths
explicitly with `.venv-ml` to run the API, encoder, reranker, and evaluation tests.

---

## Offline Pipeline (DVC — 9 stages)

`dvc.yaml` is the contract. Light stages run with `uv run`, ML stages with `.venv-ml`:

| # | Stage | Env | Command | Key output |
|---|-------|-----|---------|------------|
| 2.1 | `category_labels` | light | `uv run python -u offline/stages/category_labels.py --build-only` | `Data(amazan)/taxonomy/category_labels.parquet` |
| 2.2 | `normalize_features` | light | `uv run python -u offline/stages/normalize_features.py` | `Data(amazan)/features/{features,enriched}.parquet`, `schema.json` |
| 2.4a | `embed_text` | ML | `.venv-ml\Scripts\python.exe -u offline/stages/embed_text.py` | `Data(amazan)/embeddings/text.parquet` (1024-d BGE-M3) |
| 2.4b | `embed_images` | ML | `.venv-ml\Scripts\python.exe -u offline/stages/embed_images.py` | `Data(amazan)/embeddings/image.parquet` (512-d CLIP) + `dead_images.log` (226 partial) |
| 2.3 | `bought_together_edges` | light | `uv run python -u offline/stages/bought_together_edges.py` | `Data(amazan)/graph/bought-together-edges.parquet` + `.schema.json` |
| 2.5a | `train_gnn` | ML | `.venv-ml\Scripts\python.exe -u offline/stages/train_gnn.py` | `Data(amazan)/models/gnn-product-encoder/{model.pt,metrics.json}` |
| 2.5b | `embed_graph` | ML | `.venv-ml\Scripts\python.exe -u offline/stages/train_gnn.py --embed` | `Data(amazan)/embeddings/graph.parquet` (64-d) |
| 2.6 | `build_index` | ML | `.venv-ml\Scripts\python.exe -u offline/stages/build_index.py` | Qdrant `amazan-products` + `Data(amazan)/embeddings/index-build.stats.json` |
| 2.7 | `evaluate` | ML | `.venv-ml\Scripts\python.exe -u offline/stages/evaluate.py` | `Data(amazan)/eval/{uplift_table.parquet,uplift_table.json,eval_report.md}` |

One-time acquisitions (NOT in `dvc repro` — too big, run once via runbook):
- 72GB meta download → `offline/stages/category_labels.py` `main()` (no `--build-only`)
- Review streams → `offline/stages/acquire_reviews.py` (19 categories, ~186GB wire → per-category `(user_id, parent_asin)` parquets in `Data(amazan)/mcauley/reviews/`)
- Registry + ONNX exports → `offline/stages/register_gnn.py`, `offline/stages/export_onnx.py` (`Data(amazan)/models/onnx/{bge-m3-text.onnx,reranker-int8.onnx}`; reranker int8 gated at Pearson 1.000, bge-m3 stays fp32)

```powershell
uv run dvc status            # what is stale
uv run dvc repro             # run stale stages only (needs MinIO + Qdrant port-forwards)
uv run dvc repro <stage>     # single stage, e.g. `uv run dvc repro evaluate`
uv run dvc push / uv run dvc pull   # sync with s3://amazan-data
```

> `build_index` needs `kubectl -n amazan-infra port-forward svc/qdrant 6333:6333` (+ `6334:6334` gRPC) first. It drop+recreates the collection — idempotent.

---

## Search & Explain API (Epic 3 ✅ done)

| Endpoint | File | Behaviour |
|----------|------|-----------|
| `GET /health` | `api/main.py` | tier, per-adapter readiness (`loaded_gpu_fp16`…), `vram_bytes`, adapter classes |
| `GET /metrics` | `api/metrics.py` + instrumentator | `amazan_vram_bytes` gauge, `amazan_api_request_seconds` histogram, default HTTP metrics |
| `POST /api/v1/search` | `api/routers/search.py` | text → BGE-M3 → `text_dense` ANN → rerank top-k → confidence gate (`found` vs 8-item `shortlist`); image → CLIP → `image` ANN, no rerank (text cross-encoder can't score images); text wins if both given |
| `GET /api/v1/similar/{asin}?axis=` | `api/routers/similar.py` | `textual`→`text_dense`, `visual`→`image`, `bought-together`→`graph`; no rerank; default same-`category_id` scope (`search_all=true` disables); self excluded; `similar_link` recursion |
| `GET /api/v1/explain/{asin}?anchor_asin=&axis=` | `api/routers/explain.py` | category match, budget fit, graph-cosine, visual-cosine, rerank logit, axis-led one-line summary; `same_brand` always null (no brand column) |

Schemas: `api/schemas.py` (`SearchRequest`, `ProductOut`, `SimilarParams`, `ExplainResponse`, `SortKey`, `SimilarAxis`). DI boundary: `api/deps.py` (routers depend on ports, never adapter classes). Tier wiring: `core/adapters/registry.py` (`build_container`) — GPU = server Qdrant + cuda fp16 + rerank top-50, CPU = embedded Qdrant + cpu fp32 + top-20 (+ `onnx` backend via `SERVING_BACKEND=onnx`).

Stage the pinned BGE-M3, CLIP, and reranker files before the first run. The
default directory is `Data(amazan)/models/serving`. `SERVING_MODEL_DIR` changes it
for both staging and serving. The API can also use local Hugging Face cache
entries. Set `API_WARMUP` to `none`, `text`, `image`, or `all` in the process
environment or `core/config/.env`. With `none`, models load on the first request
that needs them. `SERVING_BACKEND=onnx` requires `DEPLOYMENT_TIER=cpu` and the
existing ONNX exports.

```powershell
.venv-ml\Scripts\python.exe -m core.config.stage_models
# needs Qdrant reachable; fails fast with CRITICAL log if not (Tier 0)
.venv-ml\Scripts\python.exe -m uvicorn api.main:app --port 8000
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/api/v1/search -H "Content-Type: application/json" -d '{"query":"walnut armchair","top_k":10}'
curl -s "http://localhost:8000/api/v1/similar/B0EXAMPLE?axis=textual&limit=5"
curl -s "http://localhost:8000/api/v1/explain/B0EXAMPLE?anchor_asin=B0ANCHOR&axis=textual"
```

---

## Python Environment

```powershell
# Sync all workspace packages (light env)
uv sync

# Run linter
uv run ruff check .

# Run tests — see "Python Environments" above for which env runs what
uv run pytest
.venv-ml\Scripts\python.exe -m pytest core/tests api/tests offline/tests -q

# Start API server locally (not in k8s) — ML env, needs Qdrant
.venv-ml\Scripts\python.exe -m uvicorn api.main:app --port 8000
```

---

## Project Structure

```
amazan/
├── core/               # Shared library
│   ├── config/         #   shared.yaml (static) + schema.py (SharedConfig) + .env (secrets, gitignored) + verify_env.py
│   ├── ports/          #   ANNPort, EncoderPort, RerankerPort ABCs (api/ depends on these only)
│   ├── adapters/       #   qdrant_ann.py, encoders.py (BGE-M3+CLIP, torch/onnx), reranker.py, registry.py (tier switch)
│   └── pyproject.toml
├── api/                # FastAPI server (hexagonal online)
│   ├── main.py         #   App factory + lifespan (probe → warmup → VRAM gauge) + /health
│   ├── deps.py         #   Port DI providers (hexagonal boundary)
│   ├── schemas.py      #   SearchRequest/Response, Similar*, Explain* pydantic models
│   ├── metrics.py      #   amazan_vram_bytes + amazan_api_request_seconds
│   ├── routers/        #   search.py (3.6+3.7), similar.py (3.8), explain.py (3.9)
│   └── pyproject.toml
├── offline/            # Pipeline stages (DVC; KFP deferred to Epic 1.6)
│   ├── stages/         #   category_labels, normalize_features, embed_text, embed_images,
│   │                   #   bought_together_edges (+acquire_reviews one-shot), train_gnn (+--embed),
│   │                   #   build_index, evaluate, export_onnx, register_gnn
│   └── pyproject.toml
├── Data(amazan)/       # DVC-tracked corpus (metadata.parquet + mcauley/ + taxonomy/ + features/ + embeddings/ + graph/ + models/ + eval/)
├── web/                # Frontend — Epic 4/5 backlog; only static HTML prototypes in web/prototypes/ today
├── deploy/             # k8s manifests (mlflow, minio-buckets) + runbook.md (Epics 1 master runbook, steps 1-10)
├── dvc.yaml / dvc.lock # 9-stage offline DAG (see "Offline Pipeline" above)
├── _bmad-output/       # Planning artifacts (epics, specs, PRDs)
│   ├── planning-artifacts/
│   └── implementation-artifacts/
├── pyproject.toml      # uv workspace root
└── README.md
```

---

## Sprint Status

See [`_bmad-output/implementation-artifacts/sprint-status.yaml`](_bmad-output/implementation-artifacts/sprint-status.yaml) for full tracking.

| Epic | Status | Stories |
|------|--------|---------|
| 1 — Infra Foundation | 🔄 in-progress (KFP/KServe 1.6 deferred) | 1.1✅ 1.2✅ 1.3✅ 1.4✅ 1.5✅ 1.6🔄 1.7✅ |
| 2 — Offline Pipeline | ✅ done | 2.1✅ 2.2✅ 2.3✅ 2.4✅ 2.5✅ 2.6✅ 2.7✅ |
| 3 — Search & Explain API | ✅ done (`p95 251ms ≤ 300ms` NFR-S1 PASS, 92 tests green) | 3.1✅ 3.2✅ 3.3✅ 3.4✅ 3.5✅ 3.6✅ 3.7✅ 3.8✅ 3.9✅ 3.10✅ |
| 4 — Search Web UI | 📋 backlog (only `web/prototypes/*.html` explorations) | 4.1-4.10 |
| 5 — The Ride | 📋 backlog | 5.1-5.5 |

---

## GPU Notes

Docker Desktop Windows doesn't expose `/dev/nvidia*` device files, so the standard k8s device plugin (`nvidia.com/gpu` resource) doesn't work. **Workaround:** pods use `runtimeClassName: nvidia` instead. CUDA works normally through Docker's GPU proxy.

```yaml
# In any GPU pod spec (not `resources.limits.nvidia.com/gpu: 1`)
spec:
  runtimeClassName: nvidia
```

---

## Development

### Starting fresh after reboot

```powershell
# 1. Start Minikube
minikube start --driver=docker --gpus nvidia

# 2. Verify pods come back
kubectl -n amazan-infra get pods
# Wait ~1-2 min, pods restart automatically

# 3. Open tunnels
kubectl -n amazan-infra port-forward svc/mlflow 5000:5000
# ... plus minio, qdrant as needed

# 4. Check everything responds
curl -s http://localhost:5000/health
```

> MLflow takes ~2-3 min on first pod start (pip install). Subsequent starts are faster.

### Adding a new story

New stories create a markdown file in `_bmad-output/implementation-artifacts/` and update `sprint-status.yaml`. See existing stories for the format.
