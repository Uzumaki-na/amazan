# Amazan

Search 1,356,431 products by text, image, or both on an RTX 4050 laptop. Explore substitutes and complementary products, inspect ranking evidence, and reproduce the results locally.

## Explore a real model prediction

Run `docker compose up --build --wait` and open [the trained example](http://127.0.0.1:8000/showcase/P00018?budget_cents=9000).
Compare the top ten with the text-only order, then change the illustrative budget.
[Browse 576 anchors](http://127.0.0.1:8000/showcase/anchors) across 18 categories.
The [overview](http://127.0.0.1:8000/showcase) describes the features and model hashes.

These are frozen outputs of the listwise model on the full graph. Public codes
replace product IDs. Prices are synthetic. The comparison sorts the retained
candidate pool by text similarity and does not measure held-out accuracy.
Regenerate from the local compiled partner index with
`python -m offline.stages.showcase`. The exporter checks graph, model and
table hashes and excludes observed partners. [Evaluation](benchmarks/README.md)
uses a separate training-only graph.

## Try the backend

[Azure student deployment notes](deploy/azure-student.md) cover the tested CPU limits, budget, and public release checks.

Run `docker compose up --build --wait` and open [the examples](http://127.0.0.1:8000/demo)
or [the API docs](http://127.0.0.1:8000/docs). Stop with `docker compose down`.
The first build fetches dependencies. The separate /api/v1 sandbox runs offline on CPU with 12 synthetic
products, in-memory Qdrant, SQLite FTS5 and a small graph. It uses title tokens and
mean RGB colors. Upload images as base64. Remote URLs and trained partner models
require the full service. No local catalog, credentials or model files enter the build.

```bash
curl 'http://127.0.0.1:8000/api/v1/similar/CAMERA01?axis=bought-together&unseen_only=true'
curl 'http://127.0.0.1:8000/api/v1/bundle/CAMERA01?budget_cents=9000'
```

For a prepared full catalog, run `powershell -ExecutionPolicy Bypass -File scripts/local.ps1`.
The launcher checks CUDA, starts the existing Minikube profile, waits for a populated collection,
checks gRPC and starts the API on loopback port 8765. Use `-CheckOnly` to check the vector schema and report available indexes without
loading the models or binding the API port. Add `-RequirePartners` to fail if the
compiled index is missing or does not match the graph and checkpoint.
See [the benchmark guide](benchmarks/README.md#compiled-partner-ranking) for optional indexes.

## Shopping search

Send `{"query":"waterproof hiking gloves","title_model":true}` to `POST /api/v1/search` to
rank dense and lexical candidates with a small CPU model. It uses title terms, numbers,
phrases and character overlap. It needs the local title index. The default stays unchanged.

Amazon Science's [ESCI dataset](https://github.com/amazon-science/esci-data) supplied
human judgments for 280,263 US query-product pairs in this catalog. In 4,951 mixed
test pools, the [title model](benchmarks/esci-rank.json) ranked an exact match first
**71.6%** of the time, compared with **68.0%** for word coverage. The
[verified BGE reranker](benchmarks/esci.json) reached **76.2%** on those same pools. These are conditional
ranking scores. The live API also has to retrieve the right candidates.

## Discovery API

An [optional category-specific index](benchmarks/README.md#adaptive-partner-ranking)
improved nDCG@10 from 0.04369 to 0.04416 on 15,000 additional products. Wider
retrieval alone achieved 0.04408 and the highest Recall@100 in this comparison.
The original index remains the default.

- `GET /api/v1/similar/B000EVU89I?axis=bought-together&partner_model=listwise` retrieves previously unseen partners from a compiled top-100 list. On 8,000 additional anchors this improved nDCG@10 by **18.4%** over pairwise ranking with the same exclusions. Two local HTTP runs at concurrency 10 measured **17.5x and 15.5x** the pairwise throughput for anchors with graph history. [Methods, uncertainty and limits](benchmarks/README.md#compiled-partner-ranking).

- `GET /api/v1/similar/{asin}?axis=bought-together&learned=true&unseen_only=true` excludes previously observed partners of this anchor before ranking. This uses the local co-occurrence graph. It has no access to a shopper's history. See the [discovery benchmark](benchmarks/README.md#unseen-partner-discovery).
- `GET /api/v1/similar/{asin}?axis=bought-together&learned=true&diversity=0.5` uses the optional pairwise model and discounts repeat categories. Set diversity from 0 to 1. The default keeps the original order.
- `GET /api/v1/bundle/{asin}?budget_cents=10000&max_items=3` picks up to three add-ons from distinct leaf categories under an estimated $100. The anchor is excluded. Products require a usable price. Compatibility is unverified.

For a known product name, try `{"query":"mechanical keyboard","title_lookup":true}` on `POST /api/v1/search`. This opt-in mode combines phrase search, BM25 and vector retrieval. On [240 fresh title fragments](benchmarks/fresh-lookup.json), it recovered the source product first in **74.6%** of queries and in the top ten in **95.8%**. The previous dense plus BM25 policy scored 53.3% and 87.5% on those same queries. The benchmark tests catalog lookup. See the [human-judged shopping benchmark](benchmarks/README.md#shopping-query-relevance) for a separate test of ranking.

## Measured results

[Pairwise ranking](benchmarks/ranking.json) improved nDCG@10 from 0.02873 to **0.03455** (+20.3%) and Recall@10 from 0.02702 to **0.03778** (+39.8%) on the same 2,000 queries. The model learns from validation pairs using train-only graph features. It remains opt-in. Test queries come from a historical holdout previously used for development.


The current recommendation policy combines semantic retrieval, two-hop review co-occurrence and GraphSAGE scores within a shared model partition. On [2,000 test products](benchmarks/test.json) it improved nDCG@10 by **7.1% over two-hop retrieval** and preserved dense retrieval for cold starts.

| Train-only retrieval | nDCG@10 | Recall@10 | Recall@100 |
| --- | ---: | ---: | ---: |
| Dense text | 0.01217 | 0.01518 | 0.04639 |
| Two-hop graph | 0.02682 | 0.02345 | 0.10053 |
| Hybrid without GraphSAGE | 0.02830 | 0.02543 | 0.11167 |
| Hybrid | **0.02873** | **0.02702** | **0.12146** |

The paired 95% interval for the hybrid gain over two-hop retrieval was [+0.00074, +0.00325]. The incremental effect of GraphSAGE was inconclusive on this split. These are offline partner rankings. The original development benchmark covered the combined held-out population before the validation/test subdivision.

At concurrency 10, [distinct title fragments with rerank depth 8](benchmarks/http-unique-8.json)
reached 357 ms p95. [Title lookup](benchmarks/http-unique-lookup.json) reached 589 ms p95
and recovered the source product in the top ten on 295 of 300 probes overall.
[Repeated text searches at default depth](benchmarks/http-repeated.json) reached
598 ms p95. These local measurements include HTTP and Minikube. Full-catalog recall on general shopping queries remains unmeasured.

**[Benchmark methods, reproduction and limitations](benchmarks/README.md)**

## Run the prepared local stack

On Windows with Docker running, the existing Minikube infrastructure, the populated Qdrant collection, local artifacts and the CUDA ML environment, run the following from the project root.

```powershell
.\scripts\local.ps1 -CheckOnly
.\scripts\local.ps1
```

The launcher checks CUDA and both Qdrant transports, opens a loopback tunnel if needed, and starts the API on [localhost:8765](http://127.0.0.1:8765/docs). It preserves the existing collection. The server and its own tunnel stop together. The cluster stays available. See the prerequisites below for the underlying infrastructure.

```powershell
$base = "http://127.0.0.1:8765"
Invoke-RestMethod "$base/api/v1/search" -Method Post -ContentType application/json -Body '{"query":"mechanical keyboard","lexical":true,"rerank_k":8}'
Invoke-RestMethod "$base/api/v1/similar/B000EVU89I?axis=bought-together&limit=5"
```

The optional lexical index is built by `uv run python -m offline.stages.lexical`. Check `/health` for lexical and two-hop availability. See [the evaluation guide](benchmarks/README.md) for running the live smoke test.

## Earlier index and retrieval experiments

These historical measurements predate the new split and serving policy. The large artifacts linked here are local DVC outputs. The current portable reports are under [benchmarks](benchmarks/).

- **Index & Corpus ([`amazan-live`](benchmarks/full-index.json)):** `1,356,431` products across `19` categories (`1,356,431` text `1024-d` + `1,356,205` image `512-d` + `1,356,431` graph `64-d` = `4,069,067` HNSW-indexed `float16` vectors in Qdrant, `status=green`, `8` segments, `4.04 GiB` raw vectors / ~`5.8 GiB` on-disk).
- **HNSW Quality & Filter Speed ([`Data(amazan)/eval/hnsw_recall_bench.json`](Data(amazan)/eval/hnsw_recall_bench.json), 50 queries, `ef_search=256` vs exact brute-force):** mean **`recall@10 = 0.9920`** (`p10 1.00`, `min 0.90`, NFR `≥ 0.95` PASS); Qdrant warm `p50 10.69 ms` / `p95 64.95 ms`; cold `p50 98.60 ms` / `p95 442.78 ms`; `isBestSeller=true` exact count (`7,712`) **`99.43 ms`**.
- **Retrieval Quality — User-Held-Out Leak-Free Split ([`Data(amazan)/eval/eval_report.md`](Data(amazan)/eval/eval_report.md), `2,000` sampled queries: `1,861` in-train, `139` cold-start; `train`-only GNN message passing, top-50 pool):**
  - `1. Lexical TF-IDF Baseline`: `0.0128` nDCG@10 | `0.0148` Recall@10 | `0.0245` MRR@10
  - `2. Dense (BGE-M3 1024-d)`: `0.0152` nDCG@10 (`+18.9%` vs TF-IDF, 95% CI `[+0.0005, +0.0044]`, `p=0.0180`) | `0.0178` Recall@10 | `0.0282` MRR@10
  - `3. Dense + Rerank (BGE-Reranker-v2-M3)`: `0.0058` nDCG@10 (`-62.1%` vs Dense) | `0.0069` Recall@10 | `0.0116` MRR@10
  - `4. Dense + GNN (GraphSAGE Fusion, cold-start guarded)`: **`0.0215` nDCG@10 (`+68.5%` vs TF-IDF, `p=0.0000` vs Dense & TF-IDF)** | **`0.0221` Recall@10** | **`0.0424` MRR@10** *(cold-start slice preserved at `0.0324`, 0% regression)*
  - `5. Dense + GNN + Rerank`: `0.0074` nDCG@10 (`-65.4%` vs Stage 4) | `0.0091` Recall@10 | `0.0147` MRR@10 *(relevance cross-encoder demotes complementary co-purchase items, validating why `/api/v1/similar?axis=bought-together` skips reranking)*
  - *Non-neural 2-hop graph baselines (undirected train graph):* Common Neighbors `0.0366` nDCG@10 (`0.0242` Recall@10, `0.0822` MRR@10) | Adamic-Adar `0.0377` nDCG@10 (`0.0259` Recall@10, `0.0837` MRR@10)
- **Serving Latency ([`Data(amazan)/eval/latency_bench.json`](Data(amazan)/eval/latency_bench.json), `k3s-gpu`, RTX 4050 6 GB, 20 unique queries):**
  - Warm (`N=100`): `min 90.48 ms` | `p50 141.67 ms` | **`p95 157.53 ms`** (`≤ 300 ms` NFR-S1 PASS) | `p99 165.83 ms` | `max 170.28 ms` | `2,504.0 MiB` VRAM reserved.
  - Cold (`N=20` unseen): `min 195.62 ms` | `p50 244.30 ms` | **`p95 287.46 ms`** | `max 398.17 ms`.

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
kubectl -n amazan-infra port-forward svc/qdrant 6333:6333 6334:6334
```

Each in its own terminal, or use `Start-Process` / `&` (PowerShell 7+):
```powershell
Start-Process powershell -ArgumentList "-NoExit kubectl -n amazan-infra port-forward svc/minio 9000:9000"
Start-Process powershell -ArgumentList "-NoExit kubectl -n amazan-infra port-forward svc/mlflow 5000:5000"
Start-Process powershell -ArgumentList "-NoExit kubectl -n amazan-infra port-forward svc/qdrant 6333:6333 6334:6334"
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
│ 6 ports  │     │ 14 stages│     │ SPA      │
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
uv run python -m core.config.verify_env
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
uv run pytest                                  # CPU and embedded Qdrant tests
uv run python -m core.config.verify_env

# ML env — always via explicit path, never `uv run`
.venv-ml\Scripts\python.exe -m core.config.stage_models
.venv-ml\Scripts\python.exe -m pytest core/tests api/tests offline/tests -q
.venv-ml\Scripts\python.exe -m uvicorn api.main:app --port 8000          # GPU tier
$env:DEPLOYMENT_TIER="cpu"; .venv-ml\Scripts\python.exe -m uvicorn api.main:app --port 8000
```

Pytest discovers core, API and offline tests from the root. The light environment skips tests requiring model weights and optional ML libraries. Run the same command under `.venv-ml` for the full suite.

---

## Offline Pipeline (DVC — 14 stages)

`dvc.yaml` is the contract. Light stages run with `uv run`, ML stages with `.venv-ml`:

| # | Stage | Env | Command | Key output |
|---|-------|-----|---------|------------|
| 2.1 | `category_labels` | light | `uv run python -u offline/stages/category_labels.py --build-only` | `Data(amazan)/taxonomy/category_labels.parquet` |
| 2.2 | `normalize_features` | light | `uv run python -u offline/stages/normalize_features.py` | `Data(amazan)/features/{features,enriched}.parquet`, `schema.json` |
| 2.4a | `embed_text` | ML | `.venv-ml\Scripts\python.exe -u offline/stages/embed_text.py` | `Data(amazan)/embeddings/text.parquet` (1024-d BGE-M3) |
| 2.4b | `embed_images` | ML | `.venv-ml\Scripts\python.exe -u offline/stages/embed_images.py` | `Data(amazan)/embeddings/image.parquet` (512-d CLIP) + `dead_images.log` (226 partial) |
| 2.3 | `bought_together_edges` | light | `uv run python -u offline/stages/bought_together_edges.py` | `Data(amazan)/graph/bought-together-edges.parquet` + `.schema.json` |
| Local | `validation_split` | light | `uv run python -m offline.stages.validation_split` | train, validation and test in `edges-v2.parquet` |
| Local | `neighbors@train`, `neighbors@full` | light | `uv run python -m offline.stages.neighbors --split train` then repeat with `full` | compact graph indexes |
| Local | `lexical` | light | `uv run python -m offline.stages.lexical` | SQLite FTS5 title index |
| 2.5a | `train_gnn` | ML | `.venv-ml\Scripts\python.exe -u offline/stages/train_gnn.py` | `Data(amazan)/models/gnn-product-encoder/{model.pt,metrics.json}` |
| 2.5b | `embed_graph` | ML | `.venv-ml\Scripts\python.exe -u offline/stages/train_gnn.py --embed` | `Data(amazan)/embeddings/graph.parquet` (64-d) |
| 2.5c | `embed_graph_train_only` | ML | `.venv-ml\Scripts\python.exe -u offline/stages/train_gnn.py --embed-train-only` | `Data(amazan)/embeddings/graph_train_only.parquet` (leak-free eval) |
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

> Before rebuilding, set `AMAZAN_BUILD_COLLECTION` to a fresh name. The builder refuses to overwrite an existing collection. See [safe index replacement](benchmarks/README.md#safe-index-replacement).

---

## Search & Explain API (Epic 3 ✅ done)

| Endpoint | File | Behaviour |
|----------|------|-----------|
| `GET /health` | `api/main.py` | tier, per-adapter readiness (`loaded_gpu_fp16`…), `vram_bytes`, adapter classes |
| `GET /metrics` | `api/metrics.py` + instrumentator | `amazan_vram_bytes` gauge, `amazan_api_request_seconds` histogram, default HTTP metrics |
| `POST /api/v1/search` | `api/routers/search.py` | Text with optional BM25 and reranking budget, image similarity, or weighted joint search |
| `GET /api/v1/similar/{asin}?axis=` | `api/routers/similar.py` | Textual and visual default to same category. Bought-together searches across categories. Explicit filters and sort survive recursion. |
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
├── dvc.yaml / dvc.lock # 10-stage offline DAG (see "Offline Pipeline" above)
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
| 3 — Search & Explain API | ✅ done (`p95 157.53ms ≤ 300ms` NFR-S1 PASS, `recall@10 0.9920`, 102 tests green) | 3.1✅ 3.2✅ 3.3✅ 3.4✅ 3.5✅ 3.6✅ 3.7✅ 3.8✅ 3.9✅ 3.10✅ |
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
