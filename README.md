# amazan

Multimodal product search & recommendation demo — 1.36M Amazon products on a laptop.

Query by text or image, switch between similarity axes (Visual / Textual / Bought-together), get human-legible explanations. One laptop (RTX 4050 6GB), one command to start.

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

## Python Environment

```powershell
# Sync all workspace packages
uv sync

# Run linter
uv run ruff check .

# Run tests
uv run pytest

# Start API server locally (not in k8s)
uv run -m api.main
```

---

## Project Structure

```
amazan/
├── core/               # Shared library
│   ├── config/         #   shared.yaml + SharedConfig pydantic model
│   ├── ports/          #   ANNPort, EncoderPort, RerankerPort ABCs
│   └── pyproject.toml
├── api/                # FastAPI server (hexagonal online)
│   ├── main.py         #   App entry + /health
│   ├── routers/        #   Endpoints
│   └── pyproject.toml
├── offline/            # Pipeline stages (KFP + DVC)
│   ├── stages/
│   └── pyproject.toml
├── web/                # Frontend (React + Vite + Tailwind)
├── deploy/             # k8s manifests + HF Spaces config
│   ├── mlflow-deployment.yaml
│   ├── minio-buckets-job.yaml
│   ├── hf-spaces/      # CPU-only deployment for HuggingFace Spaces
│   └── runbook.md      # Epic 1 master runbook (setup steps 1-10)
├── charts/             # Helm charts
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
| 1 — Infra Foundation | ✅ done | 1.1✅ 1.2✅ 1.3✅ 1.4✅ 1.5✅ 1.6🔄 1.7✅ |
| 2 — Offline Pipeline | 📋 backlog | 2.1-2.7 |
| 3 — Search & Explain API | 📋 backlog | 3.1-3.10 |
| 4 — Search Web UI | 📋 backlog | 4.1-4.10 |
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