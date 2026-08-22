# amazan — Epic 1 Master Runbook

**Purpose:** Deploy the complete infra foundation on a Windows 11 laptop with
Minikube and NVIDIA GPU (RTX 4050). Run these steps in order.

**Pattern:** Each step gives you the command, what it does, and the success
signal. Run it, confirm it works, then move to the next.

---

## Prerequisites

| Tool | Version | How to check |
|------|---------|-------------|
| Windows 11 | 25H2+ | `winver` |
| Docker Desktop | latest (WSL2 backend) | `docker info` |
| Minikube | 1.38.1+ | `minikube version` |
| Helm | 4.2.3+ | `helm version` |
| uv | 0.11.24+ | `uv version` |
| Python | 3.12+ | `python --version` |

[Docker Desktop GPU support](https://docs.docker.com/desktop/gpu/) must be enabled.

---

## Step 1: Start the cluster

```powershell
minikube start --driver=docker --gpus nvidia
```

**What it does:** Creates a single-node Kubernetes cluster in a Docker container
with NVIDIA GPU passthrough via Docker's CUDA proxy.

**Success signal:**
```powershell
kubectl get nodes
# → NAME       STATUS   ROLES           AGE
# → minikube   Ready    control-plane   ...

kubectl get pods -A
# → All system pods Running (coredns, etcd, kube-apiserver, ...)
```

**Report back:** `kubectl get nodes && kubectl get pods -A | Select-String Running`

---

## Step 2: Create namespace and deploy MinIO

```powershell
kubectl create namespace amazan-infra

helm repo add minio https://charts.min.io/
helm repo update
helm install minio minio/minio `
  --namespace amazan-infra `
  --set mode=standalone `
  --set rootUser=minioadmin,rootPassword=minioadmin `
  --set persistence.size=20Gi `
  --set resources.requests.memory=2Gi
```

**What it does:** Deploys MinIO (S3-compatible object storage) as a single pod.
`mode=standalone` is required — the default distributed mode tries to create 16
pods and fails on a single-node cluster.

**Success signal:**
```powershell
kubectl -n amazan-infra wait --for=condition=available deployment/minio --timeout=120s
kubectl -n amazan-infra get pods
# → minio-*    1/1     Running
```

**Verify:**
```powershell
kubectl -n amazan-infra port-forward svc/minio 9000:9000 &
curl -s http://localhost:9000/minio/health/live
# → {"status":"alive"}
```

**Report back:** `curl -s http://localhost:9000/minio/health/live`

---

## Step 3: Deploy Postgres

```powershell
helm install postgres oci://registry-1.docker.io/bitnamicharts/postgresql `
  --namespace amazan-infra `
  --set auth.database=mlflow `
  --set auth.username=mlflow `
  --set auth.password=pgpass `
  --set persistence.size=10Gi `
  --set primary.resources.requests.memory=1Gi
```

**What it does:** Deploys PostgreSQL as the MLflow tracking backend.
Password stored as literal string `pgpass` (dev only — the PowerShell
`$pgpass` variable doesn't expand in this context).

**Success signal:**
```powershell
kubectl -n amazan-infra wait --for=condition=ready pod -l app.kubernetes.io/name=postgresql --timeout=120s
kubectl -n amazan-infra get pods
# → postgres-postgresql-0    1/1     Running
```

**Verify:**
```powershell
kubectl -n amazan-infra run pg-test --rm -it --restart=Never `
  --image bitnami/postgresql:latest --env="PGPASSWORD=pgpass" `
  --command -- psql --host postgres-postgresql -U mlflow -d mlflow -c "SELECT 1;"
# →  ?column?
# → ---------
# →        1
```

**Report back:** `kubectl -n amazan-infra get pods -l app.kubernetes.io/name=postgresql`

---

## Step 4: Deploy Qdrant

```powershell
helm repo add qdrant https://qdrant.github.io/qdrant-helm
helm repo update
helm install qdrant qdrant/qdrant `
  --namespace amazan-infra `
  --set resources.requests.memory=4Gi `
  --set persistence.size=10Gi
```

**What it does:** Deploys Qdrant vector database for ANN search indexes.
Configured as single-node dev instance.

**Success signal:**
```powershell
kubectl -n amazan-infra wait --for=condition=available deployment/qdrant --timeout=120s
kubectl -n amazan-infra get pods
# → qdrant-0    1/1     Running
```

**Verify:**
```powershell
kubectl -n amazan-infra port-forward svc/qdrant 6333:6333 &
curl -s http://localhost:6333/collections
# → {"result":{"collections":[]},"status":"ok"}
```

**Report back:** `kubectl -n amazan-infra get pods`

---

## Step 5: Deploy MLflow

```powershell
kubectl apply -f deploy/mlflow-deployment.yaml
```

**What it does:** Deploys MLflow tracking server (Postgres-backed, MinIO
artifact store). Custom image based on `python:3.12-slim` with MLflow 3.14.0
installed at pod start. 2 uvicorn workers (4 caused OOM on 2Gi limit).

**Success signal:**
```powershell
kubectl -n amazan-infra wait --for=condition=available deployment/mlflow --timeout=180s
kubectl -n amazan-infra get pods
# → mlflow-*    1/1     Running
```

**Verify (takes ~2-3 min for pip install on first start):**
```powershell
kubectl -n amazan-infra port-forward svc/mlflow 5000:5000 &
curl -s http://localhost:5000/health
# → OK

curl -s "http://localhost:5000/api/2.0/mlflow/experiments/get?experiment_id=0"
# → {"experiment":{"experiment_id":"0","name":"Default",...}}
```

> **Note:** `/api/2.0/mlflow/experiments/list` was removed in MLflow 3.14.0.
> Use `get?experiment_id=0` instead.

**Report back:** `curl -s http://localhost:5000/health`

---

## Step 6: Create MinIO buckets

```powershell
kubectl apply -f deploy/minio-buckets-job.yaml
```

**What it does:** One-shot Job that creates the three required buckets in
MinIO: `amazan-data` (DVC remote), `amazan-artifacts` (pipeline outputs),
`amazan-mlflow` (MLflow artifact store).

**Success signal:**
```powershell
kubectl -n amazan-infra get pods
# → minio-buckets-*    0/1     Completed
kubectl -n amazan-infra logs job/minio-buckets
# → ... amazan-artifacts/  amazan-data/  amazan-mlflow/
```

**Verify:**
```powershell
kubectl -n amazan-infra port-forward svc/minio 9000:9000 &
curl -s http://localhost:9000/minio/health/live
# MinIO API access for bucket listing requires mc client or SDK
```

**Report back:** `kubectl -n amazan-infra logs job/minio-buckets | tail -3`

---

## Step 7: Configure DVC

```powershell
# cd to project root (if not already there)
uv run dvc remote add -d minio s3://amazan-data
uv run dvc remote modify minio endpointurl http://minio.amazan-infra.svc.cluster.local:9000
```

**What it does:** Configures DVC with MinIO as the default remote for data
versioning. Credentials are read from `.env` at runtime
(`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`).

**Success signal:**
```powershell
uv run dvc remote list
# → minio   s3://amazan-data   (default)

uv run dvc config --list
# → ... remote.minio.url=s3://amazan-data
```

**Report back:** `uv run dvc remote list`

---

## Step 8: Configure .env

```powershell
# Copy and fill from template
copy core\config\.env.example core\config\.env
# Then edit core\.env with actual values:
#   MINIO_ROOT_PASSWORD=minioadmin
#   PG_PASSWORD=pgpass
#   MLFLOW_TRACKING_URI=http://localhost:5000
#   QDRANT_URL=http://localhost:6333
#   HF_TOKEN=<your-token>   (optional, for gated models)
```

**What it does:** Creates the environment file with all service credentials.
`.env` is gitignored — never committed.

**Verify connectivity:**
```powershell
uv run python core/config/verify_env.py
# → Pings MinIO, Qdrant, MLflow — all should return OK
```

**Report back:** `uv run python core/config/verify_env.py`

---

## Step 9: Deploy Prometheus + Grafana

```powershell
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update
helm install prometheus prometheus-community/kube-prometheus-stack `
  --namespace monitoring --create-namespace `
  --set grafana.adminPassword=admin `
  --set prometheus.prometheusSpec.resources.requests.memory=1Gi `
  --set alertmanager.enabled=false `
  --set grafana.resources.requests.memory=256Mi
```

**What it does:** Deploys Prometheus + Grafana observability stack.
Alertmanager disabled to save ~500MB RAM in dev.

**Success signal:**
```powershell
kubectl -n monitoring get pods
# → prometheus-grafana-*                      3/3 Running
# → prometheus-kube-prometheus-operator-*     1/1 Running
# → prometheus-kube-state-metrics-*           1/1 Running
# → prometheus-prometheus-kube-prometheus-prometheus-0  2/2 Running
# → prometheus-prometheus-node-exporter-*     1/1 Running
```

**Verify:**
```powershell
kubectl -n monitoring port-forward svc/prometheus-grafana 3000:80 &
# Open http://localhost:3000  (admin / admin)
```

**Report back:** `kubectl -n monitoring get pods`

---

## Step 10 (deferred): KFP + KServe

**KFP (Kubeflow Pipelines):** Deploy when starting Epic 2 (Offline Pipeline).
Standalone v2 via kustomize:
```powershell
kubectl apply -k "github.com/kubeflow/pipelines//manifests/kustomize/cluster-scoped-resources?ref=2.17.0"
kubectl wait --for=condition=established crd --all --timeout=60s
kubectl apply -k "github.com/kubeflow/pipelines//manifests/kustomize/env/platform-agnostic-pns?ref=2.17.0"
```

**KServe (RAW mode):** Deploy when starting Epic 3 (Search API).
```powershell
helm repo add kserve https://kserve.github.io/helm-charts
helm repo update
helm install kserve kserve/kserve `
  --namespace kserve --create-namespace `
  --set kserve.controller.deploymentMode=RAW_DEPLOYMENT `
  --set kserve.modelagent.enabled=false
```

---

## Quick Reference

### Port-forward tunnels (one terminal per service)

```powershell
kubectl -n amazan-infra port-forward svc/minio 9000:9000
kubectl -n amazan-infra port-forward svc/postgres-postgresql 5432:5432
kubectl -n amazan-infra port-forward svc/mlflow 5000:5000
kubectl -n amazan-infra port-forward svc/qdrant 6333:6333
kubectl -n amazan-infra port-forward svc/qdrant 6334:6334   # gRPC — API ANN search (prefer_grpc)
kubectl -n amazan-infra port-forward pod/minio-<NAME> 9001:9001   # MinIO UI
kubectl -n monitoring port-forward svc/prometheus-grafana 3000:80  # Grafana
```

### Service restarts

```powershell
kubectl -n amazan-infra rollout restart deployment/<name>        # restart a pod
kubectl -n amazan-infra logs deployment/<name> --tail=50 -f      # tail logs
kubectl -n amazan-infra describe pod -l app=<name>               # debug failures
kubectl delete job minio-buckets -n amazan-infra                 # re-run bucket job
kubectl apply -f deploy/minio-buckets-job.yaml
```

### Starting fresh after reboot

```powershell
minikube start --driver=docker --gpus nvidia
# Wait ~1-2 min for pods to restart automatically
kubectl -n amazan-infra get pods          # should all be Running
kubectl -n monitoring get pods            # should all be Running
```

### Credentials

| Service | Username | Password | Notes |
|---------|----------|----------|-------|
| MinIO (S3) | `minioadmin` | `minioadmin` | Port 9000 |
| MinIO (Console) | `minioadmin` | `minioadmin` | Port 9001 (pod direct) |
| Postgres | `mlflow` | `pgpass` | DB: mlflow |
| Grafana | `admin` | `admin` | Port 3000 |
| MLflow | — | — | No auth (dev) |
| Qdrant | — | — | No auth (dev) |