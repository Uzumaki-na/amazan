---
status: done
epic: 1
story: 1.3
title: Core Services — MinIO, Postgres, Qdrant
---

# Story 1.3: Core Services — MinIO, Postgres, Qdrant

**Status:** ready-for-dev
**Epic:** Epic 1 — Infra Foundation
**Dependencies:** Story 1.2 (k3s/Minikube cluster running)

## Summary

Deploy three backing services via Helm on the k8s cluster:

| Service | Purpose | Port |
|---------|---------|------|
| **MinIO** | S3-compatible object storage (artifacts, data, MLflow) | 9000 |
| **Postgres** | MLflow tracking backend database | 5432 |
| **Qdrant** | Vector ANN index (product embeddings) | 6333 |

## Runbook

### Step 1: Create namespace

```bash
kubectl create namespace amazan-infra
```

### Step 2: Deploy MinIO

```bash
helm repo add minio https://charts.min.io/
helm repo update
helm install minio minio/minio \
  --namespace amazan-infra \
  --set persistence.size=20Gi \
  --set resources.requests.memory=2Gi \
  --set resources.requests.cpu=500m \
  --set rootUser=minioadmin,rootPassword=$(openssl rand -base64 32)
```

**Success signal:**
```bash
kubectl -n amazan-infra wait --for=condition=available deployment/minio --timeout=120s
kubectl -n amazan-infra get pods -l app=minio
```

**Note:** Save the generated `rootPassword` — you'll need it for `.env` in Story 1.5.

### Step 3: Verify MinIO

```bash
kubectl -n amazan-infra port-forward svc/minio 9000:9000 &
```

Open [http://localhost:9000](http://localhost:9000) — MinIO console loads. Login: `minioadmin` / `<password-from-helm>`.

### Step 4: Deploy Postgres

```bash
helm install postgres oci://registry-1.docker.io/bitnamicharts/postgresql \
  --namespace amazan-infra \
  --set auth.database=mlflow \
  --set auth.username=mlflow \
  --set auth.password=$(openssl rand -base64 24) \
  --set persistence.size=10Gi \
  --set primary.resources.requests.memory=1Gi
```

**Success signal:**
```bash
kubectl -n amazan-infra wait --for=condition=ready pod -l app.kubernetes.io/name=postgresql --timeout=120s
kubectl -n amazan-infra exec deployment/postgresql -- psql -U mlflow -d mlflow -c '\l'
```

Expect: `mlflow` database listed.

**Note:** Save the generated `auth.password` for `.env`.

### Step 5: Deploy Qdrant

```bash
helm repo add qdrant https://qdrant.github.io/qdrant-helm
helm repo update
helm install qdrant qdrant/qdrant \
  --namespace amazan-infra \
  --set resources.requests.memory=4Gi \
  --set persistence.size=10Gi
```

**Success signal:**
```bash
kubectl -n amazan-infra wait --for=condition=available deployment/qdrant --timeout=120s
kubectl -n amazan-infra port-forward svc/qdrant 6333:6333 &
curl http://localhost:6333/collections
```

Expect: `{"result":{"collections":[]}}` — Qdrant is alive with no collections yet.

## Acceptance Criteria

- [ ] `kubectl -n amazan-infra get pods` shows `minio-*`, `postgresql-*`, `qdrant-*` all `Running`
- [ ] MinIO reachable at port 9000 (S3 API responds)
- [ ] Postgres reachable, `mlflow` database exists
- [ ] Qdrant REST API responds at port 6333 (`GET /collections` returns empty list)

## Credentials to Save

| Variable | Source | Used In |
|----------|--------|---------|
| `MINIO_ROOT_PASSWORD` | `helm install minio` output | Story 1.5 `.env` |
| `PG_PASSWORD` | `helm install postgres` output | Story 1.5 `.env` |
