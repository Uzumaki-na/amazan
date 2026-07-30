---
status: done
epic: 1
story: 1.4
title: MLflow Tracking Server + DVC Remote Config
---

# Story 1.4: MLflow Tracking Server + DVC Remote Config

**Status:** in-progress
**Epic:** Epic 1 — Infra Foundation
**Dependencies:** Story 1.3 (MinIO + Postgres + Qdrant deployed)

## Summary

Deploy MLflow tracking server (Postgres-backed, MinIO artifact store), create MinIO buckets, and configure DVC remote.

## Implementation

### Step 1 — MLflow Deployment

Created `deploy/mlflow-deployment.yaml` with:
- `python:3.12-slim` image, installs `mlflow==3.14.0 psycopg2-binary boto3 minio-sdk` at startup
- Backend: Postgres (`postgres-postgresql.amazan-infra.svc.cluster.local:5432/mlflow`)
- Artifact store: `s3://amazan-mlflow/` via MinIO
- 2 uvicorn workers (reduced from default 4 to avoid OOM on 1Gi limit)
- Memory limit: 2Gi
- Credentials from k8s secrets (MinIO rootPassword, Postgres password)

**Deployed via:**
```powershell
kubectl apply -f deploy/mlflow-deployment.yaml
kubectl -n amazan-infra wait --for=condition=available deployment/mlflow --timeout=180s
```

**Verified:**
- `curl http://localhost:5000/` → 200 (MLflow UI)
- `curl http://localhost:5000/health` → 200
- `/api/2.0/mlflow/experiments/get?experiment_id=0` → Default experiment exists
- `/api/2.0/mlflow/registered-models/search` → 200 (empty)

**Note:** First startup takes ~2-3 min due to pip install. Subsequent restarts are faster if image layer is cached.

### Step 2 — MinIO Buckets

Created `deploy/minio-buckets-job.yaml` (one-shot k8s Job using `minio/mc`).

**Buckets created:**
- `amazan-data` — DVC remote, raw data artifacts
- `amazan-artifacts` — pipeline outputs (embeddings, indexes, models)
- `amazan-mlflow` — MLflow artifact store

**Deployed via:**
```powershell
kubectl apply -f deploy/minio-buckets-job.yaml
kubectl -n amazan-infra wait --for=condition=complete job/minio-buckets --timeout=60s
kubectl -n amazan-infra logs job/minio-buckets
```

### Step 3 — DVC Remote (Configured)

```bash
uv run dvc init
uv run dvc remote add -d minio s3://amazan-data
uv run dvc remote modify minio endpointurl http://minio.amazan-infra.svc.cluster.local:9000
```

**Verified:**
- `dvc remote list` → `minio s3://amazan-data (default)`
- `dvc config --list` → remote.endpointurl set to MinIO cluster-internal endpoint

DVC reads `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` from `.env` at runtime.

## Acceptance Criteria

- [x] MLflow server running on port 5000 (health check returns 200)
- [x] Default experiment exists (`experiments/get?experiment_id=0`)
- [x] MLflow experiment tracking API responds
- [x] Three S3 buckets created (amazan-data, amazan-artifacts, amazan-mlflow)
- [x] DVC remote configured pointing to `s3://amazan-data`
- [x] `.env` has `MLFLOW_TRACKING_URI=http://localhost:5000`

## Credentials

All credentials inherited from Story 1.3 via k8s secrets. MLflow deploys reads:
- `postgres-postgresql` k8s secret (key: `password`)
- `minio` k8s secret (key: `rootPassword`)