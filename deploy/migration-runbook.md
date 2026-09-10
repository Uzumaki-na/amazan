# amazan — Migration Runbook (wipe Docker / move machines)

**Purpose:** Reproduce the full minikube environment + pods + data on a wiped
or different machine, with zero unrecoverable loss.

**Core fact:** the DVC "remote" (`s3://amazan-data`) lives **inside** the
cluster it backs up (MinIO on minikube PVCs). Wiping Docker data destroys
MinIO (pushed data), Qdrant (1.36M vectors), and Postgres (MLflow DB) at once.
So the migration source of truth is **local disk + git**, not the cluster.

**Pinned versions** (captured 2026-09-10 from the live system — pin these on
rebuild): minikube `v1.38.1`, k8s `v1.35.1`, Helm `v4.2.3`, charts
`minio-5.4.0` / `postgresql-18.8.4` / `kube-prometheus-stack-87.21.0` /
`qdrant-1.18.2`, torch `2.13.0+cu126`.

---

## Phase 0 — Snapshot cluster-only state (before wipe, ~30 min)

```powershell
# 1. Commit everything. Uncommitted work is unrecoverable after a move:
#    check `git status` for modified stages, dvc.lock, docs, and .env is NEVER committed (see Phase 1).
git add -A; git commit -m "<message>"; git push

# 2. Seed the DVC remote completely (open tunnel first, keep it for step 3).
kubectl -n amazan-infra port-forward svc/minio 9000:9000
uv run dvc push          # no-op if in sync; uploads anything local-only
uv run dvc status --remote minio   # expect: "Cache and remote 'minio' are in sync."

# 3. (Optional, ~0.17 GB) MLflow run history worth keeping? Mirror just that bucket.
#    amazan-artifacts is normally empty — skip it. amazan-data is covered by Phase 1.
uv run python -c "
import boto3, pathlib
s3 = boto3.client('s3', endpoint_url='http://127.0.0.1:9000', aws_access_key_id='minioadmin', aws_secret_access_key='minioadmin')
tok = None
while True:
    kw = {'Bucket': 'amazan-mlflow'}
    if tok: kw['ContinuationToken'] = tok
    r = s3.list_objects_v2(**kw)
    for o in r.get('Contents', []):
        p = pathlib.Path('mlflow-bak') / o['Key']; p.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file('amazan-mlflow', o['Key'], str(p))
    if not r.get('IsTruncated'): break
    tok = r['NextContinuationToken']
print('mlflow bucket mirrored to mlflow-bak/')"
```

**Do NOT back up:** Qdrant (rebuilt deterministically in Phase 3), Postgres
(MLflow tracking rows only; re-created empty), `.venv/` / `.venv-ml/`
(rebuilt from specs in Phase 3).

---

## Phase 1 — Copy off-cluster (the actual backup, ~26 GB)

| Path | Size (2026-09) | Why copy (not rebuild) |
|------|---------------|------------------------|
| Project dir (git-committed + pushed) | small | code + `dvc.lock` + `dvc.yaml` + `deploy/` manifests |
| `Data(amazan)/` (entire dir) | ~13.3 GB | **critical**: DVC-tracked files (~7.1 GB, mirrors the dying MinIO) *plus* ~6 GB untracked-but-irreplaceable outputs (`models/onnx/*`, logs) that `dvc pull` can never restore |
| `core/config/.env` | tiny | gitignored secrets (MinIO/PG creds, `HF_TOKEN`) — rebuild stalls on auth without it |
| `~/.cache/huggingface` | ~12.6 GB | saves a 12 GB re-download (BGE-M3, CLIP, reranker). Skippable if bandwidth is cheap |
| `mlflow-bak/` | ~0.17 GB | only if you ran the optional mirror in Phase 0 |

---

## Phase 2 — Wipe / move, reinstall prereqs

Target machine needs: Windows 11, Docker Desktop (WSL2 backend + GPU support
enabled), `minikube v1.38.1`, `helm v4.2.3`, `uv`, **Python 3.12** (ML venv),
NVIDIA GPU (otherwise deploy the `cpu` tier), ~60 GB free.

```powershell
minikube start --driver=docker --gpus nvidia
# Then deploy/runbook.md steps 2-8 verbatim: helm install minio/postgres/qdrant,
# kubectl apply mlflow + minio-buckets-job, DVC remote config, .env in place.
kubectl -n amazan-infra port-forward svc/minio 9000:9000
uv run python core/config/verify_env.py   # 3/3 OK before proceeding
```

---

## Phase 3 — Restore data + rebuild the index

```powershell
# 1. Python envs (never copied — rebuild from specs).
uv sync
uv python install 3.12
uv venv .venv-ml --python 3.12
.venv-ml\Scripts\python.exe -m pip install "torch==2.13.0+cu126" --index-url https://download.pytorch.org/whl/cu126
# then the offline extras: transformers, FlagEmbedding, open-clip-torch,
# torch-geometric, onnxruntime-gpu, qdrant-client, ranx, mlflow, safetensors,
# faiss-cpu (full list in offline/pyproject.toml).

# 2. Restore data (copy from backup, or git clone + place Data(amazan)/ alongside).
uv run dvc status          # expect: "Data and pipelines are up to date"
uv run dvc push            # seeds the FRESH MinIO from your copied data

# 3. Rebuild Qdrant — the one thing that must recompute (allow 1-2 h, both forwards open).
kubectl -n amazan-infra port-forward svc/qdrant 6333:6333
kubectl -n amazan-infra port-forward svc/qdrant 6334:6334   # gRPC, the adapter needs it
.venv-ml\Scripts\python.exe -u offline/stages/build_index.py
# Confirm GREEN before serving (a yellow/partial index silently serves slow results):
curl.exe -s http://localhost:6333/collections/amazan-products | uv run python -c "import json,sys; d=json.load(sys.stdin)['result']; print(d['status'], d.get('indexed_vectors_count'), '/', d['points_count'])"
# want: green 1356431 / 1356431

# 4. Serve + verify.
.venv-ml\Scripts\python.exe -m uvicorn api.main:app --port 8000
curl.exe -s http://localhost:8000/health
```

---

## Keep vs lose

- Keep: all code, all DVC data, models + ONNX exports, HF weights (if
  copied), secrets, exact chart versions.
- Lose (by design): Qdrant HNSW build (recomputed), Postgres MLflow rows
  (empty DB; future runs re-log), `amazan-artifacts` (empty), Prometheus
  history.
- A migrated index is built fresh, so a stale/partial index state does NOT
  transfer — the green-check in Phase 3 guarantees a cleaner index than a
  long-running one.
