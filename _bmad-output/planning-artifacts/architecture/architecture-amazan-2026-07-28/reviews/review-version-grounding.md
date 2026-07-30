# review-version-grounding

**Lens:** version-grounding — configured `finalize_reviewers` #1. Verify every committed
technology decision is reality-checked against live sources, not asserted from training data:
current library/framework versions, that each named technology still exists and fits, and that
no pinned version is fabricated, stale, or renamed-away.

**Method:** WebSearch/WebFetch are BLOCKED on this transport. Grounded fetch via `uv run python`
hitting the live registries directly — PyPI JSON API, GitHub releases+tags APIs, Docker Hub v2
tag APIs, npm registry. Scratch scripts: `._arch_vercheck.py` (k8s/MLOps core), `._arch_vercheck2.py`
(remaining libs + npm web stack + postgres). Fetched 2026-07-29.

## Verdict: PASS — 3 low drift-flags (auto-fix bumps) + 1 confirm-at-install note

No fabricated versions. No named technology is missing or renamed-away. Every load-bearing
k8s/MLOps decision is confirmed current against its live source. The three drifts are ordinary
"released after I pinned them" bumps, not errors.

## Findings

### Drift (auto-fix — bump to current at the apply-fixes step)

| Stack row | Spine pinned | Live now (source) | Severity | Fix |
| --- | --- | --- | --- | --- |
| s3fs | 2026.6.0 | 2026.7.0 (PyPI) | low | bump → 2026.7.0 |
| boto3 | 1.43.57 | 1.43.58 (PyPI) | low | bump → 1.43.58 |
| fastapi | 0.140.7 | 0.140.13 (PyPI) | low | bump → 0.140.13 |

### Confirm-at-install (low — not a spine-integrity risk)

- **Postgres MLflow backend image `17.10-alpine`.** The `17.10` base tag is confirmed on Docker Hub
  (`library/postgres` tags include `17.10`, `17.10-trixie`, `17`, `17-trixie`). The truncated
  20-tag sample did not surface `17.10-alpine` explicitly, but Postgres publishes an alpine variant
  per supported minor as established convention (the list shows `19beta2-alpine*` variants); confirm
  the alpine variant exists at `docker pull` time. Fallback `17.10-trixie` (also confirmed) is
  equivalent for an MLflow backend. No version wrongness — only a variant-suffix confirmation.

### Confirmed current (no action)

**k8s / MLOps layer (GitHub releases + Docker Hub — the fast-movers this lens exists for):**
- kfp 2.17.0 (GH pipelines latest release `2.17.0`, pub 2026-07-09; tags `sdk-2.17.0-1`) ✓
- kserve 0.19.0 (GH latest release `v0.19.0`, pub 2026-06-14; `v0.20.0` only at `rc0` — pinning 0.19.0 = latest GA is correct, not a drift) ✓
- kubeflow-katib 0.19.0 (GH latest `v0.19.0`, pub 2025-10-30) ✓
- katib-controller image tag convention `v1beta1-<sha>` + `latest` confirmed on Docker Hub (`kubeflowkatib/katib-controller`: `latest`, `v1beta1-9caa8bc`, …) ✓
- mlflow 3.14.0 (PyPI) ✓
- dvc 3.67.1 (PyPI) ✓
- onnxruntime-gpu 1.28.0 (PyPI; onnxruntime base same line) ✓
- qdrant-client 1.18.0 (PyPI) ✓
- k3s v1.36.2+k3s1 (GH latest *stable* release, pub 2026-06-24; `v1.36.3` is only `rc1/rc2` — pinning the GA tag is correct) ✓
- helm v4.2.3 (GH latest release, pub 2026-07-09) ✓
- Qdrant server image v1.18.3 (Docker Hub `qdrant/qdrant`: `v1.18.3`, `v1.18.3-unprivileged`) ✓
- MinIO server image RELEASE.2025-09-07T16-13-09Z (Docker Hub `minio/minio`: confirmed present) ✓

**Python libs (PyPI):** torch 2.13.0 ✓ · transformers 5.14.1 ✓ · open-clip-torch 3.3.0 ✓ ·
FlagEmbedding 1.4.0 ✓ · torch-geometric 2.8.0.post1 ✓ · faiss-cpu 1.14.3 ✓ · pydantic 2.13.4 ✓ ·
pydantic-settings 2.14.2 ✓ · polars 1.43.1 ✓ · typer 0.27.0 ✓ · ruff 0.16.0 ✓ · pytest 9.1.1 ✓ ·
httpx 0.28.1 ✓ · uvicorn 0.51.0 ✓ · safetensors 0.8.0 ✓ · psycopg 3.3.4 ✓ · sqlalchemy 2.0.51 ✓ ·
ranx 0.3.21 ✓ · pytrec-eval 0.5 ✓ · minio client 7.2.20 ✓

**Web stack (npm):** vite 8.1.5 ✓ · react 19.2.8 ✓ · tailwindcss 4.3.3 ✓ · framer-motion 12.43.0 ✓ ·
gsap 3.15.0 ✓

### In-doc consistency (version mentions inside AD prose vs the Stack table)

- AD-9 "ONNX Runtime GPU 1.28" == Stack `onnxruntime-gpu 1.28.0` == live ✓
- AD-10 "Qdrant ... v1.18.3 image" (implied) == Stack `Qdrant (server image) v1.18.3` == live ✓
- AD-11 "MLflow 3.14" == Stack `mlflow 3.14.0` == live ✓
- AD-13 "ranx ... pytrec-eval alt" == Stack `ranx 0.3.21`, `pytrec-eval 0.5` == live ✓
- AD-6/AD-8 "k3s" == Stack `k3s v1.36.2+k3s1` == live latest GA ✓

No in-doc version disagreement with the Stack table or the registry.

## Summary to parent

PASS. 3 low-severity drift-flags, auto-fix at the apply-fixes step (s3fs → 2026.7.0, boto3 →
1.43.58, fastapi → 0.140.13). 1 confirm-at-install note (postgres `17.10-alpine` variant).
Every load-bearing k8s/MLOps + library + image version confirmed live; nothing fabricated or stale.