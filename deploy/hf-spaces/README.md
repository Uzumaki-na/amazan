# amazan on HuggingFace Spaces (Tier 1 — CPU)

Deploy the amazan search API on HF Spaces with CPU-only inference.
Used for portfolio / demo — not production.

## When to use this

- You want a live demo link to share (not just a local cluster)
- The full GPU stack (Tier 0) runs on your laptop; HF Spaces is the
  always-on public face
- Latency will be higher (CPU inference, Qdrant embedded) — that's expected

## Prerequisites

- [Built Qdrant index](https://github.com/your-org/amazan) from Story 2.6
- Docker image pushed to Docker Hub / GHCR
- [HuggingFace account](https://huggingface.co/join)

## Quick Deploy

### Option A: Docker Space (recommended)

1. **Build the image**

   ```bash
   docker build -t your-org/amazan-hf:latest -f deploy/hf-spaces/Dockerfile .
   docker push your-org/amazan-hf:latest
   ```

2. **Create Space**
   - Go to https://huggingface.co/new-space
   - Name: `amazan-search`
   - License: MIT
   - Space SDK: **Docker**
   - Dockerfile path: `deploy/hf-spaces/Dockerfile`
   - Set env var: `DEPLOYMENT_TIER=hf-spaces-cpu`

3. **Push** — HF builds and deploys automatically

### Option B: Static files Space

1. Copy the entire repo to a HF Space (Git-based)
2. `deploy/hf-spaces/Dockerfile` is auto-detected
3. Add `QDRANT_URL` secret pointing to a reachable Qdrant instance
   (or bake the snapshot into the image for embedded mode)

## Environment Variables

| Variable | Required | Default | Notes |
|----------|----------|---------|-------|
| `DEPLOYMENT_TIER` | Yes | — | Must be `hf-spaces-cpu` |
| `QDRANT_URL` | Only if server mode | `http://localhost:6333` | Embedded mode if omitted |
| `HF_TOKEN` | No | — | For gated model downloads |
| `MLFLOW_TRACKING_URI` | No | — | Disables MLflow logging if empty |

## What's different from Tier 0 (GPU)

| Aspect | Tier 0 (k3s-gpu) | Tier 1 (hf-spaces-cpu) |
|--------|-------------------|------------------------|
| Inference | GPU fp16 | CPU fp32 |
| Encoder | BGE-M3 (GPU, 30-80ms) | BGE-M3 (CPU, 2-4× slower) |
| Reranker | BGE-Reranker top-50 | BGE-Reranker top-20 (reduced) |
| ANN | Qdrant server (remote) | Qdrant embedded (in-process) |
| Latency | p95 ≤ 300ms | [FLOOR] — likely 1-3s |
| API only | Yes | Yes |

## Exporting the Qdrant index for embedded mode

Before deploying, export the built index from your local Qdrant:

```bash
# Port-forward Qdrant
kubectl -n amazan-infra port-forward svc/qdrant 6333:6333 &

# Export snapshot
./deploy/hf-spaces/qdrant-export.sh

# The snapshot is saved to: ./deploy/hf-spaces/qdrant-snapshot/
# Include this in the Docker image via COPY.
```

## Notes

- HF Spaces free tier has ~16GB RAM and 2 vCPUs — fits the model set
- No GPU available — all compute is CPU-only
- Cold start takes ~2-3 min (model loading)
- Space sleeps after 48h inactivity on free tier