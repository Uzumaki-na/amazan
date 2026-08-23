# amazan Tier 1 — CPU serving (host TBD)

> **STATUS: DEFERRED (2026-08).** HF Spaces moved its Docker SDK behind paid
> plans and Azure's free SKUs can't fit the fp32 stack, so cloud deployment is
> postponed until a host is chosen. Everything below is verified working end
> to end (image `kamida777/amazan-hf:latest` sits pushed on Docker Hub) and
> the `cpu` tier remains fully supported locally via Step 2.

Deploy the amazan search API with CPU-only inference. Used for
portfolio / demo — not production.

## How Tier 1 works

Same three-stage retrieval as Tier 0 (k3s-gpu): **encode query → ANN → rerank**.
No embeddings are generated at deploy time — the product vectors come from the
existing offline parquet artifacts (`Data(amazan)/embeddings/`). The one-time
`build_embedded_index.py` step is a data-mover: it upserts those precomputed
vectors into a persistent **Qdrant embedded** storage directory (same engine as
the server, same `uuid5(asin)` keying). Note: qdrant-client local mode serves
**exact scans**, not HNSW — at ≤200k that costs tens-to-hundreds of ms per
query, dwarfed by the ~1.4s CPU encode. Collection config (HNSW/payload
indexes) is kept server-parity for a possible future move to a real server.
That directory is baked into the Docker image, because managed hosts provide
no persistent disk — anything written at runtime is wiped on restart/sleep.

| Aspect | Tier 0 (k3s-gpu) | Tier 1 (`cpu`) |
|--------|-------------------|------------------------|
| Inference | GPU fp16 | CPU fp32 |
| Encoder | BGE-M3 (GPU, ~33ms) | BGE-M3 (CPU, ~1.4s) |
| Reranker | top-50 | top-20 |
| ANN | Qdrant server pod, gRPC (HNSW) | Qdrant embedded, in-process (exact scan) |
| Index scale | 1.36M products | subset (see below) |
| Latency | p95 ≤ 300ms (NFR-S1) | seconds — informational only |

## Step 1 — Build the embedded index (one-time, local)

Requires the DVC-pulled parquets from Stories 2.x:

```bash
.venv-ml/Scripts/python.exe deploy/hf-spaces/build_embedded_index.py \
    --out deploy/hf-spaces/embedded-index \
    --limit 100000 --sample random
```

- `--sample random` (seeded, default) spans all categories — head subsets
  cluster into one category and wreck search quality.
- Sizing (~16KB/point on disk): 50k ≈ 0.8GB, 100k ≈ 1.6GB, 200k ≈ 3.2GB.
  100k is the recommended demo default: fits small-host RAM comfortably next
  to the ~5GB of fp32 models. The full 1.36M index (~21GB) is impractical in
  local mode (exact scans + RAM).
- Output: `embedded-index/` (+ `embedded-index.meta.json` with point count,
  sample mode, build time). Both are gitignored build artifacts.
  `hnsw_status` in the meta reflects collection optimizer state only — local
  mode does not build HNSW (see note above).

## Step 2 — Verify locally (no Docker)

```bash
DEPLOYMENT_TIER=cpu \
QDRANT_EMBEDDED_PATH=deploy/hf-spaces/embedded-index \
  .venv-ml/Scripts/python.exe -m uvicorn api.main:app --port 8123
```

Boot must log `qdrant_embedded` readiness + `loaded_cpu_fp32` ×3. A missing or
dataless path fails the startup probe (`RuntimeError … build_embedded_index.py`)
— by design; Tier 1 never serves silently degraded.

Tier-aware bench (CPU run is an honest informational measurement — NFR-S1's
300ms budget is explicitly Tier-0):

```bash
DEPLOYMENT_TIER=cpu QDRANT_EMBEDDED_PATH=deploy/hf-spaces/embedded-index \
  .venv-ml/Scripts/python.exe -m core.tests._bench_p95_3_10 20
```

## Step 3 — Build and push the image

```bash
docker build -t <dockerhub-user>/amazan-hf:latest -f deploy/hf-spaces/Dockerfile .
docker push <dockerhub-user>/amazan-hf:latest
```

The image contains: serving deps (trimmed to actual imports), `api/`, `core/`,
and the index at `/app/embedded-index`. Model weights are NOT baked — they
download from the public HF hub at first boot into `HF_HOME=/tmp/hf-home`.

## Step 4 — Create the Space (DEFERRED — requires paid plan)

HF Spaces gated its Docker SDK behind paid plans (~mid-2026); these steps are
kept for when deployment resumes.

1. https://huggingface.co/new-space → SDK: **Docker** (Blank template)
2. Settings → Variables & secrets:
   - nothing required — `DEPLOYMENT_TIER` and `QDRANT_EMBEDDED_PATH` are set
     in the image itself
   - optional secret if you later gate models: `HF_TOKEN`
3. Settings → Container → Docker image: `<dockerhub-user>/amazan-hf:latest`
4. Hardware: CPU basic (2 vCPU, 16GB RAM)

HF runs the container as uid 1000; the image chowns the index directory so the
embedded engine can take its lock.

## Notes

- Cold start ≈ model download + fp32 warm-load ≈ 5–8 min; subsequent restarts
  re-download weights (ephemeral disk).
- Free tier sleeps after 48h inactivity; wake = fresh container.
- Rebuilding the index after data changes: rerun Step 1, then Steps 3–4
  (re-push image).
