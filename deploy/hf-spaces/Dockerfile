# amazan Tier 1 — CPU serving image (host TBD; HF Spaces deferred 2026-08)
#
# Serving image only: api/ + core/ + a pre-built embedded Qdrant index.
# The index is built ONCE on a machine that has Data(amazan)/ parquets:
#
#   .venv-ml/Scripts/python.exe deploy/hf-spaces/build_embedded_index.py \
#       --out deploy/hf-spaces/embedded-index --limit 100000 --sample random
#
# Dependencies are trimmed to what api/+core/ actually import (verified):
# FastAPI stack, FlagEmbedding+transformers (BGE-M3 + reranker),
# open-clip-torch (CLIP), embedded qdrant-client. Deliberately absent:
# mlflow/boto3/s3fs (offline MLOps), faiss-cpu/onnxruntime/torch-geometric
# (unused at serve time), polars (builder-only) — ~2GB smaller image.

FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch first (separate from the rest to avoid index-url bleed)
RUN pip install --no-cache-dir \
    torch==2.13.0 \
    torchvision==0.28.0 \
    --index-url https://download.pytorch.org/whl/cpu
# ML serving deps (CPU variants)
RUN pip install --no-cache-dir \
    transformers==5.14.1 \
    open-clip-torch==3.3.0 \
    FlagEmbedding==1.4.0 \
    accelerate==1.14.0 \
    sentencepiece==0.2.2 \
    pillow==11.3.0

# API / config deps
RUN pip install --no-cache-dir \
    fastapi==0.140.13 \
    uvicorn==0.51.0 \
    httpx==0.28.1 \
    prometheus-client==0.26.0 \
    prometheus-fastapi-instrumentator==8.1.0 \
    pydantic==2.13.4 \
    pydantic-settings==2.14.2 \
    python-dotenv==1.2.2 \
    pyyaml==6.0.3 \
    qdrant-client==1.19.0

WORKDIR /build
COPY core/ /build/core/
RUN SERVING_MODEL_DIR=/serving-models python -m core.config.stage_models

FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

WORKDIR /app

# Workspace packages (serving code only — offline/ stays out of the image)
COPY core/ /app/core/
COPY api/ /app/api/
COPY --from=builder /serving-models /app/serving-models

# Pre-built embedded Qdrant index (Tier-1 data path). Managed hosts run the
# container as a non-root uid; the local-mode engine needs write access for
# its sqlite journal and lock file.
COPY --chown=1000:1000 deploy/hf-spaces/embedded-index /app/embedded-index

ENV DEPLOYMENT_TIER=cpu \
    QDRANT_EMBEDDED_PATH=/app/embedded-index \
    SERVING_MODEL_DIR=/app/serving-models \
    PYTHONUNBUFFERED=1

EXPOSE 7860

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
