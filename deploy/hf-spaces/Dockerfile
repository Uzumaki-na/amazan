FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first (separate from the rest to avoid index-url bleed)
RUN pip install --no-cache-dir \
    torch==2.13.0 \
    --index-url https://download.pytorch.org/whl/cpu

# Install ML deps (CPU variants)
RUN pip install --no-cache-dir \
    transformers==5.14.1 \
    open-clip-torch==3.3.0 \
    FlagEmbedding==1.4.0 \
    onnxruntime==1.28.0 \
    torch-geometric==2.8.0.post1 \
    faiss-cpu==1.14.3

# Install MLOps / data deps
RUN pip install --no-cache-dir \
    fastapi==0.140.13 \
    uvicorn==0.51.0 \
    httpx==0.28.1 \
    prometheus-client==0.26.0 \
    prometheus-fastapi-instrumentator==8.1.0 \
    pydantic==2.13.4 \
    pydantic-settings==2.14.2 \
    pyyaml==6.0 \
    qdrant-client==1.18.0 \
    mlflow==3.14.0 \
    boto3==1.43.58 \
    s3fs==2026.7.0

FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

WORKDIR /app

# Copy workspace packages
COPY core/ /app/core/
COPY api/ /app/api/
COPY offline/ /app/offline/

# Shared config
COPY core/config/shared.yaml /app/core/config/shared.yaml

# Set HF Spaces tier
ENV DEPLOYMENT_TIER=hf-spaces-cpu
ENV PYTHONUNBUFFERED=1

EXPOSE 7860

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]