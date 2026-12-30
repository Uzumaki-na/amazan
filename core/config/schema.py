"""Shared pydantic configuration model — loads static YAML + env secrets."""

import os
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from dotenv import dotenv_values
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_FILE = Path(__file__).resolve().parent / ".env"
_MODEL_DIR = Path(__file__).resolve().parents[2] / "Data(amazan)" / "models" / "serving"


def load_shared_yaml() -> dict[str, Any]:
    """Load non-secret static config from shared.yaml."""
    path = Path(__file__).resolve().parent / "shared.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


class SharedConfig(BaseSettings):
    """Single source of truth for amazan configuration.

    Priority (lower number wins):
      1. .env / environment variables (secrets, overrides)
      2. shared.yaml (static defaults, checked in)
    """

    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,  # absolute: loads regardless of the server CWD
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── Deployment ──────────────────────────────────────────────
    deployment_tier: Literal["k3s-gpu", "cpu"] = "k3s-gpu"

    # ── MinIO ──────────────────────────────────────────────────
    minio_root_user: str = "minioadmin"
    minio_root_password: str = ""
    minio_endpoint: str = "http://localhost:9000"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""

    # ── Postgres ────────────────────────────────────────────────
    pg_host: str = "localhost"
    pg_port: int = 5432
    pg_database: str = "mlflow"
    pg_user: str = "mlflow"
    pg_password: str = ""

    # ── Qdrant ──────────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_embedded_path: str = ""  # Tier 1: persistent local storage dir

    # ── MLflow ──────────────────────────────────────────────────
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_s3_endpoint_url: str = ""

    # ── HuggingFace ─────────────────────────────────────────────
    hf_token: str = ""

    # ── Models (from YAML models:) ──────────────────────────────
    text_encoder: str = "BAAI/bge-m3"
    image_encoder: str = "ViT-B-16"
    image_pretrained: str = "dfn2b"
    reranker: str = "BAAI/bge-reranker-v2-m3"
    serving_backend: Literal["torch", "onnx"] = "torch"
    serving_model_dir: Path = _MODEL_DIR

    # ── API startup (from YAML api:) ────────────────────────────
    api_warmup: Literal["none", "text", "image", "all"] = "all"

    # ── Qdrant static config (from YAML, rarely overridden) ────
    qdrant_collection: str = "amazan-products"
    qdrant_graph_collection: str = ""
    text_dense_dims: int = 1024
    image_dims: int = 512
    graph_dims: int = 64
    # Limit heavy ANN queries separately from inexpensive key lookups.
    # Disabled for deployments without a measured concurrency limit.
    qdrant_max_searches: int = Field(default=0, ge=0, le=256)
    qdrant_max_waiting: int = Field(default=128, ge=0, le=4096)
    hnsw_m: int = 16
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 256

    # ── Search defaults ─────────────────────────────────────────
    default_axis: str = "textual"
    confidence_threshold: float = Field(default=0.65, ge=0, le=1)
    image_threshold: float | None = Field(default=None, ge=0, le=1)
    joint_threshold: float | None = Field(default=None, ge=0, le=1)
    rerank_cache_size: int = Field(default=8192, ge=0, le=100_000)
    rerank_top_k: int = 50
    rerank_top_k_cpu: int = 20

    @classmethod
    def create(cls) -> "SharedConfig":
        """Load YAML defaults with explicit overrides for runtime controls."""
        raw = load_shared_yaml()
        q = raw.get("qdrant", {})
        s = raw.get("search", {})

        dotenv = dotenv_values(_ENV_FILE)

        def override(name: str, default: str) -> str:
            return os.environ.get(name) or dotenv.get(name) or default

        return cls(
            deployment_tier=override(
                "DEPLOYMENT_TIER", raw.get("deployment", {}).get("tier", "k3s-gpu")
            ),
            text_encoder=raw.get("models", {}).get("text_encoder", "BAAI/bge-m3"),
            image_encoder=raw.get("models", {}).get("image_encoder", "ViT-B-16"),
            image_pretrained=raw.get("models", {}).get("image_pretrained", "dfn2b"),
            reranker=raw.get("models", {}).get("reranker", "BAAI/bge-reranker-v2-m3"),
            serving_backend=override(
                "SERVING_BACKEND", raw.get("serving", {}).get("backend", "torch")
            ),
            qdrant_embedded_path=override("QDRANT_EMBEDDED_PATH", q.get("embedded_path", "")),
            api_warmup=override("API_WARMUP", raw.get("api", {}).get("warmup", "all")),
            qdrant_collection=override("QDRANT_COLLECTION", q.get("collection", "amazan-products")),
            text_dense_dims=q.get("vectors", {}).get("text_dense", {}).get("dims", 1024),
            image_dims=q.get("vectors", {}).get("image", {}).get("dims", 512),
            graph_dims=q.get("vectors", {}).get("graph", {}).get("dims", 64),
            hnsw_m=q.get("hnsw", {}).get("m", 16),
            hnsw_ef_construction=q.get("hnsw", {}).get("ef_construction", 200),
            hnsw_ef_search=q.get("hnsw", {}).get("ef_search", 256),
            default_axis=s.get("default_axis", "textual"),
            confidence_threshold=s.get("confidence_threshold", 0.65),
            image_threshold=s.get("image_threshold"),
            joint_threshold=s.get("joint_threshold"),
            rerank_cache_size=override("RERANK_CACHE_SIZE", str(s.get("rerank_cache_size", 8192))),
            rerank_top_k=s.get("rerank_top_k", 50),
            rerank_top_k_cpu=s.get("rerank_top_k_cpu", 20),
        )

    @model_validator(mode="after")
    def validate_serving_backend(self) -> Self:
        if self.serving_backend == "onnx" and self.deployment_tier != "cpu":
            raise ValueError("SERVING_BACKEND=onnx requires DEPLOYMENT_TIER=cpu")
        return self

    @property
    def is_k3s_gpu(self) -> bool:
        return self.deployment_tier == "k3s-gpu"

    @property
    def is_cpu(self) -> bool:
        return self.deployment_tier == "cpu"

    @property
    def effective_rerank_k(self) -> int:
        return self.rerank_top_k if self.is_k3s_gpu else self.rerank_top_k_cpu
