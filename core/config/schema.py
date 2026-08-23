"""Shared pydantic configuration model — loads static YAML + env secrets."""

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import dotenv_values
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_FILE = Path(__file__).resolve().parent / ".env"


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

    # ── API startup (from YAML api:) ────────────────────────────
    api_warmup: Literal["none", "text", "image", "all"] = "all"

    # ── Qdrant static config (from YAML, rarely overridden) ────
    qdrant_collection: str = "amazan-products"
    text_dense_dims: int = 1024
    image_dims: int = 512
    graph_dims: int = 64
    hnsw_m: int = 16
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 256

    # ── Search defaults ─────────────────────────────────────────
    default_axis: str = "textual"
    confidence_threshold: float = 0.65
    rerank_top_k: int = 50

    @classmethod
    def create(cls) -> "SharedConfig":
        """Factory: load static YAML defaults, then overlay env vars.

        pydantic-settings gives init kwargs top priority, so the YAML tier is
        passed explicitly — but a DEPLOYMENT_TIER env var (or a line in
        core/config/.env) must still win to satisfy the tier-switch AC
        (swap tiers by config alone, no code change). Hence the manual probe.
        """
        raw = load_shared_yaml()
        q = raw.get("qdrant", {})
        s = raw.get("search", {})

        yaml_tier = raw.get("deployment", {}).get("tier", "k3s-gpu")
        env_tier = os.environ.get("DEPLOYMENT_TIER") or dotenv_values(_ENV_FILE).get(
            "DEPLOYMENT_TIER"
        )
        env_backend = os.environ.get("SERVING_BACKEND") or dotenv_values(_ENV_FILE).get(
            "SERVING_BACKEND"
        )
        # same precedence trap: init kwargs outrank QDRANT_EMBEDDED_PATH env
        env_embedded = os.environ.get("QDRANT_EMBEDDED_PATH") or dotenv_values(_ENV_FILE).get(
            "QDRANT_EMBEDDED_PATH"
        )

        return cls(
            deployment_tier=env_tier or yaml_tier,
            text_encoder=raw.get("models", {}).get("text_encoder", "BAAI/bge-m3"),
            image_encoder=raw.get("models", {}).get("image_encoder", "ViT-B-16"),
            image_pretrained=raw.get("models", {}).get("image_pretrained", "dfn2b"),
            reranker=raw.get("models", {}).get("reranker", "BAAI/bge-reranker-v2-m3"),
            serving_backend=env_backend or raw.get("serving", {}).get("backend", "torch"),
            qdrant_embedded_path=env_embedded or q.get("embedded_path", ""),
            api_warmup=raw.get("api", {}).get("warmup", "all"),
            qdrant_collection=q.get("collection", "amazan-products"),
            text_dense_dims=q.get("vectors", {}).get("text_dense", {}).get("dims", 1024),
            image_dims=q.get("vectors", {}).get("image", {}).get("dims", 512),
            graph_dims=q.get("vectors", {}).get("graph", {}).get("dims", 64),
            hnsw_m=q.get("hnsw", {}).get("m", 16),
            hnsw_ef_construction=q.get("hnsw", {}).get("ef_construction", 200),
            hnsw_ef_search=q.get("hnsw", {}).get("ef_search", 256),
            default_axis=s.get("default_axis", "textual"),
            confidence_threshold=s.get("confidence_threshold", 0.65),
            rerank_top_k=s.get("rerank_top_k", 50),
        )

    @property
    def is_k3s_gpu(self) -> bool:
        return self.deployment_tier == "k3s-gpu"

    @property
    def is_cpu(self) -> bool:
        return self.deployment_tier == "cpu"

    @property
    def effective_rerank_k(self) -> int:
        return self.rerank_top_k if self.is_k3s_gpu else 20
