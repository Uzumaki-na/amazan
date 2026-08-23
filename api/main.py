"""amazan Search & Explain API — FastAPI application (Story 3.1 wiring).

Adapters are selected at startup by deployment.tier (shared.yaml, or
DEPLOYMENT_TIER env / .env override) via core.adapters.build_container —
swapping tiers is a config edit, never an api/ change (AD-3/AD-5).

Run (GPU tier, ML env — has torch + qdrant):
    .venv-ml/Scripts/python.exe -m uvicorn api.main:app --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from api.routers import explain as explain_router
from api.routers import search as search_router
from api.routers import similar as similar_router
from core.adapters import AdapterContainer, build_container
from core.config import SharedConfig


def create_app(config: SharedConfig | None = None) -> FastAPI:
    """App factory; config injectable for tests, else loaded from shared.yaml."""
    cfg = config or SharedConfig.create()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container: AdapterContainer = build_container(cfg)
        app.state.config = cfg
        app.state.container = container
        # warm-load models at startup (Stories 3.3-3.5 ACs: no cold-start on
        # first query); api.warmup in shared.yaml ("text"|"image"|"all"|"none")
        if cfg.api_warmup != "none":
            warm = getattr(container.encoder, "warmup", None)
            if callable(warm):
                await warm(cfg.api_warmup)
        if cfg.api_warmup == "all":
            rerank_warm = getattr(container.reranker, "warmup", None)
            if callable(rerank_warm):
                await rerank_warm()
        yield
        close = getattr(container.ann, "close", None)
        if callable(close):
            close()

    app = FastAPI(
        title="amazan",
        description="Multi-modal product discovery engine API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        container: AdapterContainer = app.state.container
        encoder = container.encoder
        reranker = container.reranker
        return {
            "status": "ok",
            "tier": cfg.deployment_tier,
            "adapters": {
                "ann": {
                    "class": type(container.ann).__name__,
                    "mode": getattr(container.ann, "mode", "unknown"),
                    "collection": getattr(container.ann, "collection", "unknown"),
                },
                "encoder": {
                    "class": type(encoder).__name__,
                    "backend": getattr(encoder, "backend", "unknown"),
                    "device": getattr(encoder, "device", "unknown"),
                    "dtype": getattr(encoder, "dtype", "unknown"),
                    "warm": getattr(encoder, "warm_modalities", []),
                },
                "reranker": {
                    "class": type(reranker).__name__,
                    "device": getattr(reranker, "device", "unknown"),
                    "dtype": getattr(reranker, "dtype", "unknown"),
                    "top_k": getattr(reranker, "top_k", "unknown"),
                    "warm": getattr(reranker, "warm", "unknown"),
                },
            },
        }

    app.include_router(search_router.router)
    app.include_router(similar_router.router)
    app.include_router(explain_router.router)

    Instrumentator().instrument(app).expose(app)
    return app


app = create_app()
