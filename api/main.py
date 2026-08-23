"""amazan Search & Explain API — FastAPI application.

Adapters are selected at startup by deployment.tier (shared.yaml, or
DEPLOYMENT_TIER env / .env override) via core.adapters.build_container —
swapping tiers is a config edit, never an api/ code change (AD-3/AD-5).

Startup order (Story 3.10):
  1. build the tier's adapter container
  2. ANN connectivity probe — Tier 0 fails FAST (CRITICAL log + exit) when
     the Qdrant server is unreachable; no silent degraded serving
  3. warm-load models (api.warmup) so the first query pays no cold-start
  4. measure VRAM (torch.cuda reserved) — logged and gauged on /metrics
     (amazan_vram_bytes; NFR: < 6 GB on the RTX 4050)

Run (GPU tier, ML env — has torch + qdrant):
    .venv-ml/Scripts/python.exe -m uvicorn api.main:app --port 8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from api.metrics import RouteTimingMiddleware, record_vram
from api.routers import explain as explain_router
from api.routers import search as search_router
from api.routers import similar as similar_router
from core.adapters import AdapterContainer, build_container
from core.config import SharedConfig

logger = logging.getLogger("amazan.api")


def _loaded_str(warm: bool, device: str, dtype: str) -> str:
    # AC 3.10 writes "loaded_gpu_fp16" — map the torch device name to the
    # tier vocabulary (gpu/cpu) so health matches the contract literally.
    tier_device = "gpu" if device == "cuda" else device
    return f"loaded_{tier_device}_{dtype}" if warm else "not_loaded"


def _measure_vram() -> float:
    """torch.cuda reserved bytes after warmup; 0.0 on CPU tiers."""
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.memory_reserved())
    except ImportError:
        pass
    return 0.0


def create_app(config: SharedConfig | None = None) -> FastAPI:
    """App factory; config injectable for tests, else loaded from shared.yaml."""
    cfg = config or SharedConfig.create()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container: AdapterContainer = build_container(cfg)
        app.state.config = cfg
        app.state.container = container

        # 1) fail fast on unreachable Qdrant (Tier 0 AC) — BEFORE the
        #    expensive model warmup, so a dead cluster costs <1s not 30s.
        probe = getattr(container.ann, "check_connection", None)
        if probe is not None:
            try:
                await probe()
            except Exception as exc:
                logger.critical(
                    "Qdrant unreachable at startup (tier=%s, url=%s): %s — "
                    "failing fast, no degraded serving",
                    cfg.deployment_tier,
                    cfg.qdrant_url,
                    exc,
                )
                raise RuntimeError(f"Qdrant unreachable at startup: {exc}") from exc

        # 2) warm-load models (Stories 3.3-3.5 ACs); api.warmup in shared.yaml
        if cfg.api_warmup != "none":
            warm = getattr(container.encoder, "warmup", None)
            if callable(warm):
                await warm(cfg.api_warmup)
        if cfg.api_warmup == "all":
            rerank_warm = getattr(container.reranker, "warmup", None)
            if callable(rerank_warm):
                await rerank_warm()

        # 3) VRAM: log + gauge (AC; NFR < 6 GB)
        vram = _measure_vram() if cfg.api_warmup != "none" else 0.0
        app.state.vram_bytes = vram
        record_vram(vram)
        logger.info(
            "startup complete — tier=%s, warmup=%s, VRAM reserved=%.0f MiB",
            cfg.deployment_tier,
            cfg.api_warmup,
            vram / (1024 * 1024),
        )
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
    app.add_middleware(RouteTimingMiddleware)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        container: AdapterContainer = app.state.container
        ann = container.ann
        encoder = container.encoder
        reranker = container.reranker
        enc_device = getattr(encoder, "device", "unknown")
        enc_dtype = getattr(encoder, "dtype", "unknown")
        warm_modalities = getattr(encoder, "warm_modalities", [])
        readiness = {
            # the startup probe gates serving — reaching here means connected
            "ann": "qdrant_embedded"
            if getattr(ann, "mode", "") == "embedded"
            else "qdrant_server_connected",
            "encoder_text": _loaded_str("text" in warm_modalities, enc_device, enc_dtype),
            "encoder_image": _loaded_str("image" in warm_modalities, enc_device, enc_dtype),
            "reranker": _loaded_str(
                bool(getattr(reranker, "warm", False)),
                getattr(reranker, "device", "unknown"),
                getattr(reranker, "dtype", "unknown"),
            ),
        }
        return {
            "status": "ok",
            "tier": cfg.deployment_tier,
            "readiness": readiness,
            "vram_bytes": getattr(app.state, "vram_bytes", 0),
            "adapters": {
                "ann": {
                    "class": type(ann).__name__,
                    "mode": getattr(ann, "mode", "unknown"),
                    "collection": getattr(ann, "collection", "unknown"),
                },
                "encoder": {
                    "class": type(encoder).__name__,
                    "backend": getattr(encoder, "backend", "unknown"),
                    "device": enc_device,
                    "dtype": enc_dtype,
                    "warm": list(warm_modalities),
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
