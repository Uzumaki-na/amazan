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

import asyncio
import logging
import os
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator

from api.limits import RequestLimits
from api.metrics import RouteTimingMiddleware, record_vram
from api.routers import explain as explain_router
from api.routers import search as search_router
from api.routers import similar as similar_router
from core.adapters import AdapterContainer, build_container
from core.adapters.batching import BusyError
from core.config import SharedConfig
from core.lexical import DEFAULT_INDEX
from core.neighbors import Neighbors
from core.partners import DEFAULT_MODEL, DEFAULT_PROFILES, PartnerIndex
from core.ports.ann import IndexUnavailable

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


def create_app(config: SharedConfig | None = None, *, demo_catalog=None) -> FastAPI:
    """App factory; config injectable for tests, else loaded from shared.yaml."""
    cfg = config or SharedConfig.create()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with ExitStack() as resources:
            app.state.demo = demo_catalog is not None
            if demo_catalog:
                container, app.state.neighbors, app.state.title_index = resources.enter_context(
                    demo_catalog(cfg)
                )
                app.state.partners = None
            else:
                container = build_container(cfg)
                close = getattr(container.ann, "close", None)
                if callable(close):
                    resources.callback(close)
                app.state.title_index = DEFAULT_INDEX
                local = (
                    Path(__file__).resolve().parents[1] / "Data(amazan)/graph/neighbors-full.npz"
                )
                override = os.getenv("AMAZAN_NEIGHBORS")
                path = Path(override) if override else local
                app.state.neighbors = (
                    Neighbors(path, split="full")
                    if override or (override is None and path.exists())
                    else None
                )
                app.state.partners = None
                configured = os.getenv("AMAZAN_PARTNERS")
                profiles = Path(configured) if configured else DEFAULT_PROFILES
                if configured or (
                    configured is None and profiles.is_file() and app.state.neighbors
                ):
                    try:
                        app.state.partners = PartnerIndex(
                            profiles, app.state.neighbors, model=DEFAULT_MODEL
                        )
                    except (OSError, KeyError, TypeError, ValueError) as exc:
                        logger.warning("Listwise partner index is unavailable: %s", exc)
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

            # 2) Warm-load staged models according to api.warmup / API_WARMUP.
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

    app = FastAPI(
        title="amazan",
        description="Multi-modal product discovery engine API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(RouteTimingMiddleware)

    @app.exception_handler(IndexUnavailable)
    @app.exception_handler(BusyError)
    async def busy(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=503, headers={"Retry-After": "1"})

    @app.get("/ready")
    async def ready():
        """Verify the index at request time without reloading models."""
        probe = getattr(app.state.container.ann, "check_connection", None)
        try:
            if probe is not None and await asyncio.wait_for(probe(), timeout=3):
                return {"status": "ready"}
        except Exception as exc:
            logger.warning("Readiness check failed (%s)", type(exc).__name__)
        return JSONResponse(
            {"status": "unavailable"}, status_code=503, headers={"Retry-After": "1"}
        )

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
            "demo": app.state.demo,
            "lexical": app.state.title_index.is_file(),
            "two_hop": app.state.neighbors is not None,
            "listwise": app.state.partners is not None,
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

    if demo_catalog is None:
        Instrumentator().instrument(app).expose(app)
    app.add_middleware(RequestLimits, public=demo_catalog is not None)
    return app


app = create_app()
