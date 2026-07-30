"""amazan Search & Explain API — FastAPI application."""

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from core.config import SharedConfig

config = SharedConfig.create()

app = FastAPI(
    title="amazan",
    description="Multi-modal product discovery engine API",
    version="0.1.0",
)

# ── Health check ────────────────────────────────────────────────────────


@app.get("/health")
async def health():
    return {"status": "ok", "tier": config.deployment_tier}


# ── Observability ──────────────────────────────────────────────────────

Instrumentator().instrument(app).expose(app)
