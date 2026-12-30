"""Story 3.1 — FastAPI app wiring tests (run in the ML env: torch/qdrant live).

Verifies the acceptance criteria end-to-end at the HTTP boundary:
the app builds real adapters from deployment.tier and /health exposes the
selection, so a tier swap is observable without touching code.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from core.config import SharedConfig


def test_gpu_tier_health_reports_server_mode_adapters(monkeypatch) -> None:
    # deterministic: don't let the startup probe depend on a live port-forward
    from core.adapters.qdrant_ann import QdrantAnnAdapter

    async def _ok(self):
        return True

    monkeypatch.setattr(QdrantAnnAdapter, "check_connection", _ok)
    app = create_app(SharedConfig(deployment_tier="k3s-gpu", api_warmup="none"))
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["tier"] == "k3s-gpu"
        assert body["readiness"] == {  # Story 3.10 AC strings (warmup=none)
            "ann": "qdrant_server_connected",
            "encoder_text": "not_loaded",
            "encoder_image": "not_loaded",
            "reranker": "not_loaded",
        }
        assert body["vram_bytes"] == 0  # not measured when warmup=none
        assert body["adapters"]["ann"] == {
            "class": "QdrantAnnAdapter",
            "mode": "server",
            "collection": "amazan-products",
        }
        assert body["adapters"]["encoder"]["device"] == "cuda"
        assert body["adapters"]["encoder"]["dtype"] == "fp16"
        assert body["adapters"]["encoder"]["warm"] == []  # warmup=none in tests
        assert body["adapters"]["reranker"]["top_k"] == 50


def test_cpu_tier_health_reports_embedded_mode_adapters() -> None:
    app = create_app(SharedConfig(deployment_tier="cpu", api_warmup="none"))
    with TestClient(app) as client:
        body = client.get("/health").json()
        assert body["tier"] == "cpu"
        assert body["readiness"]["ann"] == "qdrant_embedded"
        assert body["adapters"]["ann"]["mode"] == "embedded"
        assert body["adapters"]["encoder"]["device"] == "cpu"
        assert body["adapters"]["encoder"]["dtype"] == "fp32"
        assert body["adapters"]["reranker"]["top_k"] == 20


def test_tier0_fails_fast_when_qdrant_unreachable() -> None:
    """Story 3.10 AC: unreachable Qdrant in k3s-gpu -> startup fails, no
    silent degraded serving. Dead URL; probe refuses within the timeout."""
    cfg = SharedConfig(
        deployment_tier="k3s-gpu", api_warmup="none", qdrant_url="http://localhost:1"
    )
    app = create_app(cfg)
    with pytest.raises(RuntimeError, match="Qdrant unreachable"):
        with TestClient(app):
            pass


def test_port_contract_full_stack() -> None:
    """All three ports are implemented (3.2-3.5). Fast paths verified without
    loading models: ANN clear-errors without a collection; rerank passes
    title-less candidates through without loading the cross-encoder."""
    import asyncio

    pytest.importorskip("FlagEmbedding")
    app = create_app(SharedConfig(deployment_tier="cpu", api_warmup="none"))
    with TestClient(app) as client:
        container = client.app.state.container
        from core.ports.ann import IndexUnavailable

        assert client.get("/ready").status_code == 503
        with pytest.raises(IndexUnavailable, match="Vector index unavailable"):
            asyncio.run(container.ann.search([0.0] * 1024))
        vec = asyncio.run(container.encoder.encode_text("stainless kettle"))
        assert len(vec) == 1024
        # image path works end-to-end (4x4 red PNG, decoded from real bytes)
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (4, 4), (255, 0, 0)).save(buf, format="PNG")
        ivec = asyncio.run(container.encoder.encode_image(buf.getvalue()))
        assert len(ivec) == 512
        # title-less candidates pass through untouched (no model load)
        from core.ports.ann import ScoredCandidate

        bare = ScoredCandidate(asin="B000TEST", score=0.7, payload={"asin": "B000TEST"})
        assert asyncio.run(container.reranker.rerank("kettle", [bare])) == [bare]
