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


def test_gpu_tier_health_reports_server_mode_adapters() -> None:
    app = create_app(SharedConfig(deployment_tier="k3s-gpu"))
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["tier"] == "k3s-gpu"
        assert body["adapters"]["ann"] == {
            "class": "QdrantAnnAdapter",
            "mode": "server",
            "collection": "amazan-products",
        }
        assert body["adapters"]["encoder"]["device"] == "cuda"
        assert body["adapters"]["encoder"]["dtype"] == "fp16"
        assert body["adapters"]["reranker"]["top_k"] == 50


def test_cpu_tier_health_reports_embedded_mode_adapters() -> None:
    app = create_app(SharedConfig(deployment_tier="hf-spaces-cpu"))
    with TestClient(app) as client:
        body = client.get("/health").json()
        assert body["tier"] == "hf-spaces-cpu"
        assert body["adapters"]["ann"]["mode"] == "embedded"
        assert body["adapters"]["encoder"]["device"] == "cpu"
        assert body["adapters"]["encoder"]["dtype"] == "fp32"
        assert body["adapters"]["reranker"]["top_k"] == 20


def test_port_contract_after_story_3_2() -> None:
    """ANN search is implemented (3.2) — clear error with no collection;
    encoding/reranking still stub loudly (3.3-3.5) until implemented."""
    import asyncio

    app = create_app(SharedConfig(deployment_tier="hf-spaces-cpu"))
    with TestClient(app) as client:
        container = client.app.state.container
        with pytest.raises(RuntimeError, match="build it first"):
            asyncio.run(container.ann.search([0.0] * 1024))
        with pytest.raises(NotImplementedError, match="Story 3.3"):
            asyncio.run(container.encoder.encode_text("stainless kettle"))
        with pytest.raises(NotImplementedError, match="Story 3.5"):
            asyncio.run(container.reranker.rerank("stainless kettle", []))
