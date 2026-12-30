import asyncio

import pytest


def test_check_runs_lifespan_and_does_not_load_real_models():
    from api.check_local import diagnose
    from api.demo import app

    result = asyncio.run(diagnose(app))
    assert result["lexical"] and result["two_hop"] and not result["listwise"]
    assert not app.state.title_index.exists()
    with pytest.raises(RuntimeError, match="listwise"):
        asyncio.run(diagnose(app, require_partners=True))
    assert not app.state.title_index.exists()


def test_check_rejects_empty_in_memory_collection(monkeypatch):
    from api.check_local import diagnose
    from api.main import create_app
    from core.config import SharedConfig

    monkeypatch.setenv("AMAZAN_NEIGHBORS", "")
    monkeypatch.setenv("AMAZAN_PARTNERS", "")
    app = create_app(
        SharedConfig(deployment_tier="cpu", api_warmup="none", qdrant_embedded_path="")
    )
    with pytest.raises(RuntimeError, match="not ready"):
        asyncio.run(diagnose(app))
