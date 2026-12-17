"""Story 3.1 — tier-switched adapter registry and config override tests.

Runs in the light workspace env (no torch/qdrant needed): the per-tier
builders are monkeypatched with fakes, so these tests verify the selection
logic, not the adapter internals.
"""

from __future__ import annotations

import pytest

import core.adapters.registry as registry
from core.adapters import AdapterContainer, build_container
from core.config import SharedConfig
from core.config import schema as config_schema
from core.ports.ann import ANNPort, ScoredCandidate
from core.ports.encoder import EncoderPort
from core.ports.reranker import RerankerPort

GPU_BUILDERS = ("_build_gpu_ann", "_build_gpu_encoder", "_build_gpu_reranker")
CPU_BUILDERS = ("_build_embedded_ann", "_build_cpu_encoder", "_build_cpu_reranker")


class _FakeANN(ANNPort):
    async def search(self, vector, *, top_k=50, filter_dict=None, vector_name="text_dense"):
        return [ScoredCandidate(asin="x", score=1.0)]


class _FakeEncoder(EncoderPort):
    async def encode_text(self, text: str) -> list[float]:
        return [0.0]

    async def encode_image(self, image_bytes: bytes) -> list[float]:
        return [0.0]


class _FakeReranker(RerankerPort):
    async def rerank(self, query: str, candidates):
        return candidates


def _patch_builders(monkeypatch, names, calls):
    """Record which builder ran; return a fresh fake port per call."""
    fake_of = {
        "_build_gpu_ann": _FakeANN,
        "_build_embedded_ann": _FakeANN,
        "_build_gpu_encoder": _FakeEncoder,
        "_build_cpu_encoder": _FakeEncoder,
        "_build_gpu_reranker": _FakeReranker,
        "_build_cpu_reranker": _FakeReranker,
    }
    for name in names:

        def make(n):
            def builder(config):
                calls.append(n)
                return fake_of[n]()

            return builder

        monkeypatch.setattr(registry, name, make(name))


def test_k3s_gpu_tier_selects_gpu_builders(monkeypatch) -> None:
    calls: list[str] = []
    _patch_builders(monkeypatch, GPU_BUILDERS, calls)
    container = build_container(SharedConfig(deployment_tier="k3s-gpu"))
    assert sorted(calls) == sorted(GPU_BUILDERS)
    assert container.tier == "k3s-gpu"
    assert isinstance(container.ann, _FakeANN)


def test_cpu_tier_selects_cpu_builders(monkeypatch) -> None:
    calls: list[str] = []
    _patch_builders(monkeypatch, CPU_BUILDERS, calls)
    container = build_container(SharedConfig(deployment_tier="cpu"))
    assert sorted(calls) == sorted(CPU_BUILDERS)
    assert container.tier == "cpu"


def test_explicit_injection_skips_builders(monkeypatch) -> None:
    """The DI seam: injected ports win over tier builders (test-only path)."""
    calls: list[str] = []
    _patch_builders(monkeypatch, GPU_BUILDERS + CPU_BUILDERS, calls)
    container = build_container(
        SharedConfig(deployment_tier="k3s-gpu"),
        ann=_FakeANN(),
        encoder=_FakeEncoder(),
        reranker=_FakeReranker(),
    )
    assert calls == []  # nothing constructed
    assert isinstance(container, AdapterContainer)


def test_invalid_tier_rejected(monkeypatch) -> None:
    """The Literal type makes this hard to hit, but the factory stays explicit."""
    calls: list[str] = []
    _patch_builders(monkeypatch, GPU_BUILDERS + CPU_BUILDERS, calls)
    config = SharedConfig.model_construct(deployment_tier="banana-tier")
    with pytest.raises(ValueError, match="banana-tier"):
        build_container(config)


# ── config: tier override precedence (AD-4) ────────────────────────────


def test_yaml_tier_used_when_no_override(monkeypatch) -> None:
    monkeypatch.delenv("DEPLOYMENT_TIER", raising=False)
    assert SharedConfig.create().deployment_tier == "k3s-gpu"  # shared.yaml value


def test_env_var_overrides_yaml_tier(monkeypatch) -> None:
    monkeypatch.setenv("DEPLOYMENT_TIER", "cpu")
    assert SharedConfig.create().deployment_tier == "cpu"


def test_api_warmup_override_precedence(monkeypatch, tmp_path) -> None:
    dotenv = tmp_path / ".env"
    monkeypatch.setattr(config_schema, "_ENV_FILE", dotenv)
    monkeypatch.delenv("API_WARMUP", raising=False)
    assert SharedConfig.create().api_warmup == "all"

    dotenv.write_text("API_WARMUP=image\n", encoding="utf-8")
    assert SharedConfig.create().api_warmup == "image"

    monkeypatch.setenv("API_WARMUP", "none")
    assert SharedConfig.create().api_warmup == "none"


def test_onnx_requires_cpu_tier(monkeypatch) -> None:
    monkeypatch.setenv("SERVING_BACKEND", "onnx")
    monkeypatch.setenv("DEPLOYMENT_TIER", "k3s-gpu")
    with pytest.raises(ValueError, match="SERVING_BACKEND=onnx requires DEPLOYMENT_TIER=cpu"):
        SharedConfig.create()

    monkeypatch.setenv("DEPLOYMENT_TIER", "cpu")
    assert SharedConfig.create().serving_backend == "onnx"
