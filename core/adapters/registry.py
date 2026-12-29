"""Tier-switched adapter registry — the wiring heart of Story 3.1.

deployment.tier (shared.yaml, overridable via DEPLOYMENT_TIER env / .env,
AD-4) selects the adapter set:

  k3s-gpu   ANN: Qdrant server (gRPC)            encoders cuda:fp16   rerank top-50
  cpu       ANN: Qdrant embedded (path mode)     encoders cpu:fp32    rerank top-20

Swapping tiers must never require an api/ change (AD-3): only this module
knows the tier-to-adapter mapping. Adapter modules are imported lazily
inside the builders so core stays import-light in environments without
torch/qdrant installed.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.config import SharedConfig
from core.ports.ann import ANNPort
from core.ports.encoder import EncoderPort
from core.ports.reranker import RerankerPort


@dataclass
class AdapterContainer:
    """The three wired port implementations for one deployment tier."""

    ann: ANNPort
    encoder: EncoderPort
    reranker: RerankerPort
    tier: str


def build_container(
    config: SharedConfig,
    *,
    ann: ANNPort | None = None,
    encoder: EncoderPort | None = None,
    reranker: RerankerPort | None = None,
) -> AdapterContainer:
    """Assemble the AdapterContainer for the configured tier.

    The keyword arguments are the test seam: inject fakes to verify wiring
    without importing torch or qdrant. Production callers (api lifespan)
    omit them and get the real per-tier builders.
    """
    if config.is_k3s_gpu:
        ann = ann or _build_gpu_ann(config)
        encoder = encoder or _build_gpu_encoder(config)
        reranker = reranker or _build_gpu_reranker(config)
    elif config.is_cpu:
        ann = ann or _build_embedded_ann(config)
        encoder = encoder or _build_cpu_encoder(config)
        reranker = reranker or _build_cpu_reranker(config)
    else:
        raise ValueError(f"unknown deployment tier: {config.deployment_tier!r}")
    return AdapterContainer(
        ann=ann, encoder=encoder, reranker=reranker, tier=config.deployment_tier
    )


# ── k3s-gpu (Tier 0) ───────────────────────────────────────────────────


def _build_gpu_ann(config: SharedConfig) -> ANNPort:
    from core.adapters.qdrant_ann import QdrantAnnAdapter

    return QdrantAnnAdapter(config, embedded=False, raise_on_unavailable=True)


def _build_gpu_encoder(config: SharedConfig) -> EncoderPort:
    from core.adapters.encoders import MultimodalEncoder

    return MultimodalEncoder(config, device="cuda", dtype="fp16")


def _build_gpu_reranker(config: SharedConfig) -> RerankerPort:
    from core.adapters.reranker import BGERerankerAdapter

    return BGERerankerAdapter(config, device="cuda", dtype="fp16")


# ── cpu (Tier 1) ────────────────────────────────────────────────────────


def _build_embedded_ann(config: SharedConfig) -> ANNPort:
    from core.adapters.qdrant_ann import QdrantAnnAdapter

    return QdrantAnnAdapter(config, embedded=True, raise_on_unavailable=True)


def _build_cpu_encoder(config: SharedConfig) -> EncoderPort:
    from core.adapters.encoders import MultimodalEncoder

    return MultimodalEncoder(config, device="cpu", dtype="fp32")


def _build_cpu_reranker(config: SharedConfig) -> RerankerPort:
    from core.adapters.reranker import BGERerankerAdapter

    return BGERerankerAdapter(config, device="cpu", dtype="fp32")
