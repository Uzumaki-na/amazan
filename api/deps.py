"""FastAPI dependency providers for the shared config and port singletons.

Routers (Stories 3.6+) depend on these, never on adapter classes directly —
that is what keeps the hexagonal boundary: api/ knows ports, core/ knows
adapters (AD-1/AD-3).
"""

from __future__ import annotations

from fastapi import Request

from core.adapters import AdapterContainer
from core.config import SharedConfig
from core.ports.ann import ANNPort
from core.ports.encoder import EncoderPort
from core.ports.reranker import RerankerPort


def get_config(request: Request) -> SharedConfig:
    return request.app.state.config


def get_container(request: Request) -> AdapterContainer:
    return request.app.state.container


def get_ann_port(request: Request) -> ANNPort:
    return request.app.state.container.ann


def get_encoder_port(request: Request) -> EncoderPort:
    return request.app.state.container.encoder


def get_reranker_port(request: Request) -> RerankerPort:
    return request.app.state.container.reranker
