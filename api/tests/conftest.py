"""Shared fixtures for the endpoint tests (Stories 3.6/3.7).

Real embedded Qdrant (fixture products with text_dense AND image named
vectors) + keyword one-hot fake encoder (both modalities) + bestseller-first
fake reranker, injected through the app's own build_container seam. All
endpoint logic runs for real — only the models are fakes.

The image axes intentionally differ from the text axes for some products so
image-query results are deterministic and distinguishable from text results.
P2's image vector is a blend (cosine 0.9 to axis 0) so the no-rerank
assertion in 3.7 has a strict order (P1 > P2 — the reranker would flip it).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("qdrant_client", reason="qdrant_client only installed in the ML env")

import api.main as main_mod  # noqa: E402
from api.main import create_app  # noqa: E402
from core.adapters.qdrant_ann import QdrantAnnAdapter  # noqa: E402
from core.config import SharedConfig  # noqa: E402
from core.ports.ann import ScoredCandidate  # noqa: E402
from core.ports.encoder import EncoderPort  # noqa: E402
from core.ports.reranker import RerankerPort  # noqa: E402

TEXT_DIM = 1024
IMG_DIM = 512
GRAPH_DIM = 64

# text keyword -> text axis | image marker -> image axis
TEXT_AXES = {"glove": 0, "kettle": 1, "chair": 2}
IMG_AXES = {b"IMG-GLOVE": 0, b"IMG-KETTLE": 1, b"IMG-CHAIR": 2}
GENERIC_AXIS = 3

# asin, text-axis, image-vec, graph-vec, title, price, stars, reviews, bestseller, bought, cat
# graph axes encode a collaborative signal that DIFFERS from content: P1 and
# P3 are co-purchased (graph axis 0) though their text axes differ; P4 has no
# graph vector (partial point, like the 226 dead-image products).
PRODUCTS = [
    ("P1", 0, ("axis", 0), ("axis", 0), "Winter Work Gloves", 25.0, 4.5, 10, False, 5, "5"),
    (
        "P2",
        0,
        ("blend", 0.9, 0.43589),
        ("axis", 1),
        "Premium Leather Gloves",
        90.0,
        4.8,
        200,
        True,
        100,
        "5",
    ),
    ("P3", 1, ("axis", 1), ("axis", 0), "Electric Gooseneck Kettle", 40.0, 4.0, 55, False, 30, "9"),
    ("P4", 2, ("axis", 2), None, "Walnut Armchair Mid-Century", 310.0, 4.9, 900, True, 500, "12"),
]


class KeywordEncoder(EncoderPort):
    """One-hot by keyword (text) / marker bytes (image); unknown input lands
    on the generic axis (no fixture vector -> all-zero similarities). Mirrors
    the real adapters' whitespace/decode contracts for the 4xx paths."""

    async def encode_text(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("query text must be a non-empty string")
        v = [0.0] * TEXT_DIM
        for kw, ax in TEXT_AXES.items():
            if kw in text.lower():
                v[ax] = 1.0
        if not any(v):
            v[GENERIC_AXIS] = 1.0
        return v

    async def encode_image(self, image_bytes: bytes) -> list[float]:
        if image_bytes.startswith(b"BAD!"):
            raise ValueError("could not decode image (corrupt test bytes)")
        v = [0.0] * IMG_DIM
        for marker, ax in IMG_AXES.items():
            if marker in image_bytes:
                v[ax] = 1.0
        if not any(v):
            v[GENERIC_AXIS] = 1.0
        return v


class BestsellerFirstReranker(RerankerPort):
    """Deterministic reorder: bestsellers jump ahead — observable rerank
    effect. Honors the port contract's provenance (payload["ann_score"])."""

    async def rerank(self, query: str, candidates: list[ScoredCandidate]):
        from dataclasses import replace

        head, tail = candidates[:50], candidates[50:]
        ranked = sorted(
            head,
            key=lambda c: (not bool(c.payload.get("isBestSeller")), -c.score),
        )
        return [replace(c, payload={**c.payload, "ann_score": c.score}) for c in ranked] + tail


def _text_vec(axis: int) -> list[float]:
    v = [0.0] * TEXT_DIM
    v[axis] = 1.0
    return v


def _image_vec(spec: tuple) -> list[float]:
    v = [0.0] * IMG_DIM
    if spec[0] == "axis":
        v[spec[1]] = 1.0
    else:  # ("blend", primary_on_axis0, secondary_on_axis5), unit norm
        v[0] = spec[1]
        v[5] = spec[2]
    return v


def _image_vec(spec: tuple) -> list[float]:
    v = [0.0] * IMG_DIM
    if spec[0] == "axis":
        v[spec[1]] = 1.0
    else:  # ("blend", primary_on_axis0, secondary_on_axis5), unit norm
        v[0] = spec[1]
        v[5] = spec[2]
    return v


def _graph_vec(spec: tuple | None) -> list[float] | None:
    if spec is None:
        return None  # partial point: no graph vector
    v = [0.0] * GRAPH_DIM
    v[spec[1]] = 1.0
    return v


def _build_fake_container(cfg: SharedConfig):
    import uuid

    ann = QdrantAnnAdapter(cfg, embedded=True, raise_on_unavailable=True)
    from qdrant_client.models import Distance, PointStruct, VectorParams

    ann.client.create_collection(
        ann.collection,
        vectors_config={
            "text_dense": VectorParams(size=TEXT_DIM, distance=Distance.COSINE),
            "image": VectorParams(size=IMG_DIM, distance=Distance.COSINE),
            "graph": VectorParams(size=GRAPH_DIM, distance=Distance.COSINE),
        },
    )
    points = []
    for i, row in enumerate(PRODUCTS):
        (asin, tax, ispec, gspec, title, price, stars, reviews, best, bought, cat) = row
        vectors = {
            "text_dense": _text_vec(tax),
            "image": _image_vec(ispec),
        }
        if gspec is not None:  # partial named vectors for graph-less products
            vectors["graph"] = _graph_vec(gspec)
        points.append(
            PointStruct(
                # production keying contract (build_index 2.6): uuid5(asin)
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, asin)),
                vector=vectors,
                payload={
                    "asin": asin,
                    "title": title,
                    "imgUrl": f"https://img.example/{asin}.jpg",
                    "category_id": cat,
                    "graph_space": "shared" if gspec else None,
                    "category_name": {"5": "Tools", "9": "Kitchen", "12": "Furniture"}[cat],
                    "price_normalized": price,
                    "stars": stars,
                    "reviews": reviews,
                    "isBestSeller": best,
                    "boughtInLastMonth": bought,
                },
            )
        )
    ann.client.upload_points(ann.collection, points=points, wait=True)
    return SimpleNamespace(
        ann=ann,
        encoder=KeywordEncoder(),
        reranker=BestsellerFirstReranker(),
        tier=cfg.deployment_tier,
    )


@pytest.fixture()
def api(monkeypatch):
    monkeypatch.setenv("AMAZAN_NEIGHBORS", "")
    monkeypatch.setattr(main_mod, "build_container", _build_fake_container)
    app = create_app(SharedConfig(deployment_tier="cpu", api_warmup="none"))
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        yield client
