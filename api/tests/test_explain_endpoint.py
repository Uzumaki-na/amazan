"""Story 3.9 — GET /api/v1/explain/{asin} tests (offline, conftest fixtures).

Fixture graph/image axes give deterministic cross-product signals:
P1-P3 share the graph axis (co-purchase), P1-P2 share the text axis and have
known image-cosine 0.9, P4 has no graph vector (null signal path).

Run (ML env):
    .venv-ml/Scripts/python.exe -m pytest api/tests/test_explain_endpoint.py -v
"""

from __future__ import annotations

import pytest


def test_explain_same_category_pair(api) -> None:
    body = api.get("/api/v1/explain/P2?anchor_asin=P1&axis=textual").json()
    assert body["asin"] == "P2"
    assert body["anchor_asin"] == "P1"
    assert body["axis"] == "textual"
    assert body["category_match"] == {"name": "Tools", "score": 1.0}
    s = body["signals"]
    assert s["same_brand"] is None  # no brand data in this corpus (documented)
    assert s["same_category"] is True
    assert s["text_similarity"] == pytest.approx(1)
    assert s["price_range"] == {"anchor": 25.0, "candidate": 90.0}
    assert s["budget_fit"]["percent_under"] == -260  # candidate is pricier
    assert s["visual_similarity"] == pytest.approx(0.9, abs=0.01)  # blend vector
    assert s["graph_similarity"] == 0.0  # different graph axes
    assert s["rerank_score"] is not None  # titles present -> scored
    assert body["summary"].startswith("Textually similar")


def test_explain_collaborative_pair(api) -> None:
    # P1 (gloves) and P3 (kettle) share the graph axis despite unrelated text
    body = api.get("/api/v1/explain/P3?anchor_asin=P1&axis=bought-together").json()
    assert body["axis"] == "bought-together"
    assert body["category_match"] == {"name": "Kitchen", "score": 0.0}
    assert body["signals"]["same_category"] is False
    assert body["signals"]["graph_similarity"] == pytest.approx(1.0)
    assert body["signals"]["rerank_score"] is None  # cross-encoder skipped off textual axis
    assert body["summary"].startswith("Graph co-purchase similarity (100%)")
    assert "same category" not in body["summary"]


def test_explain_visual_axis_leads(api) -> None:
    body = api.get("/api/v1/explain/P2?anchor_asin=P1&axis=visual").json()
    assert body["signals"]["rerank_score"] is None
    assert body["summary"].startswith("Visually similar (90%)")


def test_missing_graph_vector_nulls_signal(api) -> None:
    # P4 is a partial point: no graph vector -> null, never an error (AC)
    body = api.get("/api/v1/explain/P4?anchor_asin=P1&axis=textual").json()
    assert body["signals"]["graph_similarity"] is None
    body = api.get("/api/v1/explain/P1?anchor_asin=P4&axis=bought-together").json()
    assert body["signals"]["graph_similarity"] is None
    assert body["summary"].startswith("No co-purchase signal")


def test_budget_fit_positive_leads_summary(api) -> None:
    # anchor P2 (90) vs candidate P1 (25): 72% under
    body = api.get("/api/v1/explain/P1?anchor_asin=P2&axis=textual").json()
    assert body["signals"]["budget_fit"]["percent_under"] == 72
    assert "72% under the anchor's price" in body["summary"]


def test_unknown_asin_404(api) -> None:
    assert api.get("/api/v1/explain/NOPE?anchor_asin=P1").status_code == 404
    resp = api.get("/api/v1/explain/P1?anchor_asin=NOPE")
    assert resp.status_code == 404
    assert "anchor" in resp.json()["detail"]


def test_missing_anchor_param_422(api) -> None:
    assert api.get("/api/v1/explain/P1").status_code == 422


def test_negative_graph_cosine_preserved(api):
    from qdrant_client.models import PointVectors

    ann = api.app.state.container.ann
    ann.client.update_vectors(
        ann.collection,
        points=[PointVectors(id=ann._point_id("P3"), vector={"graph": [-1.0] + [0.0] * 63})],
    )
    signals = api.get("/api/v1/explain/P3?anchor_asin=P1&axis=bought-together").json()["signals"]
    assert signals["graph_similarity"] == -1.0
    results = api.get("/api/v1/similar/P1?axis=bought-together").json()["results"]
    evidence = next(p["evidence"] for p in results if p["asin"] == "P3")
    assert evidence["graph"] == signals["graph_similarity"]
