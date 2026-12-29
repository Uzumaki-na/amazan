"""The public demo must work with a fresh checkout and without network access."""

import base64
import io
import socket

import pytest
from fastapi.testclient import TestClient
from PIL import Image


@pytest.fixture
def demo(monkeypatch, tmp_path):
    from api.demo import app

    def no_network(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setenv("AMAZAN_NEIGHBORS", str(tmp_path / "missing-graph"))
    monkeypatch.setenv("AMAZAN_PARTNERS", str(tmp_path / "missing-profiles"))
    monkeypatch.setenv("QDRANT_EMBEDDED_PATH", str(tmp_path / "no-index-here"))
    with TestClient(app) as client:
        titles = app.state.title_index
        yield client
    assert not titles.exists()
    assert not list(tmp_path.iterdir())


def test_demo_catalog_lifecycle_and_examples(demo):
    status = demo.get("/health").raise_for_status().json()
    assert status["demo"] and status["tier"] == "cpu"
    assert status["lexical"] and status["two_hop"] and not status["listwise"]
    assert demo.get("/ready").status_code == 200
    assert demo.get("/docs").status_code == 200
    examples = demo.get("/demo").raise_for_status().json()
    assert examples["products"] >= 12
    for example in examples["examples"]:
        result = demo.request(example["method"], example["path"], json=example.get("body"))
        assert result.status_code == 200, result.text
    assert (
        demo.post("/api/v1/search", json={"image_url": "https://example.com/a.jpg"}).status_code
        == 422
    )


def test_demo_text_visual_joint_and_price_filters(demo):
    def search(**kwargs):
        data = demo.post("/api/v1/search", json=kwargs).raise_for_status().json()
        return ([data["found"]] if data["found"] else []) + data["similar"]

    top = search(query="walnut reading chair", title_lookup=True, top_k=2)[0]
    assert top["asin"] == "CHAIR01"
    assert top["evidence"]["title_match"] >= 2
    assert search(query="walnut reading chair")[0]["asin"] == "CHAIR01"
    assert all(p["price"] <= 100 for p in search(query="chair", price_max=100))
    buf = io.BytesIO()
    Image.new("RGB", (30, 40), (20, 70, 190)).save(buf, "PNG")
    image = base64.b64encode(buf.getvalue()).decode()
    visual = search(image=image)[0]
    assert visual["asin"] == "CHAIR02"
    both = search(image=image, query="reading chair", image_weight=0.7)[0]
    assert both["asin"] == "CHAIR02"
    assert both["evidence"]["image_weight"] == 0.7


def test_demo_complements_explanations_and_budget(demo):
    url = "/api/v1/similar/CAMERA01?axis=bought-together&unseen_only=true"
    rows = demo.get(url).raise_for_status().json()["results"]
    assert rows and all(r["asin"] != "CAMERA01" for r in rows)
    assert "adamic_adar" in rows[0]["evidence"]
    assert demo.get(rows[0]["similar_link"]).status_code == 200
    path = "/api/v1/explain/" + rows[0]["asin"] + "?axis=bought-together&anchor_asin=CAMERA01"
    assert demo.get(path).raise_for_status().json()["signals"]["graph_similarity"] is not None
    kit = demo.get("/api/v1/bundle/CAMERA01?budget_cents=9000").raise_for_status().json()
    assert 0 < kit["estimated_total_cents"] <= 9000
    assert demo.get(url + "&partner_model=listwise").status_code == 503


def test_public_discovery_contract(demo):
    spec = demo.get("/openapi.json").raise_for_status().json()
    components = spec["components"]["schemas"]
    for route, method, response in [
        ("/api/v1/search", "post", "SearchResponse"),
        ("/api/v1/similar/{asin}", "get", "SimilarResponse"),
        ("/api/v1/explain/{asin}", "get", "ExplainResponse"),
        ("/api/v1/bundle/{asin}", "get", "BundleResponse"),
    ]:
        schema = spec["paths"][route][method]["responses"]["200"]["content"]["application/json"][
            "schema"
        ]
        assert schema["$ref"] == f"#/components/schemas/{response}"
    assert {"query", "image", "title_lookup", "image_weight", "rerank_k"} <= components[
        "SearchRequest"
    ]["properties"].keys()
    params = spec["paths"]["/api/v1/similar/{asin}"]["get"]["parameters"]
    assert {"axis", "partner_model", "unseen_only", "diversity"} <= {p["name"] for p in params}
