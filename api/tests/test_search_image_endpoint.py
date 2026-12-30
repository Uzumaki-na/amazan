"""Story 3.7 — /api/v1/search image-query tests (base64 + image_url).

Offline (fixture machinery in conftest.py). The image axes are set up so
image results are deterministic AND distinguishable from text results; P2's
image vector sits at cosine 0.9 to the glove axis so the no-rerank
assertion (P1 first, bestseller P2 NOT lifted) is strict.

Run (ML env):
    .venv-ml/Scripts/python.exe -m pytest api/tests/test_search_image_endpoint.py -v
"""

from __future__ import annotations

import base64

import pytest

import api.routers.search as search_mod


def _b64(payload: bytes) -> str:
    return base64.b64encode(payload).decode("ascii")


def test_image_query_found_in_ann_order(api) -> None:
    body = api.post("/api/v1/search", json={"image": _b64(b"photo IMG-GLOVE data")}).json()
    assert body["confidence"] == pytest.approx(1.0)
    # NO rerank on image queries: P1 (cos 1.0) stays above bestseller P2
    # (cos 0.9) — the bestseller-first reranker would have flipped them
    assert body["found"]["asin"] == "P1"
    assert body["found"]["title"] == "Winter Work Gloves"
    assert body["similar"][0]["asin"] == "P2"
    assert body["similar"][0]["ann_score"] is None  # passthrough, no provenance
    assert body["total"] == 4


def test_image_url_query(api, monkeypatch) -> None:
    async def fake_fetch(url: str) -> bytes:
        assert url == "https://img.example/whatever.jpg"
        return b"IMG-CHAIR snapshot"

    monkeypatch.setattr(search_mod, "_fetch_image_bytes", fake_fetch)
    body = api.post("/api/v1/search", json={"image_url": "https://img.example/whatever.jpg"}).json()
    assert body["found"]["asin"] == "P4"  # chair image axis
    assert body["found"]["category"] == "Furniture"


def test_joint_query_weight_controls_order(api) -> None:
    body = api.post(
        "/api/v1/search",
        json={"query": "gloves", "image": _b64(b"IMG-KETTLE unrelated"), "image_weight": 0.8},
    ).json()
    assert body["found"]["asin"] == "P3"
    assert body["confidence"] == pytest.approx(0.8)
    assert body["found"]["evidence"]["text"] == 0
    assert body["found"]["evidence"]["image"] == 1


def test_filters_apply_to_image_queries(api) -> None:
    body = api.post(
        "/api/v1/search",
        json={"image": _b64(b"IMG-GLOVE"), "price_max": 50.0},
    ).json()
    asins = [p["asin"] for p in body["similar"]] + (
        [body["found"]["asin"]] if body["found"] else []
    )
    assert "P2" not in asins  # 90 > 50 filtered pre-search
    assert "P1" in asins  # found (cos 1.0), survives the price filter


def test_image_payload_over_10mb_rejected_413(api) -> None:
    big = _b64(b"x" * (10 * 1024 * 1024 + 1))
    resp = api.post("/api/v1/search", json={"image": big})
    assert resp.status_code == 413


def test_invalid_base64_rejected_400(api) -> None:
    resp = api.post("/api/v1/search", json={"image": "!!! not base64 !!!"})
    assert resp.status_code == 400
    assert "base64" in resp.json()["detail"]


def test_corrupt_image_bytes_rejected_400(api) -> None:
    resp = api.post("/api/v1/search", json={"image": _b64(b"BAD! corrupt bytes")})
    assert resp.status_code == 400
    assert "could not decode" in resp.json()["detail"]


def test_image_url_fetch_failure_400(api, monkeypatch) -> None:
    from fastapi import HTTPException

    async def bad_fetch(url: str) -> bytes:
        # what the real wrapper does on network failure (tested directly below)
        raise HTTPException(status_code=400, detail="could not fetch image_url (refused)")

    monkeypatch.setattr(search_mod, "_fetch_image_bytes", bad_fetch)
    resp = api.post("/api/v1/search", json={"image_url": "https://nope.invalid/x.png"})
    assert resp.status_code == 400
    assert "fetch" in resp.json()["detail"]


def test_real_fetch_wrapper_converts_network_errors() -> None:
    """The actual _fetch_image_bytes: unreachable host -> HTTPException 400."""
    import asyncio

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(search_mod._fetch_image_bytes("http://localhost:9/dead.png"))
    assert exc_info.value.status_code == 400
    assert "image_url" in exc_info.value.detail


def test_image_url_bad_scheme_400(api) -> None:
    resp = api.post("/api/v1/search", json={"image_url": "ftp://example.com/x.png"})
    assert resp.status_code == 400


def test_no_input_rejected_422(api) -> None:
    assert api.post("/api/v1/search", json={}).status_code == 422


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://127.0.0.1:8080/secret.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal.png",
        "http://192.168.1.1/router.png",
        "http://[::1]/secret.png",
        "http://[::ffff:127.0.0.1]/secret.png",
    ],
)
def test_ssrf_blocks_private_and_metadata_ips(blocked_url: str) -> None:
    import asyncio

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(search_mod._fetch_image_bytes(blocked_url))
    assert exc_info.value.status_code == 400
    assert "disallowed" in exc_info.value.detail


def test_ssrf_blocks_redirect_to_internal_ip(monkeypatch) -> None:
    import asyncio

    import httpx
    from fastapi import HTTPException

    class _FakeStreamResp:
        def __init__(self, status: int, headers: dict[str, str], chunks: list[bytes]):
            self.status_code = status
            self.headers = headers
            self.is_redirect = 300 <= status < 400
            self._chunks = chunks

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError(
                    "err",
                    request=None,
                    response=None,  # type: ignore[arg-type]
                )

        async def aiter_bytes(self):
            for c in self._chunks:
                yield c

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            assert kwargs.get("follow_redirects") is False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method: str, url: str):
            return _FakeStreamResp(
                302, {"location": "http://169.254.169.254/latest/meta-data/"}, []
            )

    monkeypatch.setattr(search_mod.httpx, "AsyncClient", _FakeClient)
    monkeypatch.setattr(
        search_mod.socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, "", ("93.184.216.34", 80))]
    )
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(search_mod._fetch_image_bytes("https://example.com/start.png"))
    assert exc_info.value.status_code == 400
    assert "disallowed" in exc_info.value.detail


def test_fetch_image_bytes_streams_and_aborts_oversized(monkeypatch) -> None:
    import asyncio

    from fastapi import HTTPException

    emitted = {"chunks": 0}

    class _BigStreamResp:
        status_code = 200
        headers: dict[str, str] = {}  # no content-length header
        is_redirect = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def raise_for_status(self) -> None:
            pass

        async def aiter_bytes(self):
            chunk = b"X" * (2 * 1024 * 1024)
            for _ in range(10):  # 20 MB total
                emitted["chunks"] += 1
                yield chunk

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method: str, url: str):
            return _BigStreamResp()

    monkeypatch.setattr(search_mod.httpx, "AsyncClient", _FakeClient)
    monkeypatch.setattr(
        search_mod.socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, "", ("93.184.216.34", 80))]
    )
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(search_mod._fetch_image_bytes("https://example.com/huge.png"))
    assert exc_info.value.status_code == 413
    # Aborted on the 6th 2MB chunk (12MB > 10MB), NOT after consuming all 20MB
    assert emitted["chunks"] == 6


def test_invalid_base64_junk_chars_rejected_400(api) -> None:
    resp = api.post("/api/v1/search", json={"image": "!@#$" + _b64(b"valid")})
    assert resp.status_code == 400
    assert "base64" in resp.json()["detail"]
