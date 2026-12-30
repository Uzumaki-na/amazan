"""Per-process admission controls. The public demo also limits per-peer request rate."""

import asyncio
from collections import OrderedDict
from time import monotonic

from starlette.responses import JSONResponse


class RequestLimits:
    def __init__(self, app, *, public=False, clock=monotonic):
        self.app = app
        self.public = public
        self.clock = clock
        self.peers = OrderedDict()
        self.inflight = 0
        self.max_bytes = (2 if public else 15) * 1024 * 1024

    def allowed(self, peer):
        now = self.clock()
        tokens, last = self.peers.pop(peer, (30, now))
        tokens = min(30, tokens + now - last)
        if len(self.peers) >= 4096:
            self.peers.popitem(last=False)
        self.peers[peer] = (tokens - 1 if tokens >= 1 else tokens, now)
        return tokens >= 1

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] in {"/ready", "/health"}:
            return await self.app(scope, receive, send)

        async def reject(code, detail):
            headers = {"Retry-After": "1"} if code == 429 else {}
            await JSONResponse({"detail": detail}, status_code=code, headers=headers)(
                scope, receive, send
            )

        if self.public and not self.allowed((scope.get("client") or ("unknown",))[0]):
            return await reject(429, "Request rate exceeded")
        if self.inflight >= (8 if self.public else 128):
            return await reject(429, "Service busy")
        self.inflight += 1
        try:
            if scope["method"] != "POST":
                return await self.app(scope, receive, send)
            for key, value in scope["headers"]:
                if key.lower() == b"content-length":
                    if not value.isdigit() or len(value) > 18:
                        return await reject(400, "Invalid length")
                    if int(value) > self.max_bytes:
                        return await reject(413, "Body too large")
            body = bytearray()
            try:
                async with asyncio.timeout(15):
                    while True:
                        msg = await receive()
                        if msg["type"] == "http.disconnect":
                            return
                        chunk = msg.get("body", b"")
                        if len(body) + len(chunk) > self.max_bytes:
                            return await reject(413, "Body too large")
                        body.extend(chunk)
                        if not msg.get("more_body"):
                            break
            except TimeoutError:
                return await reject(408, "Body timeout")
            delivered = False

            async def replay():
                nonlocal delivered
                if delivered:
                    return await receive()
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}

            await self.app(scope, replay, send)
        finally:
            self.inflight -= 1
