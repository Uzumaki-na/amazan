"""Probe the configured API and indexes without loading models or binding an HTTP port."""

import argparse
import asyncio
import json

import httpx
from fastapi import FastAPI

from api.main import create_app
from core.config import SharedConfig


async def diagnose(app: FastAPI, *, require_partners: bool = False) -> dict:
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local"
        ) as client,
    ):
        if (await client.get("/ready")).status_code != 200:
            raise RuntimeError("Vector collection is not ready")
        health = (await client.get("/health")).raise_for_status().json()
        if require_partners and not health["listwise"]:
            raise RuntimeError(
                "Missing or incompatible listwise index. Run partner_pipeline build."
            )
        return {key: health[key] for key in ("tier", "two_hop", "lexical", "listwise")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-partners", action="store_true")
    args = parser.parse_args()
    config = SharedConfig.create().model_copy(update={"api_warmup": "none"})
    print(
        json.dumps(
            asyncio.run(diagnose(create_app(config), require_partners=args.require_partners))
        )
    )
