"""Synthetic CPU catalog for trying the API offline. No model or corpus downloads."""

import asyncio
import re
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from qdrant_client.models import Distance, PointStruct, VectorParams

from api.main import create_app
from api.showcase import router as showcase_router
from core.adapters import build_container
from core.adapters.encoders import _decode_image
from core.adapters.qdrant_ann import QdrantAnnAdapter
from core.config import SharedConfig
from core.neighbors import Neighbors
from core.ports.encoder import EncoderPort
from core.ports.reranker import RerankerPort

# ID, title, category, price, RGB swatch, synthetic interaction group
PRODUCTS = [
    ("CHAIR01", "Walnut Reading Chair", "Chairs", 119, (133, 86, 47), 0),
    ("CHAIR02", "Blue Reading Chair", "Chairs", 89, (20, 70, 190), 0),
    ("CHAIR03", "Rust Linen Lounge Chair", "Chairs", 149, (188, 72, 34), 0),
    ("LAMP01", "Brass Reading Lamp", "Lamps", 42, (180, 145, 70), 0),
    ("TABLE01", "Walnut Side Table", "Tables", 64, (118, 70, 38), 0),
    ("RUG01", "Cream Wool Rug", "Rugs", 59, (234, 223, 209), 0),
    ("CAMERA01", "Pocket Travel Camera", "Cameras", 299, (39, 39, 39), 1),
    ("CAMERA02", "Silver Digital Camera", "Cameras", 239, (188, 188, 188), 1),
    ("TRIPOD01", "Folding Camera Tripod", "Tripods", 39, (61, 68, 70), 1),
    ("BAG01", "Olive Camera Bag", "Bags", 29, (74, 89, 57), 1),
    ("CARD01", "Travel Memory Card", "Storage", 15, (170, 20, 27), 1),
    ("LENS01", "Camera Lens Cloth", "Cleaning", 8, (74, 124, 136), 1),
]
WORDS = sorted({w for row in PRODUCTS for w in row[1].lower().split()})
CATEGORIES = sorted({row[2] for row in PRODUCTS})


def tokens(text):
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    return [float(w in words) for w in WORDS]


def swatch(rgb):
    return [float(v) / 255 for v in rgb] + [1 - float(v) / 255 for v in rgb]


class DemoEncoder(EncoderPort):
    backend = "Synthetic title tokens and mean RGB"
    device, dtype = "cpu", "fp32"
    warm_modalities = ["text", "image"]

    async def encode_text(self, text):
        return tokens(text)

    async def encode_image(self, image_bytes):
        def encode():
            import io

            from PIL import Image

            try:
                with Image.open(io.BytesIO(image_bytes)) as header:
                    if header.width * header.height > 4_000_000:
                        raise ValueError("Demo image exceeds four megapixels")
            except (OSError, Image.DecompressionBombError) as exc:
                raise ValueError("Invalid image") from exc
            with _decode_image(image_bytes) as img:
                return swatch(img.resize((1, 1)).getpixel((0, 0)))

        return await asyncio.to_thread(encode)


class PreserveOrder(RerankerPort):
    top_k = 0
    warm = False

    async def rerank(self, query, candidates):
        return candidates


def seed(ann, folder):
    sizes = {"text_dense": len(WORDS), "image": 6, "graph": 2}
    ann.client.create_collection(
        ann.collection,
        vectors_config={
            name: VectorParams(size=size, distance=Distance.COSINE) for name, size in sizes.items()
        },
    )
    points = []
    for asin, title, category, price, color, group in PRODUCTS:
        points.append(
            PointStruct(
                id=ann._point_id(asin),
                vector={
                    "text_dense": tokens(title),
                    "image": swatch(color),
                    "graph": [1.0 - group, float(group)],
                },
                payload={
                    "asin": asin,
                    "title": title,
                    "category_id": str(CATEGORIES.index(category) + 1),
                    "category_name": category,
                    "price_normalized": price,
                    "graph_space": "demo",
                    "stars": 4.5,
                },
            )
        )
    ann.client.upsert(ann.collection, points, wait=True)
    titles = folder / "titles.sqlite"
    with closing(sqlite3.connect(titles)) as db, db:
        db.execute("CREATE VIRTUAL TABLE titles USING fts5(asin UNINDEXED,title)")
        db.executemany("INSERT INTO titles VALUES(?,?)", [row[:2] for row in PRODUCTS])
    # Two stars with a common accessory as the center of each neighborhood.
    ids = sorted(row[0] for row in PRODUCTS)
    edges = []
    offsets = [0]
    for asin in ids:
        group = next(row[-1] for row in PRODUCTS if row[0] == asin)
        center = ("LAMP01", "BAG01")[group]
        edges.extend(
            sorted(
                ids.index(row[0])
                for row in PRODUCTS
                if row[-1] == group and row[0] != asin and center in (asin, row[0])
            )
        )
        offsets.append(len(edges))
    path = folder / "graph.npz"
    np.savez(
        path,
        version=2,
        split="full",
        ids=np.asarray(ids, dtype="S"),
        spaces=np.full(len(ids), b"demo"),
        offsets=offsets,
        edges=edges,
    )
    return Neighbors(path, split="full"), titles


@contextmanager
def catalog(cfg):
    with (
        TemporaryDirectory() as tmp,
        closing(QdrantAnnAdapter(cfg, embedded=True, raise_on_unavailable=True)) as ann,
    ):
        graph, titles = seed(ann, Path(tmp))
        yield (
            build_container(cfg, ann=ann, encoder=DemoEncoder(), reranker=PreserveOrder()),
            graph,
            titles,
        )


app = create_app(
    SharedConfig(
        deployment_tier="cpu",
        api_warmup="none",
        qdrant_embedded_path="",
        qdrant_collection="demo",
        text_dense_dims=len(WORDS),
        image_dims=6,
        graph_dims=2,
    ),
    demo_catalog=catalog,
)
app.include_router(showcase_router)
app.title = "Amazan | Model showcase and synthetic sandbox"
app.description = (
    "Start at /showcase for frozen predictions, then try /showcase/P00018. "
    "The /api/v1 sandbox uses 12 synthetic products. See /demo for requests."
)


@app.get("/demo")
def examples():
    return {
        "showcase": "/showcase",
        "products": len(PRODUCTS),
        "method": "Title tokens, color swatches and synthetic graph. No trained models.",
        "examples": [
            {
                "method": "POST",
                "path": "/api/v1/search",
                "body": {"query": "walnut reading chair", "title_lookup": True},
            },
            {
                "method": "GET",
                "path": "/api/v1/similar/CAMERA01?axis=bought-together&unseen_only=true",
            },
            {
                "method": "GET",
                "path": "/api/v1/explain/TRIPOD01?anchor_asin=CAMERA01&axis=bought-together",
            },
            {"method": "GET", "path": "/api/v1/bundle/CAMERA01?budget_cents=9000"},
        ],
    }
