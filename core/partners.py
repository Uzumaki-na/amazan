"""Read-only partner lists. Model fitting and graph diffusion stay offline."""

import hashlib
import json
from math import log1p
from pathlib import Path

import numpy as np

from core.recommendations import POOL, Ranking

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "benchmarks/listwise.json"
DEFAULT_PROFILES = Path(__file__).resolve().parents[1] / "Data(amazan)/graph/partners/index.json"
ROW = np.dtype(
    [
        ("item", "<i4"),
        ("score", "<f4"),
        ("text", "<f2"),
        ("image", "<f2"),
        ("aa", "<f2"),
        ("proposal", "u1"),
    ]
)


WIDE_ROW = np.dtype([*ROW.descr[:-1], ("proposal", "<u2")])


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def graph_id(graph):
    digest = hashlib.sha256(graph.split.encode())
    for column in (graph.ids, graph.spaces, graph.offsets, graph.edges):
        digest.update(column.dtype.str.encode())
        digest.update(memoryview(column))
    return digest.hexdigest()


def cold_rank(scores, graph, *, bonus=0.1, weight=0.015):
    """Cold anchors have no comparable graph vector. Use a weak training-degree prior."""
    rows = []
    for key, text in scores.items():
        degree = graph.degree(key)
        score = text + (bonus + weight * log1p(degree) if degree else 0.0)
        rows.append(Ranking(key, score, {"text": text, "degree": degree, "cold_score": score}))
    return sorted(rows, key=lambda item: (-item.score, item.asin))


def unpack(rows, ids):
    return [
        Ranking(
            ids[row["item"]].decode(),
            float(row["score"]),
            {
                "listwise_score": float(row["score"]),
                "text": float(row["text"]),
                "image": float(row["image"]),
                "adamic_adar": float(row["aa"]),
                "proposal_rank": int(row["proposal"]),
            },
        )
        for row in rows
        if row["item"] >= 0
    ]


class PartnerIndex:
    def __init__(self, path, graph, *, model=None):
        info = json.loads(path.read_text(encoding="utf8"))
        if (
            graph is None
            or info["version"] not in (1, 2)
            or graph.split != "full"
            or info["graph_sha256"] != graph_id(graph)
        ):
            raise ValueError("Incompatible partner graph")
        if (
            info["file"] != f"partners-{info['sha256']}.npy"
            or Path(info["file"]).name != info["file"]
        ):
            raise ValueError("Invalid partner index name")
        if model is not None and info["metadata"]["model_sha256"] != checksum(model):
            raise ValueError("Incompatible partner model")
        data = path.parent / info["file"]
        if checksum(data) != info["sha256"]:
            raise ValueError("Partner index checksum mismatch")
        self.rows = np.load(data, allow_pickle=False, mmap_mode="r")
        layout = ROW if info["version"] == 1 else WIDE_ROW
        if self.rows.shape != (len(graph.ids), POOL) or self.rows.dtype != layout:
            raise ValueError("Invalid partner index layout")
        self.cold = (POOL, 0.1, 0.015)
        if info["version"] == 2:
            width, bonus, weight = info["metadata"]["cold"]
            if (
                type(width) is not int
                or width not in (POOL, 400)
                or not 0 <= bonus <= 0.2
                or not 0 <= weight <= 0.05
            ):
                raise ValueError("Invalid cold policy")
            self.cold = (width, bonus, weight)
        self.ids = graph.ids

    def lookup(self, asin):
        key = asin.encode()
        i = int(self.ids.searchsorted(key))
        return unpack(self.rows[i], self.ids) if i < len(self.ids) and self.ids[i] == key else []
