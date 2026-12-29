"""Export reproducible, de-identified predictions from the compiled full graph."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from core.neighbors import Neighbors
from core.partners import DEFAULT_MODEL, DEFAULT_PROFILES, PartnerIndex, checksum
from offline.stages.neighbors import DATA

OUTPUT = Path("api/showcase.json")


def export():
    graph = Neighbors(DATA / "graph/neighbors-full.npz", split="full")
    index = PartnerIndex(DEFAULT_PROFILES, graph, model=DEFAULT_MODEL)
    info = json.loads(DEFAULT_PROFILES.read_text())
    names = dict(
        pl.read_parquet(
            DATA / "taxonomy/category_labels.parquet", columns=["category_id", "category_name"]
        ).rows()
    )
    codes = {}

    def code(key):
        return codes.setdefault(key, f"P{len(codes) + 1:05d}")

    def entry(row):
        e = row.evidence
        return dict(
            product=code(row.asin),
            score=round(row.score, 6),
            text=round(e["text"], 5),
            image=round(e["image"], 5),
            adamic_adar=round(e["adamic_adar"], 5),
            proposal_rank=int(e["proposal_rank"]),
        )

    rng = np.random.default_rng(20261230)
    cases = {}
    for space in np.unique(graph.spaces):
        count = 0
        for i in rng.permutation(np.flatnonzero(graph.spaces == space)):
            key = graph.ids[i].decode()
            rows = index.lookup(key)
            if len(rows) < 10:
                continue
            top = rows[:10]
            baseline = sorted(rows, key=lambda r: (-r.evidence["text"], r.asin))[:10]
            if {r.asin for r in top + baseline} & (graph.direct(key) | {key}):
                raise ValueError("Observed partner or self-match")
            cases[code(key)] = dict(
                category=names[space.decode()],
                ranked=[entry(r) for r in top],
                text_order=[code(r.asin) for r in baseline],
                pool_size=len(rows),
            )
            count += 1
            if count == 32:
                break
    if not 500 <= len(cases) <= 2000:
        raise ValueError("Unexpected sample size")
    data = dict(
        model_sha256=checksum(DEFAULT_MODEL),
        table_sha256=info["sha256"],
        graph_sha256=info["graph_sha256"],
        cases=cases,
    )
    buf = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    OUTPUT.write_bytes(buf)
    print(len(cases), len(codes), len(buf), hashlib.sha256(buf).hexdigest())


if __name__ == "__main__":
    export()
