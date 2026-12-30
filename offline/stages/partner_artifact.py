"""Validate and atomically publish content-addressed, memory-mapped partner tables."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from core.partners import ROW, WIDE_ROW, checksum, graph_id
from core.recommendations import POOL


def validate(graph, rows):
    if (
        graph.split != "full"
        or rows.shape != (len(graph.ids), POOL)
        or rows.dtype not in (ROW, WIDE_ROW)
    ):
        raise ValueError("Invalid partner table or graph split")
    # Linear memory in one chunk even on the full catalog.
    for start in range(0, len(rows), 4096):
        block = rows[start : start + 4096]
        targets = block["item"]
        valid = targets >= 0
        origins = np.arange(start, start + len(block))
        sorted_ids = np.sort(targets, axis=1)
        if (
            (targets < -1).any()
            or (targets >= len(rows)).any()
            or ((sorted_ids[:, 1:] >= 0) & (np.diff(sorted_ids, axis=1) == 0)).any()
            or (targets == origins[:, None]).any()
            or (valid[:, 1:] & ~valid[:, :-1]).any()
            or (valid[:, 1:] & (np.diff(block["score"], axis=1) > 0)).any()
            or (valid & (block["proposal"] == 0)).any()
            or any(not np.isfinite(block[name]).all() for name in ["score", "text", "image", "aa"])
        ):
            raise ValueError("Invalid partner rows")
        if (valid & (graph.spaces[targets] != graph.spaces[origins, None])).any():
            raise ValueError("Cross-partition partner")
        # Search in the CSR adjacency as sorted integer pairs.
        offsets = graph.offsets[start : start + len(block) + 1]
        keys = origins * len(rows)
        observed = np.repeat(keys, np.diff(offsets)) + graph.edges[offsets[0] : offsets[-1]]
        proposals = (keys[:, None] + targets)[valid]
        slots = np.searchsorted(observed, proposals)
        inside = slots < len(observed)
        if np.any(observed[slots[inside]] == proposals[inside]):
            raise ValueError("Observed edge in unseen partner list")


def publish(folder, graph, rows, metadata):
    validate(graph, rows)
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder / "index.json"
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with path.open("wb") as f:
            np.save(f, rows, allow_pickle=False)
        digest = checksum(path)
        dest = folder / f"partners-{digest}.npy"
        if not dest.is_file() or checksum(dest) != digest:
            path.replace(dest)
        info = {
            "version": 2 if rows.dtype == WIDE_ROW else 1,
            "file": dest.name,
            "sha256": digest,
            "graph_sha256": graph_id(graph),
            "metadata": metadata,
        }
        path.write_text(json.dumps(info, allow_nan=False, indent=2) + chr(10), encoding="utf8")
        path.replace(manifest)
    finally:
        path.unlink(missing_ok=True)
    return manifest
