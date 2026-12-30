"""Read-only compressed adjacency for verified-review co-occurrence."""

from pathlib import Path

import numpy as np


class Neighbors:
    def __init__(self, path: Path, *, split: str):
        with np.load(path, allow_pickle=False) as data:
            if data["version"].item() != 2 or data["split"].item() != split:
                raise ValueError("Incompatible graph artifact or split")
            self.spaces = data["spaces"]
            self.ids, self.offsets, self.edges = (data[k] for k in ("ids", "offsets", "edges"))
        self.split = split
        self.weights = 1 / np.log1p(np.maximum(1, np.diff(self.offsets)))

    def degree(self, asin: str) -> int:
        key = asin.encode()
        i = int(self.ids.searchsorted(key))
        if i == len(self.ids) or self.ids[i] != key:
            return 0
        return int(self.offsets[i + 1] - self.offsets[i])

    def space(self, asin: str) -> str | None:
        key = asin.encode()
        i = int(self.ids.searchsorted(key))
        return self.spaces[i].decode() if i < len(self.ids) and self.ids[i] == key else None

    def direct(self, asin: str) -> set[str]:
        """Return observed partners for discovery-only filtering."""
        key = asin.encode()
        i = int(self.ids.searchsorted(key))
        if i == len(self.ids) or self.ids[i] != key:
            return set()
        indices = self.edges[self.offsets[i] : self.offsets[i + 1]]
        return {item.decode() for item in self.ids[indices]}

    def lookup(self, asin: str, limit: int) -> dict[str, float]:
        key = asin.encode()
        i = int(self.ids.searchsorted(key))
        if i == len(self.ids) or self.ids[i] != key:
            return {}
        direct = self.edges[self.offsets[i] : self.offsets[i + 1]]
        starts = self.offsets[direct]
        lengths = self.offsets[direct + 1] - starts
        # Cap expansion per request. Prefer rarer, more informative intermediates.
        if lengths.sum() > 500_000:
            order = np.argsort(lengths, kind="stable")
            keep = order[np.cumsum(lengths[order]) <= 500_000]
            direct_used = direct[keep]
            lengths = lengths[keep]
            starts = starts[keep]
        else:
            direct_used = direct
        if not len(starts):
            return {}
        indices = np.arange(lengths.sum()) + np.repeat(
            starts - np.cumsum(lengths) + lengths, lengths
        )
        nodes, inv = np.unique(self.edges[indices], return_inverse=True)
        scores = np.bincount(inv, weights=np.repeat(self.weights[direct_used], lengths))
        scores[np.isin(nodes, direct) | (nodes == i)] = 0.0
        best = np.argsort(-scores, kind="stable")[:limit]
        return {self.ids[nodes[j]].decode(): float(scores[j]) for j in best if scores[j] > 0}
