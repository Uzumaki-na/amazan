"""CPU-only, query-level evaluation shared by partner retrieval experiments."""

import hashlib
from pathlib import Path

import numpy as np

METRICS = ("ndcg@10", "recall@10", "recall@50", "recall@100", "mrr@10")
DISCOUNTS = 1 / np.log2(np.arange(2, 12))
IDEAL = DISCOUNTS.cumsum()


def metrics(order, truth):
    first = order[:100]
    if not truth or len(set(first)) != len(first):
        raise ValueError("Need a nonempty relevance set and distinct candidates")
    hits = [i for i, a in enumerate(first) if a in truth]
    top = [i for i in hits if i < 10]
    count = len(truth)
    return [
        float(DISCOUNTS[top].sum() / IDEAL[min(count, 10) - 1]) if top else 0.0,
        len(top) / count,
        sum(i < 50 for i in hits) / count,
        len(hits) / count,
        1 / (top[0] + 1) if top else 0.0,
    ]


def sample(pool, count, *, seed=42, excluded=()):
    """Reproduce the original order-sensitive sample. Remove exclusions before sampling."""
    excluded = set(excluded)
    population = [a for a in pool if a not in excluded]
    if not 0 < count <= len(population) or len(set(population)) != len(population):
        raise ValueError("Need enough distinct anchors to sample without replacement")
    return sorted(np.random.RandomState(seed).choice(population, count, replace=False).tolist())


def manifest(path: Path, queries):
    """Persist product IDs only, using the same bytes as the historical query hash."""
    if (
        not queries
        or len(set(queries)) != len(queries)
        or any(not q or len(q.splitlines()) != 1 or q.strip() != q for q in queries)
    ):
        raise ValueError("Invalid or duplicate query IDs")
    content = chr(10).join(queries).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def ci(values):
    """Percentile interval from 2,000 seeded query resamples with bounded working memory."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Expected one finite observation per query")
    rng = np.random.default_rng(42)
    means = np.empty(2000)
    batch = min(100, max(1, 1_000_000 // len(values)))
    for i in range(0, len(means), batch):
        target = means[i : i + batch]
        target[:] = rng.choice(values, (len(target), len(values))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def load_fit_exclusions(path: Path, expected_sha: str) -> tuple[set[str], str]:
    """Fail closed: require the training fit manifest and verify its SHA-256."""
    import hashlib

    if not path.is_file():
        raise FileNotFoundError(
            f"Required training fit manifest missing: {path}. "
            "Refusing to run coverage benchmark without verified anchor exclusion."
        )
    with path.open("rb") as f:
        actual_sha = hashlib.file_digest(f, "sha256").hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(
            f"Fit manifest checksum mismatch: expected {expected_sha}, got {actual_sha}"
        )
    return set(path.read_text(encoding="utf8").splitlines()), actual_sha


def compare_policies(observations, degrees, candidate):
    """Compare policies on the same ordered queries using training degrees only."""
    degrees = np.asarray(degrees)
    raw = {key: np.asarray(v, dtype=np.float64) for key, v in observations.items()}
    if (
        candidate not in raw
        or degrees.ndim != 1
        or not len(degrees)
        or (degrees < 0).any()
        or not np.issubdtype(degrees.dtype, np.integer)
        or any(
            v.shape != (len(degrees), len(METRICS)) or not np.isfinite(v).all()
            for v in raw.values()
        )
    ):
        raise ValueError("Inconsistent query observations")

    def summarize(values):
        return dict(zip(METRICS, values.mean(axis=0).tolist(), strict=True))

    results = {}
    deltas = {}
    for name, values in raw.items():
        results[name] = {**summarize(values), "ndcg_ci95": ci(values[:, 0])}
        if name != candidate:
            diff = raw[candidate][:, 0] - values[:, 0]
            deltas[name] = {"mean": float(diff.mean()), "ci95": ci(diff)}
    slices = {}
    for label, mask in [
        ("0", degrees == 0),
        ("1-5", (degrees > 0) & (degrees <= 5)),
        ("6-30", (degrees > 5) & (degrees <= 30)),
        ("31+", degrees > 30),
    ]:
        if mask.any():
            slices[label] = {
                "queries": int(mask.sum()),
                **{k: summarize(v[mask]) for k, v in raw.items()},
            }
    return {
        "results": results,
        "candidate": candidate,
        "ndcg_delta": deltas,
        "degree_slices": slices,
    }
