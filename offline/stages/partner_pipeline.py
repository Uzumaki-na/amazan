"""Fit on validation pairs from training-only features, then compile a serving index."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl
import torch

from core.neighbors import Neighbors
from core.partners import DEFAULT_PROFILES, ROW, checksum, graph_id
from core.recommendations import POOL
from offline.stages.bought_together_edges import REVIEWS_DIR, _topo_id_for_file
from offline.stages.neighbors import DATA
from offline.stages.partner_artifact import publish
from offline.stages.partner_graph import align_weights, contributions, load_catalog, vectors
from offline.stages.partner_metrics import manifest, sample
from offline.stages.partner_model import CANDIDATES, FEATURES, ProfileFeatures, Ranker, fit
from offline.stages.validation_split import OUTPUT

MODEL = Path("benchmarks/listwise.json")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEXT = DATA / "embeddings/text.parquet"
IMAGE = DATA / "embeddings/image.parquet"
CATALOG = DATA / "features/enriched.parquet"
SEED = 103


def input_hashes():
    files = [OUTPUT, TEXT, IMAGE, CATALOG, *sorted(REVIEWS_DIR.glob("*.parquet"))]
    return {p.name: checksum(p) for p in files}


def adjacency(split):
    return Neighbors(DATA / f"graph/neighbors-{split}.npz", split=split)


def validation_pairs(path, ids):
    """Only validation positives. Missing partners count toward the retrieval ceiling."""
    data = (
        pl.scan_parquet(path)
        .filter(pl.col("split") == "validation")
        .select("asin_a", "asin_b")
        .collect()
    )
    n = len(ids)

    def locate(name):
        keys = np.asarray(data[name].to_list(), dtype="S")
        indices = ids.searchsorted(keys).clip(max=n - 1)
        return np.where(ids[indices] == keys, indices, -1)

    a, b = locate("asin_a"), locate("asin_b")
    anchors = np.union1d(a[a >= 0], b[b >= 0])
    both = (a >= 0) & (b >= 0)
    a, b = a[both], b[both]
    return anchors, np.sort(np.r_[a * n + b, b * n + a])


def profile_batches(graph, queries, device, *, batch_size=64, limit=CANDIDATES):
    """Yield (request positions, local-to-global mapping, features) for each GPU batch."""
    spaces = graph.spaces[queries]
    sources = {_topo_id_for_file(p.stem).encode(): p for p in REVIEWS_DIR.glob("*.parquet")}
    if not set(spaces) <= sources.keys():
        raise ValueError("Missing review partition")
    catalog = load_catalog(CATALOG, graph.ids)
    text = vectors(TEXT, graph.ids, 1024)
    image = vectors(IMAGE, graph.ids, 512, allow_null=True)
    for space in sorted(set(spaces), key=lambda s: (-int((spaces == s).sum()), s)):
        slots = np.flatnonzero(spaces == space)
        reviews = pl.read_parquet(sources[space], columns=["user_id", "parent_asin"])
        pairs = contributions(reviews, split=graph.split)
        del reviews
        index, offsets, cols, mass = align_weights(graph, space.decode(), pairs)
        features = ProfileFeatures(
            offsets=offsets,
            cols=cols,
            mass=mass,
            text=text[index],
            image=image[index],
            **{k: v[index] for k, v in catalog.items()},
            device=device,
        )
        del pairs, offsets, cols, mass
        for start in range(0, len(slots), batch_size):
            group = slots[start : start + batch_size]
            anchors = np.searchsorted(index, queries[group])
            yield group, index, features.batch(anchors, limit=limit)
        del features
        print(space.decode(), len(slots), "anchors", flush=True)


def training_data(graph, queries, pairs, device):
    if graph.split != "train":
        raise ValueError("Training requires train-only graph")
    if not len(pairs):
        raise ValueError("No validation pairs with both endpoints in the training graph")
    shape = (len(queries), CANDIDATES)
    x = np.zeros((*shape, len(FEATURES)), np.float16)
    valid = np.zeros(shape, bool)
    y = np.zeros(shape, bool)
    for slots, index, batch in profile_batches(graph, queries, device):
        width = batch.ids.shape[1]
        valid[slots, :width] = batch.valid.cpu().numpy()
        keys = queries[slots, None] * len(graph.ids) + index[batch.ids.cpu().numpy()]
        matches = np.searchsorted(pairs, keys).clip(max=len(pairs) - 1)
        y[slots, :width] = valid[slots, :width] & (keys == pairs[matches])
        x[slots, :width] = batch.x.half().cpu().numpy()
    return x, y, valid


def train(
    device=DEVICE, count=65000, *, destination=MODEL, fit_manifest=DATA / "eval/listwise-fit.txt"
):
    begin = perf_counter()
    graph = adjacency("train")
    anchors, pairs = validation_pairs(OUTPUT, graph.ids)
    chosen = sample(anchors, count, seed=SEED)
    queries = np.array(chosen)
    x, y, valid = training_data(graph, queries, pairs, device)
    elapsed = perf_counter() - begin
    state = fit(x, y, valid, device=device, seed=SEED)
    state.update(
        version=1,
        fit_split="validation",
        graph_sha256=graph_id(graph),
        queries=count,
        positives=int(y.sum()),
        seed=SEED,
        query_sha256=manifest(fit_manifest, [a.decode() for a in graph.ids[queries]]),
        inputs=input_hashes(),
    )
    destination.parent.mkdir(exist_ok=True, parents=True)
    tmp = destination.with_suffix(".tmp")
    tmp.write_bytes((json.dumps(state, allow_nan=False) + chr(10)).encode())
    tmp.replace(destination)
    print(
        "positives",
        state["positives"],
        "eligible queries",
        state["training_queries"],
        "initial/final loss",
        state["losses"][0],
        state["losses"][-1],
    )
    print("features", round(elapsed, 2), "total", round(perf_counter() - begin, 2))
    if device == "cuda":
        print("peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20)


REFIT_ATOL = 1e-5


def compare_state(expected, actual):
    """Require exact metadata and shapes. Measure floating-point drift separately."""
    if expected.keys() != actual.keys():
        raise ValueError("Checkpoint fields changed")
    differences = {}
    for key, value in expected.items():
        other = actual[key]
        if key not in {"mean", "scale", "parameters", "losses"}:
            if value != other:
                raise ValueError(f"Refit differs in {key}")
            continue
        if key != "parameters":
            value, other = {key: value}, {key: other}
        if value.keys() != other.keys():
            raise ValueError(f"Refit differs in {key}")
        errors = []
        for name, ref in value.items():
            left, right = np.asarray(ref, dtype=float), np.asarray(other[name], dtype=float)
            if (
                left.shape != right.shape
                or not np.isfinite(right).all()
                or not np.isfinite(left).all()
            ):
                raise ValueError(f"Invalid {key} array {name}")
            errors.append(float(np.max(np.abs(left - right))))
        differences[key] = max(errors)
    return differences


def verify(device=DEVICE, report=Path("benchmarks/partner-refit.json")):
    """Repeat training without replacing the released model or fit manifest."""
    expected = json.loads(MODEL.read_text(encoding="utf8"))
    reviews = {p.name: checksum(p) for p in sorted(REVIEWS_DIR.glob("*.parquet"))}
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with TemporaryDirectory() as folder:
        path = Path(folder) / MODEL.name
        begin = perf_counter()
        train(device, expected["queries"], destination=path, fit_manifest=path.with_suffix(".txt"))
        seconds = perf_counter() - begin
        actual = json.loads(path.read_text(encoding="utf8"))
    differences = compare_state(expected, actual)
    if any(value > REFIT_ATOL for value in differences.values()):
        raise ValueError(f"Refit numerical drift exceeds {REFIT_ATOL}: {differences}")
    evidence = {
        "model_sha256": checksum(MODEL),
        "identical_state": expected == actual,
        "max_absolute_error": differences,
        "absolute_tolerance": REFIT_ATOL,
        "reviews": reviews,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "torch": torch.__version__,
        "polars": pl.__version__,
        "seconds": round(seconds, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2)
        if device == "cuda"
        else None,
    }
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(evidence, indent=2) + chr(10), encoding="utf8")
    tmp.replace(report)
    print("Refit verified", differences)


def pack(batch, scores, index, *, layout=ROW):
    """Materialize final scores and the evidence that belongs to each selected candidate."""
    if batch.ids.shape[1] > np.iinfo(layout["proposal"]).max:
        raise ValueError("Proposal rank exceeds row layout")
    scores = scores.masked_fill(~batch.valid, -torch.inf)
    order = scores.argsort(dim=1, descending=True, stable=True)[:, :POOL]
    selected = scores.gather(1, order)
    data = (
        torch.stack(
            [
                selected,
                *(
                    batch.x[:, :, FEATURES.index(k)].gather(1, order)
                    for k in ("text", "image", "aa")
                ),
            ],
            dim=2,
        )
        .cpu()
        .numpy()
    )
    rows = np.zeros((len(data), POOL), dtype=layout)
    rows["item"] = -1
    out = rows[:, : order.shape[1]]
    out["item"] = index[batch.ids.gather(1, order).cpu().numpy()]
    out["score"], out["text"], out["image"] = data[:, :, 0], data[:, :, 1], data[:, :, 2]
    out["aa"] = np.expm1(data[:, :, 3])
    out["proposal"] = order.cpu().numpy() + 1
    invalid = np.isneginf(out["score"])
    out[invalid] = (-1, 0, 0, 0, 0, 0)
    return rows


def compile_rows(graph, queries, state, device):
    ranker = Ranker(state, device)
    result = np.empty((len(queries), POOL), dtype=ROW)
    for slots, index, batch in profile_batches(graph, queries, device):
        result[slots] = pack(batch, ranker(batch.x, batch.valid), index)
    return result


def build(device=DEVICE, *, report=Path("benchmarks/partner-build.json")):
    begin = perf_counter()
    digest = checksum(MODEL)
    state = json.loads(MODEL.read_text())
    if state["inputs"] != input_hashes() or state["fit_split"] != "validation":
        raise ValueError("Partner model training inputs changed")
    graph = adjacency("full")
    table = compile_rows(graph, np.arange(len(graph.ids)), state, device)
    if checksum(MODEL) != digest:
        raise ValueError("Partner model changed during compilation")
    path = publish(DEFAULT_PROFILES.parent, graph, table, {"model_sha256": digest})
    seconds = round(perf_counter() - begin, 2)
    info = json.loads(path.read_text(encoding="utf8"))
    data = path.parent / info["file"]
    if info["metadata"]["model_sha256"] != digest or checksum(data) != info["sha256"]:
        raise ValueError("Published index changed during verification")
    evidence = {
        "anchors": len(graph.ids),
        "limit": POOL,
        "model_sha256": digest,
        "table_sha256": info["sha256"],
        "storage_bytes": data.stat().st_size,
        "seconds": seconds,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2)
        if device == "cuda"
        else None,
    }
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(evidence, indent=2) + chr(10), encoding="utf8")
    tmp.replace(report)
    print(path, len(graph.ids), "anchors in", seconds, "s")
    if device == "cuda":
        print("peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "build", "verify"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default=DEVICE)
    args = parser.parse_args()
    {"train": train, "build": build, "verify": verify}[args.action](args.device)
