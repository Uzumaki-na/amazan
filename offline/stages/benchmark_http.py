"""Closed-loop local HTTP workload with stage timings and strict success accounting."""

import argparse
import asyncio
import hashlib
import json
import re
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from core.tests._bench_p95_3_10 import QUERIES
from offline.stages.neighbors import DATA


def stage_times(header):
    return {name: float(ms) for name, ms in re.findall(r"([a-z_]+);dur=([0-9.]+)", header)}


def percentiles(values):
    if not values:
        return {}
    return {f"p{p}": round(float(np.percentile(values, p)), 2) for p in (50, 95, 99)}


def gpu_stats(samples):
    if not samples:
        raise RuntimeError("No GPU samples received for this load level")
    usage, mib = zip(*samples, strict=True)
    return {
        "samples": len(samples),
        "device_memory_peak_mib": max(mib),
        "mean_gpu_utilization_pct": round(sum(usage) / len(usage), 2),
    }


@asynccontextmanager
async def gpu_sampler(index):
    """Optional device-wide sampling. Start once so launch cost stays outside timed runs."""
    samples = []
    if index is None:
        yield samples
        return
    proc = await asyncio.create_subprocess_exec(
        "nvidia-smi",
        "-i",
        str(index),
        "--query-gpu=utilization.gpu,memory.used",
        "--format=csv,noheader,nounits",
        "--loop-ms=200",
        stdout=asyncio.subprocess.PIPE,
    )

    async def read_sample():
        line = await proc.stdout.readline()
        if not line:
            raise RuntimeError("nvidia-smi stopped reporting device statistics")
        usage, mib = line.split(b",")
        return int(usage), int(mib)

    async def collect():
        while True:
            samples.append(await read_sample())

    task = None
    try:
        await asyncio.wait_for(read_sample(), 15)
        task = asyncio.create_task(collect())
        yield samples
    finally:
        if proc.returncode is None:
            proc.terminate()
        if task:
            task.cancel()
        await proc.wait()
        if task:
            await asyncio.gather(task, return_exceptions=True)


async def measure(
    client, level, count, options, *, cases=QUERIES, model=None, expected=None, modality="query"
):
    if min(level, count) < 1 or not len(cases):
        raise ValueError("Expected positive concurrency and requests")
    waits = []
    positions = []
    errors = Counter()
    stages = defaultdict(list)
    jobs = iter(range(count))

    async def worker():
        for i in jobs:
            case = cases[i % len(cases)]
            start = perf_counter()
            try:
                if model:
                    resp = await client.get(
                        f"/api/v1/similar/{case}",
                        params={
                            "axis": "bought-together",
                            "limit": 10,
                            "partner_model": model,
                            "unseen_only": True,
                        },
                    )
                else:
                    resp = await client.post("/api/v1/search", json={modality: case, **options})
                resp.raise_for_status()
                data = resp.json()
                if data.get("degraded"):
                    errors["degraded"] += 1
                    continue
                if not data["total"]:
                    raise ValueError("Empty result")
                if model:
                    items = data["results"]
                    if len(items) != 10 or case in {r["asin"] for r in items}:
                        raise ValueError("Invalid partner result")
                    if model == "listwise" and "listwise_score" not in items[0]["evidence"]:
                        raise ValueError("Missing compiled scores")
                ms = 1000 * (perf_counter() - start)
                if expected is not None:
                    ranked = ([data["found"]] if data["found"] else []) + data["similar"]
                    target = expected[case]
                    pos = next((i for i, p in enumerate(ranked[:10], 1) if p["asin"] == target), 0)
                    positions.append(pos)
                waits.append(ms)
                for name, ms in stage_times(resp.headers.get("server-timing", "")).items():
                    stages[name].append(ms)
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                key = (
                    str(exc.response.status_code)
                    if isinstance(exc, httpx.HTTPStatusError)
                    else type(exc).__name__
                )
                errors[key] += 1

    begin = perf_counter()
    await asyncio.gather(*(worker() for _ in range(level)))
    elapsed = perf_counter() - begin
    result = {
        "concurrency": level,
        "requests": count,
        "successes": len(waits),
        "errors": dict(errors),
        "successful_rps": round(len(waits) / elapsed, 2),
        "success_ms": percentiles(waits),
        "stage_ms": {k: percentiles(v) for k, v in stages.items()},
    }

    if positions:
        result["known_item"] = {
            "hit_at_1": positions.count(1) / len(positions),
            "hit_at_10": sum(bool(i) for i in positions) / len(positions),
            "mrr_at_10": sum(1 / i for i in positions if i) / len(positions),
        }
    return result


def workload(name, size):
    if name == "repeated":
        return QUERIES, "20 repeated text queries after one warm pass", None
    if name == "image":
        import base64
        import io

        from PIL import Image, ImageDraw

        # Generated once outside the timing loop. These are transport/compute
        # probes, never judgments of visual relevance.
        rng = np.random.default_rng(42)
        cases = []
        for _ in range(size):
            colors = rng.integers(0, 256, size=(2, 3)).tolist()
            img = Image.new("RGB", (224, 224), tuple(colors[0]))
            x, y = rng.integers(40, 115, size=2).tolist()
            ImageDraw.Draw(img).rectangle((x, y, x + 85, y + 85), fill=tuple(colors[1]))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            cases.append(base64.b64encode(buf.getvalue()).decode())
        return cases, "Distinct synthetic 224x224 PNG uploads. Latency only.", None
    if name == "unique":
        import polars as pl

        from offline.stages.benchmark_lookup import fresh

        catalog = (
            pl.scan_parquet(DATA / "features/enriched.parquet")
            .select("asin", "title")
            .gather_every(127)
            .collect(engine="streaming")
        )
        examples = fresh(catalog, n=(size + 1) // 2)[:size]
        labels = {q: asin for _, q, asin in examples}
        if len(labels) != size:
            raise ValueError("Expected distinct title probes")
        return (
            list(labels),
            "Distinct five-token title fragments. Known-item retrieval only.",
            labels,
        )
    with np.load(DATA / "graph/neighbors-full.npz", allow_pickle=False) as graph:
        ids = graph["ids"]
    return (
        np.random.default_rng(42).choice(ids, size, replace=False).astype(str).tolist(),
        ("Distinct anchors with graph history, ten unseen partners each, seed 42"),
        None,
    )


async def main(args):
    if args.requests <= 0 or min(args.levels) <= 0:
        raise ValueError("Positive levels and request counts required")
    counts = [max(args.requests, level) for level in args.levels]
    modality = "image" if args.workload == "image" else "query"
    warm_count = len(QUERIES)
    cases, description, labels = workload(args.workload, warm_count + sum(counts))
    model = args.workload if args.workload in ("listwise", "pairwise") else None
    async with (
        httpx.AsyncClient(base_url=args.url, timeout=120, trust_env=False) as client,
        gpu_sampler(args.gpu) as samples,
    ):
        health = (await client.get("/health")).raise_for_status().json()
        (await client.get("/ready")).raise_for_status()
        options = {} if args.rerank_k is None else {"rerank_k": args.rerank_k}
        if args.title_lookup:
            options["title_lookup"] = True
        warm = await measure(
            client, 1, warm_count, options, cases=cases, model=model, modality=modality
        )
        if warm["errors"]:
            raise RuntimeError(warm)
        result = {
            "workload": args.workload,
            "options": options,
            "protocol": "Loopback HTTP, closed loop. " + description,
            "sample_sha256": hashlib.sha256(chr(10).join(cases).encode()).hexdigest(),
            "tier": health["tier"],
            "startup_vram_bytes": health["vram_bytes"],
            "runs": [],
        }
        if args.gpu is not None:
            result["gpu_sampling"] = (
                f"Device {args.gpu}, 200 ms nvidia-smi, includes other processes"
            )
        offset = warm_count
        for level, count in zip(args.levels, counts, strict=True):
            group = cases if args.workload == "repeated" else cases[offset : offset + count]
            if args.workload != "repeated" and len(group) != count:
                raise ValueError("Incorrect probe count")
            samples.clear()
            stats = await measure(
                client,
                level,
                count,
                options,
                cases=group,
                model=model,
                expected=labels,
                modality=modality,
            )
            if args.gpu is not None:
                stats["gpu"] = gpu_stats(samples)
            result["runs"].append(stats)
            print(level, stats["successful_rps"], stats["success_ms"], stats["errors"], flush=True)
            offset += count
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + chr(10), encoding="utf8")
        if any(row["errors"] for row in result["runs"]):
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    text_options = parser.add_mutually_exclusive_group()
    text_options.add_argument("--rerank-k", type=int)
    text_options.add_argument("--title-lookup", action="store_true")
    parser.add_argument("--gpu", type=int, help="Sample a local NVIDIA device by index")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 5, 10, 25, 50])
    parser.add_argument(
        "--workload",
        choices=["repeated", "unique", "pairwise", "listwise", "image"],
        default="repeated",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.out = args.out or Path(f"benchmarks/http-{args.workload}.json")
    if (args.rerank_k is not None or args.title_lookup) and args.workload not in (
        "unique",
        "repeated",
    ):
        parser.error("Reranking and title lookup require a text workload")
    asyncio.run(main(args))
