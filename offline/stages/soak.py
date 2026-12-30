"""Sustained mixed local load. Include failed and degraded responses in the gate."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

import httpx

from offline.stages.benchmark_http import measure, workload

MIX = {"listwise": 4, "pairwise": 1, "unique": 3, "image": 2}


async def window(client, cases, duration):
    start = perf_counter()

    async def stream(name, workers):
        results = []
        offset = 0
        while perf_counter() - start < duration or not results:
            batch = workers * 8
            pool = cases[name]
            probes = [pool[(offset + i) % len(pool)] for i in range(batch)]
            offset += batch
            stats = await measure(
                client,
                workers,
                batch,
                {"rerank_k": 8} if name == "unique" else {},
                cases=probes,
                model=name if name in ("pairwise", "listwise") else None,
                modality="image" if name == "image" else "query",
            )
            results.append(stats)
        return {
            "requests": offset,
            "successes": sum(x["successes"] for x in results),
            "batches": len(results),
            "worst_batch_p95_ms": max(
                (r["success_ms"]["p95"] for r in results if r["successes"]), default=None
            ),
            "errors": [x["errors"] for x in results if x["errors"]],
        }

    groups = dict(
        zip(MIX, await asyncio.gather(*(stream(*pair) for pair in MIX.items())), strict=True)
    )
    elapsed = perf_counter() - start
    return dict(
        seconds=round(elapsed, 3),
        groups=groups,
        successful_rps=round(sum(v["successes"] for v in groups.values()) / elapsed, 2),
    )


async def run(seconds, windows):
    if seconds < 1 or windows < 1:
        raise ValueError("Invalid duration")
    cases = {k: workload(k, 512)[0] for k in MIX}
    report = dict(
        workers=MIX,
        protocol="Closed loop, cyclic 512 probes per workload, depth 8 text, "
        "synthetic PNG, ten partners. "
        "Worst p95 across eight requests per worker per batch.",
        windows=[],
    )
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8765", timeout=30, trust_env=False
    ) as client:
        for _ in range(windows):
            (await client.get("/ready")).raise_for_status()
            result = await window(client, cases, seconds)
            report["windows"].append(result)
            print(result, flush=True)
        (await client.get("/ready")).raise_for_status()
    Path("benchmarks/soak.json").write_text(json.dumps(report, indent=2) + chr(10))
    if any(
        g["requests"] != g["successes"] for r in report["windows"] for g in r["groups"].values()
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=45)
    parser.add_argument("--windows", type=int, default=3)
    args = parser.parse_args()
    asyncio.run(run(args.seconds, args.windows))
