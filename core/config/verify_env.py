#!/usr/bin/env python3
"""Verify reachability of all amazan backing services.

Reads shared.yaml + .env, then pings each service endpoint.
Reports OK / FAIL per service.

Usage:
    uv run python core/config/verify_env.py
"""

from __future__ import annotations

import sys
from typing import NamedTuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from core.config.schema import SharedConfig


class ServiceResult(NamedTuple):
    name: str
    ok: bool
    detail: str = ""


def _check(url: str, expect_status: int = 200, expect_body: str | None = None) -> ServiceResult:
    try:
        req = Request(url, method="GET")
        with urlopen(req, timeout=5) as resp:
            body = resp.read().decode()
            status = resp.status
            if status != expect_status:
                return ServiceResult(url, False, f"HTTP {status} (expected {expect_status})")
            if expect_body and expect_body not in body:
                return ServiceResult(url, False, f"body missing expected text {expect_body!r}")
            return ServiceResult(url, True, f"HTTP {status}")
    except (URLError, HTTPError, OSError) as exc:
        return ServiceResult(url, False, str(exc))


def main() -> int:
    cfg = SharedConfig.create()

    print()
    print(f"  {'=' * 50}")
    print("  amazan — Service Verification")
    print(f"  {'=' * 50}")
    print(f"  Tier:   {cfg.deployment_tier}")
    print("  Config: shared.yaml + .env")
    print(f"  {'=' * 50}")
    print()

    checks: list[tuple[str, str, str | None]] = [
        ("MinIO", f"{cfg.minio_endpoint}/minio/health/live", "alive"),
        ("Qdrant", f"{cfg.qdrant_url}/collections", None),
        ("MLflow", f"{cfg.mlflow_tracking_uri}/health", None),
    ]

    results: list[tuple[str, ServiceResult]] = []
    for name, url, expect in checks:
        result = _check(url, expect_body=expect)
        results.append((name, result))

    # Print results
    for name, r in results:
        icon = "OK" if r.ok else "FAIL"
        print(f"  {icon:5s}  {name:8s}  {r.detail}")
        if not r.ok:
            print(f"       URL: {r.name}")

    passed = sum(1 for _, r in results if r.ok)
    total = len(results)
    print()
    print(f"  {'─' * 30}")
    print(f"  {passed}/{total} services reachable")
    print()

    if passed == total:
        print("  [OK]  All services reachable — .env is valid.\n")
        return 0

    print(f"  [FAIL]  {total - passed} service(s) unreachable. Likely causes:\n")
    for name, r in results:
        if not r.ok:
            sname = name.lower().replace("mlflow", "mlflow").replace("minio", "minio")
            print(f"     {name}:")
            print(f"       • Is {name} running?  kubectl -n amazan-infra get pods | grep {sname}")
            print(f"       • Port-forward?  kubectl -n amazan-infra port-forward svc/{sname}")
    print()
    return 1


if __name__ == "__main__":
    sys.exit(main())
