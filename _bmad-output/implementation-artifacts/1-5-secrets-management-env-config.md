---
title: "Story 1.5: Secrets Management & .env Configuration"
status: done
epic: "1 — Infra Foundation"
---

# Story 1.5: Secrets Management & .env Configuration

**Status:** ✅ Done

## Acceptance Criteria

All ACs verified:

- **AC1 — `.env` populated with real values:** ✅ All variables filled from Helm install outputs (MinIO: minioadmin/minioadmin, Postgres: mlflow/$pgpass, Qdrant: http://localhost:6333, MLflow: http://localhost:5000)
- **AC2 — `.env` is in `.gitignore`:** ✅ .env in core/config/ is covered by the root .gitignore (which has `.env`)
- **AC3 — `.env.example` updated with annotations:** ✅ Updated with per-field comments, PG_HOST now shows `localhost` with a comment explaining the k8s-internal alternative
- **AC4 — Verification script created:** ✅ See `core/config/verify_env.py`

## Files

| File | Action | Notes |
|------|--------|-------|
| `core/config/.env` | kept (existed from earlier work) | Real dev credentials |
| `core/config/.env.example` | updated | PG_HOST uses `localhost` (port-forward pattern) with comment explaining k8s-internal DNS alternative |
| `core/config/verify_env.py` | created | pings MinIO, Qdrant, MLflow health endpoints; reports OK/FAIL per service |

## Verification Script

```bash
uv run python core/config/verify_env.py
```

Output example:
```
  ==================================================
  amazan — Service Verification
  ==================================================
  Tier:   k3s-gpu
  Config: shared.yaml + .env
  ==================================================

  OK    MinIO     HTTP 200
  OK    Qdrant    HTTP 200
  OK    MLflow    HTTP 200

  ──────────────────────────────
  3/3 services reachable

  [OK]  All services reachable — .env is valid.
```

## What was done

1. Verified `.env` has all needed variables populated from Helm install credentials
2. Synced `.env.example` to match the actual `.env` structure with proper annotations
3. Created `verify_env.py` — reads SharedConfig from `shared.yaml` + `.env`, then pings each service via HTTP. Uses only stdlib (`urllib`) to avoid new dependencies
4. No changes to `shared.yaml`, `schema.py`, or `.gitignore` needed