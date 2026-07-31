---
title: "Story 1.7: HF Spaces Tier 1 Config & Master Runbook"
status: done
epic: "1 — Infra Foundation"
---

# Story 1.7: HF Spaces Tier 1 Config & Master Runbook

**Status:** ✅ Done

## Acceptance Criteria

- **AC1 — `deploy/hf-spaces/` created:** ✅
  - `Dockerfile` — multi-stage CPU-only build (python:3.12-slim, CPU torch, no GPU deps)
  - `requirements.txt` — pinned CPU-only packages
  - `qdrant-export.sh` — exports Qdrant snapshot for embedded mode; falls back to point-by-point scroll via qdrant_client if snapshot API unavailable
  - `README.md` — deploy steps for HF Spaces UI (Docker Space option, env vars, Tier 0 vs Tier 1 comparison)

- **AC2 — `deploy/runbook.md` compiled:** ✅
  - All 10 Epic 1 steps in order (Steps 1-9 executable, Step 10 deferred for KFP/KServe)
  - Each step includes: exact PowerShell command, what it does, success signal, verify command, report-back prompt
  - Adapted for **Minikube** (not k3s as originally written) and **Windows/PowerShell**
  - Includes quick reference section with port-forwards, restarts, and credentials table

## Files Created

| File | Purpose |
|------|---------|
| `deploy/hf-spaces/Dockerfile` | Multi-stage build: builder installs ML deps, runtime copies site-packages + workspace |
| `deploy/hf-spaces/requirements.txt` | Pinned CPU-only packages for reference |
| `deploy/hf-spaces/qdrant-export.sh` | Snapshot export for embedded Qdrant mode |
| `deploy/hf-spaces/README.md` | HF Spaces deploy instructions |
| `deploy/runbook.md` | Compiled master runbook from all Epic 1 stories |

## Notes

- HF Spaces config is a **preparation artifact** — it can't be tested without actually deploying to HF Spaces. Ready when needed.
- Runbook adapted for our actual Minikube/Docker Desktop environment (not the k3s originally planned in the epic).
- GPU note: NVIDIA device plugin auto-enabled by `minikube start --gpus nvidia`, no manual `helm install nvdp ...` needed (differs from original k3s runbook).