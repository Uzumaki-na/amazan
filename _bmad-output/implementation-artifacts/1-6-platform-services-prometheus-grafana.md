---
title: "Story 1.6: Platform Services — Prometheus + Grafana"
status: done
epic: "1 — Infra Foundation"
---

# Story 1.6: Platform Services — Prometheus + Grafana

**Status:** ✅ Done (partial — KFP and KServe deferred to start of their respective epics)

## What was deployed

**Prometheus + Grafana** via `prometheus-community/kube-prometheus-stack` in namespace `monitoring`.

| Pod | Status |
|-----|--------|
| `prometheus-grafana-*` | 3/3 Running |
| `prometheus-kube-prometheus-operator-*` | 1/1 Running |
| `prometheus-kube-state-metrics-*` | 1/1 Running |
| `prometheus-prometheus-kube-prometheus-prometheus-0` | 2/2 Running |
| `prometheus-prometheus-node-exporter-*` | 1/1 Running |

**Helm values passed:**
- `grafana.adminPassword=admin`
- `prometheus.prometheusSpec.resources.requests.memory=1Gi`
- `grafana.resources.requests.memory=256Mi`
- `alertmanager.enabled=false` (saves ~500MB RAM)

## Deferred

- **KFP (Kubeflow Pipelines)** — will deploy when Epic 2 (Offline Pipeline) starts
- **KServe** — will deploy when Epic 3 (Search API) starts

Rationale: both are heavy and not needed yet. Prometheus/Grafana provides immediate observability value without exceeding Minikube's 8GB RAM.

## Access

```powershell
kubectl -n monitoring port-forward svc/prometheus-grafana 3000:80
# Open http://localhost:3000  (admin / admin)
```

## Verify

```powershell
kubectl -n monitoring get pods
# Expect all pods Running
curl -s http://localhost:3000/api/health
# → {"commit":"...","database":"ok",...}
```