---
status: ready-for-dev
epic: 1
story: 1.2
title: k3s Cluster Setup (Runbook-led)
---

# Story 1.2: k3s Cluster Setup

**Status:** ready-for-dev
**Epic:** Epic 1 — Infra Foundation
**Dependencies:** Story 1.1 (project scaffolded)

## Runbook

Copy-paste these commands **one at a time** in a Linux/WSL2 terminal. Wait for the success signal before proceeding to the next step.

### Step 1: Install k3s

```bash
curl -sfL https://get.k3s.io | sh -
```

**Success signal:**
```bash
kubectl get nodes
```
Expect: single node in `Ready` state.

### Step 2: Verify system pods

```bash
kubectl get pods -A
```

Expect: all pods `Running` or `Completed` (coredns, local-storage-provisioner, metrics-server, traefik).

### Step 3: Install Helm CLI

```bash
curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
```

**Success signal:**
```bash
helm version
```
Expect: `v4.2.3+` (or later).

### Step 4: Label node for GPU workloads

```bash
kubectl label node $(hostname | tr '[:upper:]' '[:lower:]') nvidia.com/gpu=true --overwrite
```

(No output expected on success.)

### Step 5: Install NVIDIA device plugin

```bash
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin
helm repo update
helm install nvidia-device-plugin nvdp/nvidia-device-plugin \
  --namespace kube-system \
  --set runtimeClassName=nvidia
```

**Success signal:**
```bash
kubectl -n kube-system get pods -l app.kubernetes.io/name=nvidia-device-plugin
```
Expect: pod in `Running` state.

### Step 6: Verify GPU is visible to k8s

```bash
kubectl describe node $(hostname | tr '[:upper:]' '[:lower:]') | grep nvidia.com/gpu
```

Expect: `nvidia.com/gpu: 1`

## Report-back

When all 6 steps are done, run and share the output:

```bash
kubectl get nodes && echo "---" && kubectl describe node $(hostname | tr '[:upper:]' '[:lower:]') | grep nvidia.com/gpu && echo "---" && helm version && kubectl -n kube-system get pods -l app.kubernetes.io/name=nvidia-device-plugin
```

## Acceptance Criteria

- [ ] `kubectl get nodes` → single node `Ready`
- [ ] `kubectl describe node` → `nvidia.com/gpu: 1`
- [ ] `helm version` → `v4.2.3+`
- [ ] NVIDIA device plugin pod → `Running`
- [ ] All system pods → healthy (no CrashLoopBackOff)
