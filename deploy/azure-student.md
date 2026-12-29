# Azure student deployment decision

## Recommendation

Keep the 1.36 million product pipeline on the laptop. Publish the evidence and
a reproducible container first. Deploy the small CPU API only if a persistent
interactive link will help a reviewer. Swagger at /docs already provides a
client. Link /demo alongside it for four working requests, including a camera
bundle and an explanation. A frontend can wait.

The /api/v1 sandbox uses 12 synthetic products, token matches, color swatches and a tiny
graph. It demonstrates API contracts and interaction design. It cannot
substantiate the GPU benchmarks. State this beside any public link. The /showcase routes serve 576 frozen anchors
from the actual listwise model with anonymous product codes and illustrative
prices. They carry no catalog images, titles or review text. Review distribution
terms before adding identifiable content. The demo enforces a 2 MiB POST limit,
four megapixels per image, eight simultaneous requests, and a per-peer token
bucket (burst 30, refill one per second). Limits apply per process. Health
probes bypass admission controls. Metrics are disabled for the demo.
Configure trusted ingress addresses and gateway quotas before going public.
Keep unrestricted live search, training, DVC, MinIO, MLflow and Qdrant private.

## Evidence and costs

A local Linux Docker run of deploy/demo/Dockerfile with --cpus 0.25,
--memory 512m, a read-only root filesystem and 64 MiB /tmp returned /ready
after 15.48 seconds including polling. The four /demo examples succeeded,
/docs returned 200, and cgroup memory.peak reached 160,346,112 bytes (153 MiB).
The local image size was 359,081,036 bytes. This single cold launch during
indexing excludes cloud scheduling and image pull time.

Use Azure Container Apps Consumption with [0.25 vCPU and 0.5 GiB](https://learn.microsoft.com/en-us/azure/container-apps/containers),
[HTTP ingress, minimum zero and maximum one replica](https://learn.microsoft.com/en-us/azure/container-apps/scale-app).
Expect startup delays after inactivity. A single replica limits cost and
throughput. It provides no redundancy.

[Consumption pricing](https://azure.microsoft.com/en-us/pricing/details/container-apps/)
lists monthly grants per subscription of 180,000 vCPU-seconds, 360,000
GiB-seconds and two million requests. At this allocation each compute
allowance corresponds to 200 fully billed replica-hours if otherwise unused.
An always-active 30-day replica consumes 720 hours. Idle time before scale-in,
registry storage, builds, network egress and logging can affect the bill.
A replica cap and budget alert do not guarantee zero spend.
[Azure for Students](https://azure.microsoft.com/en-us/free/students/) advertises
$100 credit. Verify the actual credit, expiry, allowed regions, quotas and
spending limit on the selected subscription before creating resources.

## Optional deployment runbook

1. Run the backend checks and docker compose up --build --wait locally.
   Test /ready, /docs and every example from /demo. Review image vulnerabilities
   and dependencies before publishing. Keep the Dockerfile-specific allowlist.
2. Build a Linux amd64 image from the repository root. Use a registry you
   control and publish only the demo image after reviewing its contents.
   Resolve the immutable digest. A private Azure registry should use managed
   identity with pull permission. The example assumes an already accessible
   public image. Never include .env files, DVC credentials or local models.
3. In Azure select the student subscription, configure budget alerts, create
   a dedicated resource group and Consumption environment, and choose minimal
   log retention. Avoid dedicated nodes, AKS, a database or GPU reservations.
   Start with internal ingress. Use the [CLI reference](https://learn.microsoft.com/en-us/cli/azure/containerapp)
   to check the installed CLI and extension. Replace the shell variables below.

```sh
docker build --platform linux/amd64 -f deploy/demo/Dockerfile -t "$IMAGE_TAG" .
# After review and registry publication, IMAGE_DIGEST includes registry/repo@sha256:...
az containerapp create --name amazan-demo --resource-group "$GROUP" \
  --environment "$ENVIRONMENT" --image "$IMAGE_DIGEST" \
  --ingress internal --target-port 8000 --transport auto \
  --cpu 0.25 --memory 0.5Gi --min-replicas 0 --max-replicas 1
```

4. Configure HTTP startup and readiness probes on /ready with at least 90
   seconds startup allowance. Before external ingress, enforce authentication
   or IP restrictions and gateway request-size and rate limits, especially for image
   uploads. Restrict metrics and operational endpoints. Avoid logging request
   bodies. Use HTTPS only. If anonymous traffic cannot be bounded economically,
   keep the demo local. Validate from an allowed client after enabling ingress.
5. Monitor cold start, errors, memory, requests and daily spend. Confirm
   replicas return to zero after idle periods. Keep the last verified image
   digest for rollback. Remove the dedicated resources after the review and
   check for remaining registry, workspace and networking charges.

## Full-service release blockers

* The existing stack is single-node. Its Minikube hostPath volume reports a
  10 GiB claim but shares the larger host filesystem. Size real persistent
  storage for simultaneous collections, optimizer scratch space and snapshots.
* DVC stores inputs and a build marker. It does not back up the running
  collection. Exercise a snapshot restore and verify it against source data.
* Require authenticated service access, isolated databases, managed secrets,
  TLS, abuse controls, dependency and image scanning, alerting and a rollback
  drill before production. Test sustained workloads and node failure under
  representative resource limits. A short local soak cannot establish an SLA.
* Review and commit the pending source, lockfiles, tests, workflow and
  evidence together. Test a fresh clone in hosted CI before publishing a tag.
