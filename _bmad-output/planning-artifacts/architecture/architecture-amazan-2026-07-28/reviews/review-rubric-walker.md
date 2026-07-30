# review-rubric-walker

**Lens:** the good-spine checklist — fixes the real divergence points and misses none; every AD's
Rule is enforceable and actually prevents its stated divergence; nothing under Deferred lets two
units diverge; named tech is verified-current; ratifies not contradicts brownfield (n/a: greenfield);
if a spec drove it, covers that spec's capabilities; no new AD weakens an inherited one; every
dimension the altitude owns is decided/deferred/open — a whole dimension left silent (especially the
operational/environmental envelope) is a finding.

## Verdict: PASS CONDITIONAL — clears once the AD-4 payload fix + the RAM/honest-tag reconciliations land

The spine fixes the right divergence points at feature altitude and the operational envelope is now
covered (AD-15 closed the operations dimension that was left silent). One divergence point is
currently missed (the payload schema — also flagged by reconcile-prd + adversarial-compat) and two
honest-tag gaps (also honest-tags findings) keep this conditional rather than clean.

## Findings

### HIGH — one divergence point missed (payload schema) [triply corroborated]
Carried verbatim from review-reconcile-prd #1 + review-adversarial-compat #1: AD-4 does not hold the
Qdrant payload field schema; the offline-preprocess writer and online-C4-filter reader can name a
field differently and the filter silently breaks. Fix: extend AD-4. The rubric "misses none" item
fails until this lands.

### MEDIUM — AD-6 RAM figure unreconciled/untagged
AD-6 "~11-15GB" predates AD-15's observability addition and carries no provenance tag (the user binding
rule: every number grounded or `[FLOOR]`/`[MEASURED]`). Fix: reconciled with AD-15 + tagged `[FLOOR]`.
(dup of review-reconcile-addendum #1 + honest-tags #3.)

### MEDIUM — AD-9 localhost-hop number untagged
AD-9 "hop ~1-5ms, inside the 300ms budget" is floor reasoning stated as bare fact. Fix: tag `[FLOOR]`.
(dup of honest-tags #2.)

### LOW — capability-map SM-3/SM-5 rows should cite AD-15
(dup of reconcile-prd #2.)

### Checklist pass-through (no finding)

- **Div divergence points covered (post-fix):** AD-1 dual-paradigm dep direction ✓ · AD-2 write/read
  ownership ✓ · AD-3 three ports config-switched ✓ · AD-4 shared config (payload after fix) ✓ ·
  AD-5 two tiers + honest latency ✓ · AD-6 k3s+Helm ✓ · AD-7 KFP+4 concerns ✓ · AD-8 Kubeflow subset ✓
  · AD-9 KServe RAW/ONNX/Triton-deferred ✓ · AD-10 Qdrant two-tier one ANNPort ✓ · AD-11 MLflow full ✓ ·
  AD-12 MinIO+DVC/MLflow split ✓ · AD-13 ranx stage + polars/no-pandas ✓ · AD-14 human-in-the-loop ✓ ·
  AD-15 observability RAM-bounded ✓.
- **AD Rule enforceable & prevents the divergence:** AD-1 (import lint + dep diagram) · AD-2
  (port read-only surface) · AD-3 (Port interfaces) · AD-4 (pydantic type-error) · AD-5 (config-switch
  + honest-tag convention — the tag discipline is convention-enforced, acceptable) · AD-6 (single
  cluster, Helm) · AD-7 (DAG is a KFP pipeline) · AD-8 (installed-via-Helm list) · AD-9
  (InferenceService manifests) · AD-10 (ANNPort+config) · AD-11 (code convention never-link-from-frontend)
  · AD-12 (bucket layout + dvc.yaml) · AD-13 (KFP stage + import lint no-pandas) · AD-14 (process
  invariant — build-phase working agreement, non-code, acceptable for spine) · AD-15 (Helm retention
  cap + no-link convention). All enforceable or convention-enforced-with-flag.
- **Deferred lets no two units diverge:** Triton (serving choice, not a divergence) · ColBERT
  (revisit path) · enterprise k8s (out) · GNN HPO sweep (not a spine call) · FAISS-vs-Qdrant
  (FAISS behind the SAME ANNPort, AD-3/10 cover) · p50 stretch. None hides a divergence. ✓
- **Named tech verified-current:** review-version-grounding PASS (3 bumps applied, obs versions
  confirmed). ✓
- **Brownfield ratify:** greenfield, n/a. ✓
- **Spec-driven coverage:** capability map covers C1-C5/FR-P1..P4/NFRs/SMs (payload gap = the miss).
- **No new AD weakens an inherited one:** AD-5 (CPU tier honest above NFR-S1, does NOT weaken NFR-S1) ·
  AD-6/15 (consistent with A1) · AD-8 (consistent with PRD §2.6) · AD-14/15 (additive). ✓
- **Every dimension decided/deferred/open:** deployment ✓(AD-5) · infra ✓(AD-6) · k8s/MLOps ✓(AD-7/8) ·
  serving ✓(AD-9) · storage ✓(AD-12) · metrics/eval ✓(AD-11/13) · config/secrets ✓(AD-4) ·
  **operations ✓(AD-15, previously silent — now closed)**. environments ✓(AD-5). provider strategy ✓(free
  tiers, AD-5). CI not an architecture-altitude concern (offline is KFP, not a CI runner) — acceptable
  omission. ✓

## Summary to parent

PASS CONDITIONAL → clear after AD-4 payload fix (high), AD-6 RAM reconcile+tag (medium), AD-9
hop tag (medium), capability-map SM-3/5 cite AD-15 (low). Operational dimension (the previously-silent
one) now closed by AD-15. No other dimension left silent.