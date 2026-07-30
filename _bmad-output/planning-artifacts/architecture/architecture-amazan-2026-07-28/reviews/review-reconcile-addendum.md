# review-reconcile-addendum

**Lens:** input reconciliation — does the spine agree with `addendum.md` (A1-A9), and does either
side carry a stale claim the other now contradicts?

**Method:** read `addendum.md` in full (A1 hardware envelope, A2 two-pipelines, A3 model ladder,
A4 text+reranker, A5 ANN, A6 GNN, A7 image acquisition [MEASURED], A8 category dist, A9 honest bars).

## Verdict: PASS w/ 1 medium cross-AD tension + 1 low cross-doc staleness (addendum-side, not a spine defect)

The inherited component stack (A1-A9) is carried read-only in the spine's Inherited Invariants and
is not re-litigated (correct). Two cross-doc items surface; one is a real cross-AD RAM tension the
spine should reconcile, the other is stale wording in the addendum that the spine does not share.

## Findings

### MEDIUM — AD-6 RAM budget figure does not reconcile with AD-15 observability

AD-6 states the live footprint on 24GB as "~11-15GB, single-user-at-a-time, tight but workable — the
Kubeflow-SUBSET call (AD-8) is what keeps it tractable." That figure was authored before AD-15 added
Prometheus + Grafana to the same k3s cluster. AD-15 pins observability as RAM-bounded (short
retention, explicit cap) — the right mitigation — but AD-6's headline RAM figure no longer includes
the observability footprint, so the two ADs read as slightly inconsistent to a future builder (~11-15GB
+ observability is ~12-17GB, still under 24GB but AD-6's number understates it).

**Fix (clear):** reconcile the two — add a clause to AD-6 (or AD-15) that observability sits within
the headroom via the AD-15 RAM-cap, and tag the RAM figure `[FLOOR]` (it is floor-reasoned memory
math, matching PRD NFR-C2's `[FLOOR]`). Honest provenance on the number; the cap is what keeps it
under the 24GB fit. (This is also an honest-tags item — see review-honest-tags #3.)

### LOW (cross-doc, NOT a spine defect) — addendum A2 still says "Next.js grid"

addendum §A2 (online-demo diagram, line ~49) labels the result grid "Next.js grid renders candidates".
The PRD + this spine commit to **Vite + React** (Next.js was explicitly rejected). This is
**addendum staleness**, not a spine defect — the spine correctly uses Vite (Stack + Structural Seed +
AD-1 mermaid all say Vite). Recommend the user update addendum §A2's diagram label so the addendum
does not contradict the PRD/spine. No spine edit.

### Confirmed landed (inherited read-only, not re-derived)

A1 6GB-VRAM/24GB-RAM envelope → AD-5/AD-6 ✓ (with the RAM reconciliation above) · A2 two-pipelines +
GNN entirely offline → AD-1/AD-2/AD-7 ✓ · A3 model ladder (ViT-B-16 primary, EVA/SigLIP quality-up and
ceiling/CUT) → inherited (Inherited Invariants + out-of-scope) ✓ · A4 BGE-M3 + bge-reranker-v2-m3
(GPU top-20-50, large on CPU toggle, rerank uplift +0.01-0.03) → AD-9/AD-11 ✓ · A5 Qdrant HNSW fp16
in system RAM + FAISS comparison → AD-10 ✓ · A6 GNN per-category GraphSAGE precomputed offline, no
hot-path traversal → AD-2/AD-7 + out-of-scope ✓ · A7 image acquisition `[MEASURED]` (1000/1000,
97 req/s, 0 throttle, 1.39GB embeddings, 3.9hr@50-worker; Option A stream→discard) → AD-2/AD-12
(cites the ~1.39GB object from NFR-C4) ✓ · A8 category dist → FR-P1 ✓ · A9 honest bars (CUT EVA>2B,
IN the chosen stack, OFF hot-path GNN/large rerank/>224, rejected fabricated horizons) → Inherited
Invariants + out-of-scope + AD-5 honesty ✓.

## Summary to parent

PASS w/ 1 medium (AD-6↔AD-15 RAM reconciliation + tag the figure) and 1 low cross-doc (addendum A2
"Next.js" stale — user to fix the addendum, not the spine). Component stack A1-A9 carried read-only
and not re-litigated; no contradiction.