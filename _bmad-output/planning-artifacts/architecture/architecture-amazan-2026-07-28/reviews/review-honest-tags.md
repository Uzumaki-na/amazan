# review-honest-tags

**Lens (binding project guardrail):** every number is grounded in a fetched source or honestly tagged
`[FLOOR]`/`[MEASURED]` per PRD §6 glossary (`[FLOOR]` = floor-reasoned from first principles, not
freshly cited; `[MEASURED]` = probed this session, e.g. A7.3); no fabricated horizons; Tier-1 latency
honestly *above* NFR-S1 (not dressed as 300ms); RAM honesty on 24GB; inherited tags handled (the A7
image numbers are genuinely `[MEASURED]`; HNSW memory is `[FLOOR]`); NFR-S2 stretch stays
not-declared.

## Verdict: 1 HIGH provenance overclaim + 2 MEDIUM untagged `[FLOOR]` numbers → all clear fixes

The spine is honest in *intent* everywhere (CPUs-not-300ms, no BEIR-SOTA, NFR-S2 not declared, CUT
list honored). But three numeric claims lack correct provenance — and one actively misuses the
`[MEASURED]` tag, which is exactly the fabrication-adjacent lapse this lens exists for.

## Findings

### HIGH — AD-5 misuses `[MEASURED]` on the Tier-1 (HF Spaces) latency

AD-5 Rule: "its latency is honestly tagged as `[MEASURED]` above NFR-S1, not as 300ms." The PRD §6
glossary defines `[MEASURED]` = **probed this session** (e.g. A7.3's 1000/1000 image probe). The
Tier-1 HF Spaces CPU latency has **NOT been probed** — there is no measured number anywhere in the
PRD/addendum for it, and the spine cites none. Tagging it `[MEASURED]` overclaims provenance. (The
surrounding claim — "above NFR-S1, not 300ms" — IS honest; the *tag* is the lapse.)

**Fix (clear):** AD-5 `[MEASURED]` → `[FLOOR]` — floor-reasoned above NFR-S1 (CPU ViT-B-16/BGE-M3 +
CPU rerank on a 16GB Spaces container is floor-slower than the 4050 GPU path, likely seconds), "to be
measured at deploy — never dressed as 300ms". Keep the honesty claim; correct the provenance tag.

### MEDIUM — AD-9 "hop ~1-5ms" is an untagged `[FLOOR]` assertion

AD-9 Rule: "the query service calls KServe InferenceServices … over localhost (hop ~1-5ms, inside
the 300ms budget)." That ~1-5ms is floor-reasoned (in-cluster localhost HTTP), not fetched from a
source. The user binding rule: every number grounded OR honestly tagged. Stated as bare fact it
dresses a `[FLOOR]` as measured.

**Fix (clear):** "over localhost (`[FLOOR]` hop ~1-5ms, inside the 300ms budget)."

### MEDIUM — AD-6 "~11-15GB" RAM is an untagged `[FLOOR]`, unreconciled with AD-15

AD-6: "~11-15GB, single-user-at-a-time, tight but workable" — floor-reasoned memory math (matches PRD
NFR-C2 `[FLOOR]`), and it predates AD-15's observability footprint. Two lapses in one: no provenance
tag, and the figure doesn't include Prometheus+Grafana.

**Fix (clear):** tag `[FLOOR]` + reconcile with AD-15 (observability sits within the headroom via
the AD-15 RAM-cap → ~12-17GB `[FLOOR]`, still under 24GB). (dup review-reconcile-addendum #1.)

### Tagging audit (otherwise honest — no finding)

- **Tier-1 latency direction:** "above NFR-S1, not 300ms" ✓ — honest. (tag fix above is the only issue.)
- **NFR-S2 stretch:** correctly NOT declared, in Deferred with revisit condition ✓ — honest.
- **Fabricated horizons:** none present. The spine rejects claiming CPU tier = 300ms (AD-5);
  inherited out-of-scope rejects hot-path GNN traversal, webcam capture, BEIR-SOTA, >2B encoders,
  sub-ms rerank over 1M; Deferred holds Triton/ColBERT/enterprise-k8s. ✓
- **Inherited `[MEASURED]` handling:** A7 image numbers (1000/1000, 97 req/s, 0 throttle, 1.39GB,
  3.9hr@50-worker) are genuinely `[MEASURED]` (probed A7.3 — PRD §3.2 NFR-C3/C4). The spine's AD-12 cites
  "≈ the ~1.39GB object from NFR-C4" with the NFR ref carrying provenance ✓. (Could optionally add the
  `[MEASURED]` tag inline — low, not required since the NFR-C4 ref carries it.)
- **Inherited `[FLOOR]` handling:** the ~2.8-4.5GB HNSW memory (NFR-C2) and the GNN per-slice ≤2hr
  (NFR-C5) are `[FLOOR]` per the PRD; the Inherited Invariants summary doesn't re-tag (acceptable —
  the PRD is the provenance source for inherited numbers) ✓.
- **RAM honesty on 24GB:** AD-6 figure, once tagged `[FLOOR]` and reconciled with AD-15, is honest ✓.
- **Latency sum (NFR-S1):** the spine attributes the 300ms bar to "KServe localhost hop + RAM-resident
  HNSW" (AD-9/AD-10), not an asserted number — floor per-stage numbers live in the PRD/addendum, not
  re-asserted in the spine ✓.

## Summary to parent

1 high (AD-5 `[MEASURED]`→`[FLOOR]` on Tier-1 latency — overclaim, the real find), 2 medium (AD-9
hop-tag, AD-6 RAM-tag+reconcile — untagged `[FLOOR]` numbers). All clear fixes at apply-fixes. No
fabricated horizons; NFR-S2 stays not-declared; inherited `[MEASURED]`/`[FLOOR]` handled.