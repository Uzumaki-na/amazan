# review-reconcile-prd

**Lens:** input reconciliation — does the spine carry every load-bearing requirement from the driving
PRD (`prd-amazan-2026-07-27/prd.md`), or did the AD structure quietly drop one? Especially qualitative
constraints (tone, feel, a hard boundary) the invariant shape tends to lose.

**Method:** read `prd.md` in full (§§1-6 + open items), map every capability / FR / NFR / SM to a
spine home, flag what did not land.

## Verdict: PASS with 1 high gap + 1 low cosmetic + carried-forward (non-blocker) notes

The capability map covers C1-C5, FR-P1..P4, the NFRs, and SM-1..6. One quiet gap: the **Qdrant
payload field schema** (the FR-P1 taxonomy + FR-P2 feature columns) written by offline preprocess
and read by C4 filters is not held in the shared contract — a real cross-stage divergence point the
AD structure let through.

## Findings

### HIGH — AD-4 does not hold the Qdrant payload field schema

The PRD's C4 (FR-4.1 category facet, FR-4.2 price filter, FR-4.3 quality/signal filters, FR-4.4
sort) reads **payload metadata** that offline preprocess writes (FR-P1 category_name, FR-P2
price/stars/reviews/isBestSeller/boughtInLastMonth normalized). AD-4's shared contract enumerates
embedding dims, ASIN key, collection + vector names, HNSW M/ef, registry names+aliases, deployment.tier
— but NOT the payload field names+types. Two units one level down (offline-preprocess writer vs
online-api-filter reader) could name a field differently (`price_cents` vs `price`,
`category_name` vs `catName`) and the C4 filter silently returns nothing. This is the exact class of
write/read mismatch AD-4 exists to prevent for embedding dims — payload fields are the same class.

**Fix (clear, at apply-fixes):** extend AD-4's Rule enumeration to include the Qdrant payload field
schema (names + types: the taxonomy + feature columns written by `offline/` preprocess, read by the
`api/` C4 filter) as part of the shared.yaml contract backed by the one pydantic schema. (Size: one
clause added to AD-4; no new AD.)

### LOW (cosmetic) — capability map SM-3/SM-5 should cite AD-15

`SM-3` row governs "NFR-S1 … KServe localhost hop + RAM HNSW; CPU tier honestly above" (AD-5/9/10)
and `SM-5` row "VRAM peak logged as a metric" (AD-11). Now that AD-15 backs SM-3 (live SLO p95
dashboard) and SM-5 (live RAM+VRAM peak dashboard) with telemetry, those rows should add `AD-15` to
their "Governed by" column. Cosmetic; keeps the map honest to the new AD.

### Carried forward (non-blocker — not dropped, correctly not fixed at spine altitude)

- **FR-1.3 find-exact confidence threshold** — PRD `[ASSUMPTION]` resolved-deferred (impl/tuning
  param, tuned on FR-P3 held-out). The spine correctly does not fix it (not an invariant; the
  capability map C1 names "find-exact confidence gate"). Not dropped — deferred to impl by the PRD itself.
- **FR-2.2 default similarity axis** — PRD `[ASSUMPTION]` (Textual or fused, settled cheaply at
  impl). Spine capability-map C2 ("ANNPort read of the three named vectors, axis-select in api") is
  silent on the default, which is correct: the default-axis choice is a UX call, not a divergence
  two builders would break system compat on. Acceptable to leave impl-owned.
- **FR-1.2 no-webcam** — inherited as out-of-scope (Inherited Invariants table). Carried. ✓

### Confirmed landed (no action)

C1→AD-1/2/3/9/10 ✓ · C2→AD-2/3/10 ✓ · C3→AD-1 + inherited no-inline-prose ✓ · C4→AD-1/10 ✓ ·
C5→web/FR-5.1/5.2/SM-6 ✓ · FR-P1..P4→AD-7/12 ✓ · NFR-S1→AD-5/9/10 ✓ · NFR-E1/E2→AD-5/9 ✓ ·
NFR-C1/C2→AD-10 ✓ · NFR-D1→AD-7/12 ✓ · Q1/Q2+SM-1..4→AD-13/11 ✓ · NFR-S2 stretch correctly NOT
declared ✓.

## Summary to parent

PASS w/ 1 high (payload-schema gap → extend AD-4), 1 low cosmetic (SM-3/SM-5 → cite AD-15), carried-
forward non-blockers honestly owned. Every other PRD requirement landed in a named spine home.