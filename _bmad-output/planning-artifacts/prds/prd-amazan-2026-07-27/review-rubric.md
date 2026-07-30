# PRD Quality Review — amazan

> Generated in-parent (fallback) after both reviewer subagents terminated on a provider API error ("malformed response"). Rubric per `assets/prd-validation-checklist.md`. Run during Finalize, so no HTML synthesis report is produced — findings stay in-conversation.

## Overall verdict

The PRD is **strong overall**: decision-ready, free of theater, strategically coherent around a real thesis (graph-aware multimodal retriever + explainability, on a 6 GB-VRAM laptop, with honest quality bars), and exemplary scope-honesty (a standout §2.6 out-of-scope list riding on locked memlog decisions + counter-metric discipline on every Success Metric). No broken or thin dimensions. Two honest gaps survive into polish, both downstream-usability artifacts: a formal **Glossary** is absent (chain-top PRD feeding architecture→stories), and **FR-1.3** specifies the confidence-gate *behaviour* but leaves its *trigger point* (the threshold) deferred as `[ASSUMPTION]`. Grade: **Good, leaning Excellent after polish.**

## Decision-readiness — **strong**

Decisions are stated as decisions and trade-offs name what was given up, not just what was chosen: §2.6 lists seven out-of-scope items each tied to a locked decision (memlog #12/#13/#14/#15/#19); addendum §A3 names CUT image towers with the forfeited quality; §A7.5 documents the slice being *dropped* per the user's "same-or-better metrics" gate with the lost coverage-dependent-metric honesty; NFR-S2 is explicitly *not* promoted to a declared NFR with the fabricated-horizon rationale inline (§3.1). The two `[NOTE FOR PM]` callouts were at real (not safe-checkpoint) tensions and are now resolved in Open items. No rhetorical open-questions.

### Findings
- **low** No formal Assumptions Index (§2 `[ASSUMPTION]` tags) — the three `[ASSUMPTION]`s (FR-1.2, FR-1.3, FR-2.2) are triaged in the Open-items section but not collected in an indexed table; the inline↔index roundtrip is implicit. *Fix:* the Open-items triage already serves the function; optionally add a 3-row Assumptions Index appendix for downstream cleanliness.

## Substance over theater — **strong**

No persona theater (one UJ with a single named protagonist, Maya, carrying inline context — not a fur-persona set). No innovation theater (the heterogeneous graph + GNN + named switchable axes + explainability drives concrete FRs: FR-2.1 puts the GNN differentiator *in the demo*, FR-3.2 makes explanation axis-aware). No NFR theater (§3 thresholds are product-specific: p95 ≤300 ms with a per-stage breakdown, recall@10 ≥0.95, 1.36M × 1024-d fp16, ≤2 hr/slice — not "scalable/secure/reliable" boilerplate). No Vision theater (intro is pinned to the 1.36M corpus + 6 GB VRAM + portfolio/interview framing — would not swap into another PRD). Counter-metrics are present on every SM, directly answering the "metrics that just measure activity" tell. The hero ride (FR-5.1) is the only theater-adjacent element and it is bounded by FR-5.2 + §2.6 (defer to v2 if it expands to bespoke 3D) — earned and guarded.

## Strategic coherence — **strong**

A real thesis: multimodal + graph-aware retriever with explainability, demonstrated honestly on constrained hardware. Feature prioritization serves the thesis — the named axes (FR-2.1) make the GNN work *visible* per memlog #8 ("keeps the graph/GNN differentiator visible in the demo"). Success Metrics validate the *retrieval-quality* thesis (SM-1 beat-BM25, SM-2 per-stage uplift as the dense→rerank→GNN story, SM-4 ANN recall) rather than vanity activity metrics, and SM-3 binds the "feels-responsive" NFR thesis to a measured p95. Counter-metric discipline (anti-gaming) is stated explicitly.

### Findings
- **low** SM-6 "demo comprehensibility" is slightly soft, but its counter-metric (ride duration / scope-creep) guards the real scope risk, so defensible.

## Done-ness clarity — **adequate**

Most FRs carry a testable consequence: FR-2.1 (three axes must produce distinct rankings), FR-2.3 (a click re-ranks the grid with no navigation away), FR-2.4 (same/adjacent-category filter with a "search all" escape), FR-3.1 (a click opens a panel), FR-3.2 (panel content varies by active axis), FR-4.x (standard filter/sort/chips), FR-5.x (bounded-duration ride + hard transition), FR-P1..P4 (taxonomy resolves names; columns normalized; edge list + held-out split; dead URLs flagged → placeholder chip). "System handles X gracefully" appears only at FR-P4 "degrade gracefully," which is concretized as a placeholder chip — acceptable. Bounds (not adjectives) throughout §3 NFRs. The one honest gap is FR-1.3.

### Findings
- **medium** FR-1.3 confidence-gate trigger point unspecified (§2.1) — the gate *behaviour* (high-confidence → single top-1; low-confidence → "is it one of these?" shortlist) is testable, but the threshold that controls when the branch fires is deferred `[ASSUMPTION]` as an impl/tuning parameter. A downstream engineer knows to *build* the branch but not *where it fires*. *Fix:* add a half-sentence noting the threshold is tuned on the held-out bought-together slice (FR-P3) and reported as the operating point — closes "done" without making the value an FR-level call (honors the existing `[ASSUMPTION]`).
- **low** FR-1.1/1.2 don't restate the p95 ≤300 ms bound inline — but it is inherited from §3.1 NFR-S1, so acceptable.

## Scope honesty — **strong**

Exemplary. §2.6 is a real Non-Goals section doing real work (seven items, each on a locked decision). `[ASSUMPTION]` tags on FR-1.2/1.3/2.2. `[NOTE FOR PM]`s on real tensions, now resolved. De-scoping is explicit and honest (slice *dropped* per user gate in A7.5; EVA-big CUT in A3). Open-items density (2 resolved `[NOTE FOR PM]` + 3 deferred non-blocker `[ASSUMPTION]`s) is appropriate for a chain-top portfolio PRD — not a blocker. The fabricated-horizon ceiling (§3.4) + counter-metrics (§4) are themselves scope-honesty instruments.

## Downstream usability — **adequate**

For a chain-top PRD feeding architecture → epics & stories → sprint planning, this leans heavier and is where the two honest gaps live. ID continuity is clean (FR-1.1..1.3, 2.1..2.5-as-header, FR-2.1..2.4, 3.1..3.3, 4.1..4.5, 5.1..5.2, P1..P4, SM-1..6, UJ-1 — unique, no gaps). Cross-references all resolve (memlog #11/#12/#14/#15/#19/20; addendum §A2/A6/A7/A9; FR-P1..P3). Domain nouns ("find-exact", "find-similar", "axis", "bought-together edges", "signal chips") are used *consistently* — but never *defined* in one place. UJ-1 has a named protagonist with inline context (no floating UJ). Each section reads sensibly pulled alone, mostly via context rather than "see above."

### Findings
- **medium** No formal Glossary (§missing) — domain nouns are consistent but undefined; an architecture or story agent source-extracting this PRD would benefit from one table defining: axis (Visual/Textual/Bought-together), find-exact, find-similar, bought-together edges, the ride, signal chips, GNN-precomputed product-node vector. *Fix:* add a short Glossary section; additive but earns its place for chain-top.

## Shape fit — **strong**

Hybrid consumer-UX + technical-capability PRD, and the shape matches: capability spec (§2) + UJ with named protagonist (§5) + NFRs (§3) + counter-metric SMs (§4). Not over-formalized (one UJ, not four; one protagonist, no persona menagerie) and not under-formalized (has the one UJ a meaningful-UX portfolio demo needs, exercising image query → confidence gate → named-axis switch → category filter → on-click explain → recursive grid → sort+chips, and holding the no-feed/no-PDP constraints). The single-UJ density is correct for a solo demo with one primary flow.

## Mechanical notes

- **Glossary absent** (see Downstream usability medium finding) — domain nouns consistent but not tabulated; the highest-value polish add for chain-top downstream.
- **Assumptions Index roundtrip** (see Decision-readiness low finding) — three `[ASSUMPTION]`s triaged in Open items; formal index table optional, the triage already serves it.
- **UJ protagonist naming** — Maya, named, inline context — ✓.
- **ID continuity** — clean, no gaps/dupes, cross-refs resolve — ✓.
- **Naming drift (cross-doc, low)** — the audit-trail/memlog uses "find-it-exact"; the canonical PRD term is "find-exact" (used in §2.1 + FR-1.3). Within the PRD the term is consistent; the drift is memlog-vs-PRD only, so it does not affect downstream. Optionally normalize memlog references in a future pass.
- **Required sections present** — core spine (Data/Caps/NFRs/SMs/UJ/Open-items) present; §2.6 serves Non-Goals; no standalone Acceptance section (testable consequences carried by FRs + NFRs + SMs — acceptable for this shape); no standalone Risk section (risks woven into decisions — CUT, dropped slice, fabricated-horizon ceiling — acceptable).