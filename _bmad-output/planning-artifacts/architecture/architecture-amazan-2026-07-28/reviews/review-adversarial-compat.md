# review-adversarial-compat

**Lens:** configured `finalize_reviewers` #2. Attack the spine as an adversary: construct two units
one level down that each obey every AD to the letter yet still build incompatibly — clashing
shared-data shapes, two owners of one entity, conflicting state-mutation paths. Every pair found is a
hole to close with a new/tightened AD.

## Verdict: 1 surviving incompatibility (the payload schema) → close by extending AD-4; 1 non-blocker behavioral ambiguity noted

## Constructions

### SURVIVES — Unit A (offline-preprocess writer) vs Unit B (online-api-filter reader)

Unit A's Qdrant points carry payload `{"asin": str, "price_cents": int, "categoryName": str,
"stars": float, "reviews": int, "isBestSeller": bool, "boughtInLastMonth": int}`. Unit B's C4 filter
queries `payload.price < 50`, sorts by `payload.reviews`, facets on `payload.category_name`, toggles
`payload.isBestSeller == true`, and gets **nothing** — field names/types disagree.

Both obey every AD:
- AD-2: A writes (offline), B reads (online) — compliant.
- AD-4: shared.yaml lists dims, ASIN key, collection + vector names, HNSW M/ef, registry names+aliases,
  tier — **payload field names are NOT enumerated**, so neither violates AD-4.
- AD-10: one collection, ASIN point-id (str), three named vectors — both compliant on vectors.
- AD-12: few-large-parquet artifacts — compliant (payload is the Qdrant point payload, not a loose file).

They diverge exactly where AD-4 stops — the payload field schema. This is the same class of
offline-write/online-read mismatch AD-4 prevents for embedding dims; payload fields are the gap.

**Close it (clear fix):** extend AD-4's Rule to enumerate the Qdrant payload field schema (the FR-P1
taxonomy field + the FR-P2 feature columns: names + types) as part of shared.yaml backed by the one
pydantic schema. No new AD — one clause in AD-4. (Triply corroborated: reconcile-prd #1, rubric #1.)

### DOES NOT SURVIVE — Graph-vector namespace
Unit A names the GNN vector `gnn`; Unit B reads `bought_together`. Check: AD-10 names it "graph GNN"
and AD-4 holds "vector names … single SOT in shared.yaml". Both read shared.yaml → same name. Covered. ✓

### DOES NOT SURVIVE — ASIN point-id type
Unit A stores ASIN as str; Unit B fetches as int. AD-4 ("ASIN key field") + Consistency Conventions
("Point-id space = the ASIN (string)") pin the type str. Covered. ✓

### DOES NOT SURVIVE — Collection/vector dims
AD-4 + AD-10 pin dims + collection name via shared.yaml. Covered. ✓

### DOES NOT SURVIVE — Registry alias
Unit A aliases `production`; Unit B loads version `v1`. AD-11 + AD-4 pin the alias in shared.yaml. ✓

### DOES NOT SURVIVE — ONNX vs torch model-server / HF EMBEDDED vs SERVER
AD-9 (same InferenceService, config-switched image) + AD-10 (deployment.tier switches adapter) — both
are intended config switches, the names are pinned, result is one app. Not a divergence. ✓

### NOTED (non-blocker — not a hole, defer to impl) — rerank-per-axis behavior
Does the text-cross-encoder reranker apply on the Bought-together (graph-proximity) axis, or only on
Visual/Textual? Two builders could rank differently. But this is **query-path logic, not a
shared-data shape** — different tunings of behavior behind the same RerankerPort (AD-3), not a
system-incompatible contract. Flag as an open question for impl (when/whether to rerank per axis),
not a new AD. No divergence in a cross-unit *contract* sense.

## Summary to parent

1 high hole — payload field schema → extend AD-4 (the one real incompatibility the lens could
construct). 1 non-blocker open question (rerank-per-axis) deferred to impl. Every other adversarial
construction was already closed by an existing AD (the port/config/registry/vector-name invariants
held).