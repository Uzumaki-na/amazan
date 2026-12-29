# Amazan engineering review

**29 December 2026 | Local RTX 4050 laptop, 6 GB VRAM | Baseline commit 672e2aa vs current working tree**

**Decision.** The project cleared 10x on a specific serving workload. It did not demonstrate 10x recommendation relevance, training speed, cost reduction or business value. The biggest remaining return is making the results easy to reproduce, then testing one new source of recommendation signal.

## 1. What the project already had

The starting version already contained 1,356,431 catalog products, BGE-M3 text vectors, CLIP image vectors, GraphSAGE, a FastAPI service, Qdrant with an fp16 HNSW index, Kubernetes and DVC. It already separated training-only graph embeddings for evaluation. Its README reported 0.992 HNSW Recall@10 on 50 queries against exact vector retrieval. That measures nearest-neighbor fidelity. It cannot tell us whether the neighbors meet a shopper's needs.

The original README reported 157.53 ms warm p95 and 287.46 ms cold p95 for a 20-query workload. New concurrent HTTP tests use different requests and load. A direct latency ratio across those protocols would be misleading.

## 2. What changed

| Area | Starting point | Current working tree |
| --- | --- | --- |
| Search | Dense text and image retrieval with cross-encoding | Adds SQLite FTS5, BM25, phrase and token matching, reciprocal rank fusion, configurable reranking depth, weighted multimodal search and an optional CPU title model |
| Recommendations | Dense and graph fusion, two-hop research baselines | Bounded graph expansion, comparable graph spaces, hybrid and learned ranking, exclusion of known partners, offline listwise profiles and an optional category-aware index |
| User-facing behavior | Search, similarity and explanation endpoints | Adds ranking evidence, diversity control, budget-constrained bundles and links for continued discovery |
| Serving | Online query and vector processing | Batching, caches, bounded concurrency, gRPC transport checks, per-stage timings, readiness checks and memory-mapped top-100 profiles |
| Evaluation | Train/test reviewer split and aggregate metrics | Validation/test separation within review partitions, repeated-pair exclusion, fresh anchor samples, degree slices, paired bootstrap intervals, human-judged shopping queries |
| Reliability | Model staging and local infrastructure | Load-time reranker verification, protected collection replacement, checksummed graph/model artifacts, local preflight checks, locked dependencies, CI and a 12-product synthetic Compose demo |

See the [API and local setup](../README.md), [benchmark procedures](README.md), [checks](../.github/workflows/checks.yml) and [demo](../deploy/demo/). Several policies are opt-in. The demo does not serve the full trained catalog.

## 3. Where the 10x gain is real

[Local HTTP measurements](README.md#local-http-load) used 100 requests per concurrency level, ten unseen recommendations per request, anchors with graph history, and the same sample for both methods. At concurrency 10 all 100 requests succeeded in each run.

| Comparison | Pairwise on demand | Compiled listwise | Throughput ratio | p95 change |
| --- | ---: | ---: | ---: | ---: |
| First comparison | 11.44 req/s | 200.11 req/s | 17.49x | 2,093.22 to 72.05 ms |
| Reverse order | 6.02 req/s | 93.16 req/s | 15.48x | 2,435.43 to 231.88 ms |

At concurrency one the same comparisons were 6.04x and 5.06x. [Earlier runs](previous-serving/) measured 9.6x and 11.9x at concurrency ten. The range matters. The laptop runs are short, not a sustained production capacity test.

The win comes from moving expensive graph features and scoring offline. The [original compiled index](partner-build.json) took 196.47 seconds to build, used 822.94 MiB peak GPU allocation and stored 450.6 MB of profiles for 300,399 products. The newer 800-proposal variant stores about 480.6 MB. The throughput ratios apply to the original compiled policy. The reference pairwise implementation was itself introduced during this work. An equivalent HTTP comparison against the initial commit is unavailable.

[Distinct text searches](http-unique-8.json) with rerank depth eight reached 37.89 req/s and 356.73 ms p95, versus 22.14 req/s and 907.59 ms [without the search concurrency limit](http-unique-8-unbounded.json). At the same concurrency, [title lookup](http-unique-lookup.json) reached 589.35 ms, [repeated default searches](http-repeated.json) 597.70 ms, and [synthetic images](http-image.json) 252.68 ms p95. These historical HTTP measurements predate the latest model repair. No new image relevance claim follows.

## 4. Search quality

[Known-product lookup](fresh-lookup.json) evaluated 240 five-token fragments, using the source product as the only positive.

| Method | First result correct | Correct within ten | nDCG@10 |
| --- | ---: | ---: | ---: |
| Dense | 26.25% | 62.92% | 0.4431 |
| Dense + BM25 | 53.33% | 87.50% | 0.7139 |
| Phrase-aware lookup | 74.58% | 95.83% | 0.8672 |

This is 116 more correct first results out of 240 than dense alone. The paired 95% interval for nDCG improvement over dense + BM25 was +0.123 to +0.186. Known-item recovery differs from open-ended shopping.

[Amazon Science ESCI](https://github.com/amazon-science/esci-data) provided 280,263 exact US ASIN matches. The [judged evaluation](esci.json) used 32,744 pairs across 4,951 test queries with exact and non-exact matches. Each method ordered the same judged products using local titles. Unjudged products were excluded.

| Scorer | Exact match first | nDCG@10 |
| --- | ---: | ---: |
| Rejected local checkpoint, diagnostic only | 51.18% | 0.7911 |
| Query-word coverage | 68.05% | 0.8534 |
| CPU title trees | 71.60% | 0.8693 |
| Verified BGE | 76.25% | 0.8877 |

The [checkpoint repair](checkpoint-repair.json) recovered 25.07 percentage points. The verified model beat word coverage by 8.20 points. Its paired nDCG gain over word coverage was +0.03427, 95% interval +0.03050 to +0.03801. The [title model](esci-rank.json) trained on 95,669 pairs covering 14,682 queries and reproduced scikit-learn scores in the portable implementation. It was developed after seeing the baseline. The rebuilt int8 reranker achieved 0.997 correlation with float32 on eight probes. Full-catalog shopping recall, visual relevance and CPU quality parity remain open.

## 5. Recommendation quality

A positive is a pair of products reviewed by a common verified purchaser within a partition. Shared review history is an imperfect proxy for complementarity. Ranking metrics are not purchase probabilities. nDCG@10 rewards earlier relevant results, Recall@K measures the share of known positives retrieved, and MRR@10 rewards the first relevant result.

### Historical context

| Method | Original README nDCG@10 | [Rebuilt evaluation](verified-pipeline.json) |
| --- | ---: | ---: |
| TF-IDF | 0.0128 | 0.0123 |
| Dense | 0.0152 | 0.0122 |
| Dense + cross-encoder | 0.0058 | 0.0085 |
| Dense + GraphSAGE | 0.0215 | 0.0175 |
| Dense + GraphSAGE + cross-encoder | 0.0074 | 0.0141 |
| Adamic-Adar | 0.0377 | 0.0271 |

The new split has 5,167,620 training, 605,436 validation and 587,621 test pairs. Assignment gives earlier splits priority for repeated pairs. The checkpoint and sampled labels also changed. These columns are historical snapshots. The rebuilt run shows why a search reranker is unsuitable as a universal final step for complementary products.

### Matched comparisons

[Partner benchmark](partners.json), 8,000 additional anchors, same test labels and training graph.

| Policy | nDCG@10 | Recall@10 | Recall@100 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| Dense | 0.01034 | 0.01253 | 0.03589 | 0.01832 |
| Two-hop | 0.02730 | 0.02363 | 0.10090 | 0.05939 |
| Pairwise unseen | 0.03523 | 0.03556 | 0.12181 | 0.06926 |
| Listwise | 0.04170 | 0.04286 | 0.15353 | 0.08170 |

Listwise achieved about 4.03x dense nDCG, 1.53x two-hop and 18.4% more than pairwise unseen. The paired 95% interval versus pairwise was +0.00466 to +0.00834. A separate 2,000-anchor reference sample showed +20.7%. These ratios cannot be multiplied together.

[History experiment](history.json), 10,000 different anchors. Frozen scoring reached 0.04347, filtering newly observed pairs 0.04491, and rebuilding with training plus validation reviewers 0.04503. The last step alone was inconclusive. With the refreshed top 100, 51.92% of queries had no known positive. Even a perfect reranker cannot repair an empty relevant candidate set.

[Latest experiment](adaptive.json), 15,000 fresh anchors after [validation](partner-policy.json) on 20,000 separate products. The original listwise model reached 0.04369, wider retrieval 0.04408 and category-specific selection 0.04416. The last improved 1.09% over baseline, paired 95% interval +0.000035 to +0.000921. Its gain over wider retrieval alone was inconclusive. Wider retrieval had the best Recall@100 at 0.16193. The category-specific option remains opt-in.

| Training neighbors | Products | Original nDCG@10 | Adaptive nDCG@10 |
| --- | ---: | ---: | ---: |
| 0 | 791 | 0.03185 | 0.03184 |
| 1–5 | 2,176 | 0.03375 | 0.03555 |
| 6–30 | 5,573 | 0.04064 | 0.04165 |
| 31+ | 6,460 | 0.05112 | 0.05074 |

Cold-start Recall@100 improved 6.91% to 7.99%, while top-ten quality was flat. The latest aggregate 95% interval was 0.04224 to 0.04594. Reaching 0.05 requires 13.2% more on this protocol. The history result requires 11.0% more under its separate protocol. No valid aggregate run has cleared the target. Query intervals do not account for every correlation between products.

[Discovery checks](discovery.json) on 50 anchors increased average unique categories in ten results from 4.36 to 9.36. A $100 budget yielded three add-ons for 48 anchors, with no empty bundles. These are diversity and constraint checks. Compatibility and commercial impact are unmeasured.

## 6. Engineering evidence and release status

- [GPU validation](training.json) reduced redundant directed queries from 15,560 to 2,460 unique endpoints. Median scoring fell from 21.177 to 3.932 ms, a 5.39x speedup at identical Recall@10 on one category. Total training speedup remains unmeasured.
- All 19 graph models and both graph embedding sets were regenerated. The [listwise refit](partner-refit.json) reproduced model parameters, normalization and losses exactly on the recorded machine. Shared reranking evaluated 167,493 pairs for 200,000 candidate slots, saving 16.3% of pair evaluations.
- Latest local runs recorded 173 lightweight tests passed, 251 ML tests passed with six live skips, then eight live checks passed including those six. The suites overlap. Lint and diff checks passed. The original README cited 102 tests under the search API milestone, a different scope.
- The last DVC push sent 13 files and confirmed MinIO cache synchronization. The external Qdrant build remains stale against the new graph. The existing collection served 1,356,431 products in live tests. The adaptive index is a separate local build. MLflow logging was unavailable during the rebuilt evaluation.
- This review covers the working tree. No public deployment, GitHub publication or production traffic is implied.

## 7. Investment decision

**Stop broad tuning for now.** First make the release reproducible from a clean checkout, rebuild a separate Qdrant collection, validate it before switching, and rerun mixed-load HTTP measurements with verified weights and both index versions. Publish raw results with machine details, build time and memory. Preserve rollback.

For a research extension, try one retrieval experiment combining text and image neighbors with partners from training-only graph paths. Compare against wider retrieval on a new predeclared sample. Track candidate coverage, cold and warm nDCG, Recall@100, p95 latency and memory. Promote only with a positive paired gain and acceptable serving costs. If basket or click data becomes available, prioritize those labels before further model complexity.

The strongest portfolio story is the combination of a measured serving redesign, independent replication, a detected checkpoint fault, and published limits. There is no evidence for a blanket 10x quality or revenue claim.
