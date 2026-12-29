# Reproducing the backend measurements

Run from the repo root. These commands use the prepared dataset and two Python environments described in the [main README](../README.md). The reports contain aggregate scores and input hashes. They omit review records, product images and user identifiers. Small JSON checkpoints accompany the reports.

## Shopping query relevance

[Amazon Science ESCI](https://github.com/amazon-science/esci-data) provides existing
human judgments under Apache-2.0. The examples file stays local. Use the original US
split, match product IDs to local ASINs exactly, drop ambiguous query IDs and skip
missing titles. Of 1,818,825 US pairs, 280,263 matched the catalog. One query ID
spanned both splits and was excluded. Of 65,664 eligible test pairs, 32,744 belong
to 4,951 queries with both an exact and a non-exact result. Only these judged items
participate. No unjudged product is counted as irrelevant.

```powershell
$ml = ".\.venv-ml\Scripts\python.exe"
& $ml -m offline.stages.esci --fetch
& $ml -m offline.stages.esci_rank
```

The first command checks the upstream SHA-256 before scoring local titles. The second
fits a gradient-boosted regressor on 95,669 pairs from 14,682 training queries after
excluding normalized test queries. It checks the exported [numeric trees](../core/title_trees.json)
against scikit-learn for every test pair before replacing the serving file. Restart
the API to pick up a new export. The model was proposed after viewing the baseline,
so these measurements are exploratory.

The [verified BGE reranker](esci.json) reached **0.88768 nDCG@10** and **76.2%
exact at rank one**. Its paired nDCG improvement over word coverage was +0.03427
(95% interval +0.03050 to +0.03801). The CPU title model reached 71.6% exact at
rank one and word coverage reached 68.0%. This comparison scores each entire
judged pool. The default API reranks a bounded shortlist. Earlier reranker
measurements lack verified checkpoint provenance and should be considered historical.

[Checkpoint repair](checkpoint-repair.json) records the local file's failed hash,
the verified replacement and the CPU export check. On the same pools, the rejected
file scored 51.2% exact at rank one. The default PyTorch reranker now checks the
checkpoint before loading. To restore it, run `python -m core.config.stage_models`
in the ML environment. Rebuild the optional CPU graph with
`python -m offline.stages.export_onnx --models reranker`. Eight probe pairs gave
0.9970 Pearson correlation between int8 and float32 scores. This small check
does not establish CPU relevance parity on the complete dataset.

Use linear gains of 1 for exact, 0.1 for substitute, 0.01 for complement and 0 for
irrelevant, with ASIN as the tie breaker. Average over queries. The [title model](esci-rank.json)
scored 0.86926 nDCG@10 versus 0.85341 for query-word coverage. The paired 95% bootstrap
interval for the gain was +0.01187 to +0.01975. Results apply to this selected pool.
They do not measure retrieval recall, image relevance, compatibility or basket intent.

Use `title_model: true` with text alone and no positive reranking budget or
`title_lookup`. The API scores the union of dense, phrase and all-term candidates.
`evidence.title_score` is an ordering signal. Confidence still uses dense similarity.

## Full-catalog evaluation

[Verified pipeline](verified-pipeline.json) records a fresh `dvc repro evaluate`
run with the pinned checkpoint. On 2,000 held-out co-review anchors, adding the
cross-encoder reduced dense nDCG@10 from 0.0122 to 0.0085 and dense plus GraphSAGE
from 0.0175 to 0.0141. A matching title and a complementary product answer different
questions. These top-50 retrieval policies differ from the discovery policies below.
Sharing cross-encoder work within blocks of 128 queries required 167,493 pair
evaluations for 200,000 candidates. The GPU reranking step took 479.4 seconds.
This is a count of avoided evaluations, not a measured elapsed-time speedup.

## Updated recommendation history

```powershell
& $ml -m offline.stages.benchmark_history
```

[History experiment](history.json) uses 10,000 additional test anchors, disjoint
from both earlier anchor lists. Reviewers and products can still connect multiple
anchors. Intervals use 2,000 query bootstrap resamples. Weights stay frozen and the
test pairs remain unseen. The original protocol uses only training graph edges.
The expanded protocol admits validation reviewers as observed history. The split
is random by reviewer within category, so this is not a temporal forecast.

| History available at scoring | nDCG@10 | Recall@100 |
| --- | ---: | ---: |
| Original training graph | 0.04347 | 0.16123 |
| Filter validation partners from the same top 100 | 0.04491 | 0.16123 |
| Recompute profiles with training and validation reviewers | 0.04503 | 0.16405 |

The expanded policy gained 0.00156 over the original (paired 95% interval
+0.00092 to +0.00222). Its gain over filtering alone was inconclusive
(-0.00047 to +0.00078). The split assigns repeated pairs to earlier partitions,
so filtering benefits from the definition of discovery. Live profiles already
use the full available graph. No change to the default serving policy follows.

The 0.05 target needs another 11.0% above 0.04503 (95% interval 0.04276 to
0.04742). The 4,487 anchors with at least 31 training neighbors reached
0.05406, while 549 cold anchors scored 0.01953. Perfect ordering of the retrieved
100 using test labels would yield 0.25783, yet 51.92% of queries have no relevant
candidate in those 100. This upper bound cannot be used as a model score.
Increasing coverage for sparse histories and improving top-ten ordering both
have room to help. Compare future changes on untouched queries.

For byte-identical `edges-v2.parquet` with the published listwise checkpoint,
use Polars 1.43.2 and `$env:POLARS_MAX_THREADS="16"` for the validation split.
Worker count can change Parquet row groups even when every row compares equal.

## Adaptive partner ranking

[Validation](partner-policy.json) uses 20,000 anchors outside the fit manifest.
[Test results](adaptive.json) cover 15,000 products outside the reference,
replication, history and tuning samples. All policies use the same training graph
and listwise model. The history experiment uses additional data and different
anchors. Shared reviewers and candidate products can correlate query outcomes.

| Policy | nDCG@10 | Recall@10 | Recall@100 |
| --- | ---: | ---: | ---: |
| Original | 0.04369 | 0.04781 | 0.15802 |
| Wider retrieval | 0.04408 | 0.04839 | 0.16193 |
| Category-specific | 0.04416 | 0.04851 | 0.16033 |

Category-specific ranking gained 0.00048 over the original (paired 95% interval
+0.000035 to +0.000921). Its difference from wider retrieval alone was inconclusive
(-0.000314 to +0.000474). Cold Recall@100 rose from 6.91% to 7.99% on 791 products,
while nDCG@10 stayed near 0.0318. Products with one to five neighbors improved
from 0.03375 to 0.03555. At 31 or more neighbors nDCG declined from 0.05112
to 0.05074. The 0.05 aggregate goal remains unmet.

Per training review category, choice 0 keeps 200 proposals. Choices 1 through
7 use 800 proposals with the corresponding adjustment grid entry starting
at 1. Features are log reviewer mass, text cosine and log(1 + Adamic-Adar).
Selection maximizes validation nDCG gain minus one paired standard error
and falls back to 0 below 300 anchors. Cold choices use zero-based indices
into [depth, graph bonus, log-degree weight]. Validation chose 400 matches with
unchanged weights. Offline cold policies share exact top-400 text retrieval,
with the original limited to its first 100. Boundary ties may differ from a
standalone top-100 call. Live cold search uses approximate Qdrant retrieval.

```powershell
$ml = ".\.venv-ml\Scripts\python.exe"
& $ml -m offline.stages.partner_tuning build
$env:AMAZAN_PARTNERS = "Data(amazan)/graph/partners-adaptive/index.json"
powershell -ExecutionPolicy Bypass -File scripts/local.ps1 -RequirePartners
```

Stop the server and clear the override with `Remove-Item Env:AMAZAN_PARTNERS`
to use the original index. Both use `partner_model=listwise`. Version 2 stores
16-bit proposal ranks. The loader continues to read version 1. To reproduce the
reports, replace `build` above with `validation` then `test` before compiling.
Validation requires the original listwise fit manifest. Both commands replace
their respective benchmark and sample files.

## Compiled partner ranking

The label is a previously unseen pair of products reviewed by a common verified
purchaser within a data partition. It cannot establish basket membership, intent or
compatibility. The graph used for evaluation contains training reviewers only.
Validation edges supply the labels for a small listwise neural ranker. Each
reviewer's contribution per neighbor is weighted by 1/(number of products - 1).
The proposal step scores up to 200 unseen neighbors per anchor using graph walks,
text, image and catalog features. The serving build stores the best 100 in a
checksummed, memory-mapped table for 300,399 products with history. Cold anchors
use text retrieval with a degree prior. Filters can leave fewer than 100 results.

[Paired evaluation](partners.json) uses exact dense retrieval and 2,000 bootstrap
resamples per cohort. The intervals describe the absolute nDCG@10 difference.

| Sample | Pairwise unseen | Listwise | Relative change | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| [Historical, 2,000](samples/reference.txt) | 0.03688 | 0.04451 | +20.7% | +0.00363 to +0.01186 |
| [Additional, 8,000](samples/replication.txt) | 0.03523 | 0.04170 | +18.4% | +0.00466 to +0.00834 |

The two samples are disjoint draws from the same retrospective dataset. The
historical holdout informed prior development. Respectively 632 and 2,521 anchor
IDs also appear during fitting. The split holds out reviewers and edges, so these
numbers do not measure generalization to an entirely new catalog. Both aggregate
scores remain below the 0.05 goal. On the historical cohort Recall@100 increased
from 0.12828 to 0.15078. The shopping query evaluation below measures a different task.

With the original embeddings, review partitions, validation split and both
neighborhood files prepared as described below, run from the repository root.

```powershell
$ml = ".venv-ml/Scripts/python.exe"
$env:OMP_NUM_THREADS = "4"
$env:POLARS_MAX_THREADS = "6"
# To replace benchmarks/listwise.json, run the train action first.
& $ml -m offline.stages.partner_pipeline verify --device cuda
& $ml -m offline.stages.benchmark_partners
& $ml -m offline.stages.partner_pipeline build --device cuda
```

The [CUDA refit](partner-refit.json) took 92.48 s with 781.5 MiB peak PyTorch
allocation on the RTX 4050 laptop. Of 65,000 validation anchors, 37,630 had at
least one positive in their candidate list. The original sparse multiplication
varied between runs. The GPU now uses weighted embedding bags to sum each
neighborhood in a fixed order. Two independent runs matched exactly for all
parameters, normalization statistics and training losses on this machine.
The verifier allows up to 0.00001 absolute floating-point error and checks
all other fields exactly. It trains in a temporary directory and leaves the
[checkpoint](listwise.json) and original fit manifest intact. The hashes cover
the input review partitions as well as the split, catalog and embeddings.

The [serving build](partner-build.json) compiled 300,399 profiles in 196.47 s
with 822.94 MiB peak allocation and a 450,598,756-byte output. The report
records SHA-256 digests for the table and model. Allocation figures
exclude other processes and allocator reserves. The API checks the model,
table and graph fingerprints before enabling the listwise option.
Only the serving build uses full graph edges. Restart after publication.
`AMAZAN_PARTNERS` selects a different index manifest. An absent or incompatible
index makes the listwise option return 503. The existing default stays hybrid.

### Local HTTP load

These closed-loop runs used loopback HTTP and Minikube Qdrant. Each level has
100 measured requests after 20 warmups per workload. Partner runs reuse the same
seeded sample across policies and use distinct anchors between levels. Both
policies exclude previously observed partners. The compiled path shifts computation
to the offline build and fetches live payloads. These rates apply to unfiltered
ten-result requests with graph history. All measured requests below succeeded.

| Concurrency 10 | Successful requests/s | p95 ms |
| --- | ---: | ---: |
| [Listwise first](http-listwise.json) | 200.11 | 72.05 |
| [Pairwise second](http-pairwise.json) | 11.44 | 2093.22 |
| [Pairwise repeated](http-pairwise-warm.json) | 6.02 | 2435.43 |
| [Listwise repeated](http-listwise-warm.json) | 93.16 | 231.88 |
| [Distinct text, rerank 8](http-unique-8.json) | 37.89 | 356.73 |
| [Same probes, title lookup](http-unique-lookup.json) | 29.20 | 589.35 |
| [Repeated text, default depth](http-repeated.json) | 25.67 | 597.70 |
| [Synthetic image uploads](http-image.json) | 55.59 | 252.68 |

The two partner runs used the fixed-order checkpoint after a Minikube restart.
At concurrency 10 the throughput ratios were 17.5x and 15.5x. Absolute throughput
varied substantially even between adjacent runs. The [previous checkpoint runs](previous-serving/) on the
same laptop measured 9.6x and 11.9x. These comparisons include the cost of
on-demand pairwise feature retrieval and exclude offline compilation time.
They do not measure an isolated change in model inference speed.

Across 300 five-token title fragments, title lookup returned the source in the
top ten 295 times, compared with 178 for rerank 8. A [prior uncapped run](http-unique-8-unbounded.json)
had identical hit counts and 907.59 ms p95 at concurrency 10. The launcher defaults
to three simultaneous vector searches per process. Set `QDRANT_MAX_SEARCHES=0`
to disable the limit. Repeated text and title lookup still exceeded 500 ms.
Performance varies with host contention, caches and warmup. GPU samples include
other processes. Image uploads measure latency only.

```powershell
$bench = @("-m","offline.stages.benchmark_http")
foreach ($name in "listwise","pairwise","pairwise-warm","listwise-warm") {
    uv run python @bench --workload ($name.Split("-")[0]) --levels 1 5 10 --out "benchmarks/http-$name.json"
}
uv run python @bench --workload unique --rerank-k 8 --levels 1 5 10 --gpu 0 --out benchmarks/http-unique-8.json
uv run python @bench --workload unique --title-lookup --levels 1 5 10 --gpu 0 --out benchmarks/http-unique-lookup.json
uv run python @bench --workload repeated --gpu 0
uv run python @bench --workload image --levels 1 5 10 --gpu 0
```

Restart between distinct-text policies for a cold query cache. The original partner
and rerank-8 measurements used `API_WARMUP=none`, title and image used `text`.
Inspect `Server-Timing` for queue, model, retrieval and total times. Nested stages
can overlap. A reranker outage returns retrieval results with `degraded=["reranker"]`.
Saturated queues or index outages return 503 with Retry-After. Use `/ready` for a
live collection check. CPU CI checks the saved hashes, disjointness, paired gains
and HTTP request accounting. It does not re-run the full GPU benchmark.

## Recommendation quality

```powershell
uv run python -m offline.stages.validation_split
uv run python -m offline.stages.neighbors --split train
uv run python -m offline.stages.neighbors --split full
uv run python -m offline.stages.lexical
$ml = ".venv-ml\Scripts\python.exe"
& $ml -m offline.stages.benchmark_hybrid --split validation
& $ml -m offline.stages.benchmark_hybrid --split test
```

The split builder recreates the original per-category user shuffle, checks that every training edge is unchanged and subdivides the remaining users. A repeated pair belongs to training first, then validation, then test. The resulting counts are 5,167,620 / 605,436 / 587,621 unique undirected edges. Users can occur in multiple categories. Co-occurrence means a reviewer reported verified purchases of both products. It does not establish timing, a shared shopping basket or compatibility.

Use [validation](validation.json) for development. Reserve [test](test.json) for recorded comparisons. The [earlier experiment](hybrid.json) used the union of both held-out sets. Its products may overlap either split. The new test set is therefore a retrospective holdout. Use newly collected labels for independent confirmation. The existing trained weights and train-only graph vectors were reused. Production graph vectors contain all observed edges and are excluded from this benchmark.

Each run samples 2,000 product queries with seed 42, scores the whole text catalog in FP16 and removes self-matches. The online service uses approximate Qdrant search. Both paths use the [same ranking function](../core/recommendations.py).

1. Combine the top 100 text candidates with up to 100 two-hop candidates. Exclude direct neighbors from the two-hop source. The weight of an intermediate node is 1/log(1 + degree). Limit expansion to 500,000 paths, prioritizing low-degree intermediates.
2. Blend 65% text and 35% graph similarity when comparable vectors are present. Never use a graph contribution from a different model. Without comparable vectors, use dense scores unchanged.
3. When two-hop candidates survive filtering, use reciprocal rank fusion with constant 10 and weights 1 for the blended list and 2 for two-hop matches. Ties break by ASIN.
4. Measure binary nDCG, recall and MRR per query. Empty lists score zero. Intervals use 2,000 query bootstrap resamples. Related products can be correlated, so these intervals are approximate.

The response includes scores and ranks under `evidence`. Counterfactual ranks remove one scoring signal while holding the retrieved pool fixed. They describe relevance order before a display sort. The pairwise explanation endpoint reports supplementary title similarity. A graph cosine is neither a purchase probability nor an observed purchase count.

## GPU training check

```powershell
& $ml -m offline.stages.benchmark_training --category 1140
```

[Training results](training.json) cover one in-memory 200-epoch run on 17,391 products and 59,942 training edges. No checkpoint is replaced. The parity check reloads the trained weights and compares two implementations on one identical embedding tensor. The new implementation ranks 2,460 unique endpoints once instead of running 15,560 directed queries. Median time over five timed passes after warmup fell from 21.177 ms to 3.932 ms. Both scored recall@10 of 0.015553. The separate training-time forward pass yielded 0.015681. Mixed precision and GPU aggregation can move near-ties. The timing comparison covers validation scoring alone.

## HTTP serving

These historical runs predate the queue limits and reranker cache. See [the newer measurements](#local-http-load) for the current setup.

Start `.\scripts\local.ps1` in another terminal. For the smoke test, use a prepared collection containing the benchmark anchor and both local indexes.

```powershell
$ml = ".venv-ml\Scripts\python.exe"
$env:AMAZAN_TEST_URL = "http://127.0.0.1:8765"
& $ml -m pytest api/tests/test_local_stack.py -q
& $ml -m offline.stages.benchmark_http
& $ml -m offline.stages.benchmark_http --rerank-k 8 --out benchmarks/http-8.json
& $ml -m offline.stages.benchmark_http --rerank-k 0 --out benchmarks/http-dense.json
```

The RTX 4050 laptop ran one Uvicorn worker, local GPU models and a Minikube Qdrant service via a loopback port-forward. Each setting warms 20 unique text queries, then repeats those queries in closed-loop runs of 100 requests at concurrency 1, 5, 10, 25 and 50. The 512-entry text cache can serve the repeated embeddings. Requests still perform retrieval and any configured reranking. Each report includes errors and successful-request percentiles. At high concurrency, 100 requests cover few waves of work. Repeat with more requests before setting capacity targets.

| Rerank depth | p95 at 1 | p95 at 10 | Requests/s at 10 | Errors across all levels |
| --- | ---: | ---: | ---: | ---: |
| [50, default](http.json) | 194 ms | 1,584 ms | 6.75 | 0 / 500 |
| [8](http-8.json) | 99 ms | 334 ms | 39.20 | 0 / 500 |
| [0](http-dense.json) | 54 ms | 547 ms | 29.05 | 0 / 500 |

These are individual runs. The non-monotonic throughput between budgets 0 and 8 warrants repeated trials. No search-quality equivalence is implied. The GPU text encoder and reranker have separate bounded queues. Saturated queues return HTTP 503 with Retry-After. Cancellation skips queued work, but already running GPU calls finish.

## Search relevance and thresholds

Set `lexical: true` to merge matching BM25 title candidates with dense retrieval before reranking. All extracted terms must match. For joint search supply `query` and either `image` or `image_url`. The optional `image_weight` defaults to 0.5. Joint search uses the weighted cosine directly. The text-only reranker is skipped.

The API reports the retrieval similarity of the actual winner, clamped to [0,1]. It is uncalibrated. Optional `search.image_threshold` and `search.joint_threshold` fall back to `search.confidence_threshold`. Measure precision and coverage before changing them.

Run `uv run python -m offline.stages.judgments path/to/cases.jsonl` against the local server. Each line contains a unique `id`, a search `request`, a nonempty list of relevant ASINs in `relevant`, and optionally an `image_file` relative to the dataset directory. Use separate reviewed development and test files. The script measures binary nDCG@10, hit@1 and threshold curves by modality. Unjudged items count as irrelevant. No human-judged dataset is bundled.

## Safe index replacement

Use the [full release procedure](#full-collection-release) below. The verified
[full collection](full-index.json) now backs the local amazan-live alias.
The earlier graph-only overlay remains available for rollback. An alias change
does not switch local title, partner or graph files.


## Pairwise reranking and discovery

Run `.venv-ml/Scripts/python.exe -m offline.stages.learn_ranker` with the training neighborhood index, v2 split and train-only vectors. This rewrites [weights](pairwise.json) and the [paired comparison](ranking.json). The base retrieval policy remains frozen. The validation partition now supplies training labels for this second stage. It cannot independently evaluate the new model.

For each eligible query among 6,000 validation anchors the sampler draws 24 positive versus unobserved pairs from the retrieved union. Unobserved candidates can include valid recommendations. The run produced 65,592 differences. A regularized logistic model fits both signs of each difference. Shared features include text and partition-safe graph cosine, two-hop weights, ranks, graph degree and interactions. Serving uses a weighted sum and falls back to the original ranking when no two-hop candidates survive. The learned score is unbounded. The paired test nDCG@10 gain had a query bootstrap 95% interval of [+0.00293, +0.00897].

With the local API running, use `uv run python -m offline.stages.benchmark_discovery` for the [live category and budget check](discovery.json). Diversity penalizes repeats in the current result list. It changes display order after relevance scoring. The add-on optimizer separately uses the fixed policy. It maximizes category count, then minimizes the sum of relevance ranks, then minimizes price within the retrieved pool. Budgets use integer cents. Catalog prices can include estimates at 85% of list price. Taxes and shipping are excluded.

## Blinded text review and calibration

Run `uv run python -m offline.stages.title_probe` with the local API running. It creates `Data(amazan)/eval/review-queue.json` exclusively, so an existing review file cannot be overwritten. Each of 300 queries has a shuffled, deduplicated union of the top ten results at reranking depths 8 and 50. The 20 standard workload queries are supplemented with 280 title prefixes. The [automated report](title-probe.json) measures recovery of the source product for the latter. Exact recovery favors lexical overlap and does not measure human preference.

For human review, assign each candidate a boolean relevant label. Keep the judgments independent of model order. Split the queue by query into development and test JSON arrays before exporting each with `uv run python -m offline.stages.review_pool dev.jsonl --reviewed dev.json --budget 50` and its test equivalent. Repeat with separate filenames for budget 8. Unfinished reviews fail export. An explicitly reviewed empty set counts as a miss.

Use `.venv-ml/Scripts/python.exe -m offline.stages.calibrate dev.jsonl test.jsonl` on a fixed serving configuration. The command fits isotonic regression per modality and reports raw and calibrated Brier scores on separate queries with returned candidates. It checks overlapping IDs and query strings. Use separate human labels for visual and joint retrieval. The command does not change live confidence thresholds.

### Known-product lookup

With the prepared title index, run `uv run python -m offline.stages.title_probe --lookup` to reproduce the [lookup comparison](title-lookup.json). It uses the same sampled queries and creates a separate `lookup-queue.json` under the local evaluation directory. The review exporter accepts `--budget 0` and `--budget lexical` for these two configurations.

| Retrieval on 280 title prefixes | Hit@1 | Hit@10 | nDCG@10 |
| --- | ---: | ---: | ---: |
| Dense plus 50 reranked | 0.004 | 0.104 | 0.041 |
| Dense plus 8 reranked | 0.061 | 0.761 | 0.333 |
| Dense only | 0.404 | 0.761 | 0.576 |
| Dense plus BM25, no reranking | **0.589** | **0.886** | **0.743** |

Reordering the first eight candidates preserves membership in the top ten. The larger reranking budget moved many source products below rank ten. The tokenizer check confirmed that batch encoding matched explicit query and title pairing. The source product may be one of many valid matches. No human labels were used.

On the 50-anchor live sample, maximum diversity increased mean distinct categories per ten results from 4.36 to 9.36. At $100, 48 bundles contained three items and two contained two items. The highest estimated total was $97.57. Coverage and cost compliance do not establish relevance or compatibility.

### Fresh title fragments

Run `uv run python -m offline.stages.benchmark_lookup` against the prepared API. The [report](fresh-lookup.json) includes a sample fingerprint and paired bootstrap intervals. The sampler uses seed 2027 and excludes query strings and ASINs from the previous 280-title probe. It draws five consecutive alphanumeric tokens from each of 240 distinct titles, half starting at the first word and half starting inside the title. The source product is the sole positive. Multiple products can share those tokens.

| Retrieval policy | Hit@1 | Hit@10 | nDCG@10 |
| --- | ---: | ---: | ---: |
| Dense | 26.3% | 62.9% | 0.443 |
| Dense + BM25 | 53.3% | 87.5% | 0.714 |
| Title lookup | 74.6% | 95.8% | 0.867 |

All three policies skip cross-encoder reranking and use the same Qdrant collection. The nDCG@10 gain over dense plus BM25 had a paired 95% interval of [+0.123, +0.186] over 2,000 query resamples. This sample does not establish general search relevance, typo tolerance or compatibility.

Set `title_lookup` to true with a text query. This requires the local SQLite index. A positive `rerank_k` or an image with this option returns 422. The policy retrieves candidate titles by phrase and all-word search, combines them with dense matches, and applies the same payload filters. The lexical candidate depth is at least 50 per list before filtering. A highly selective filter can still leave few lexical candidates.

In relevance order, `evidence.title_match` groups results by full token match (3), prefix (2), contiguous interior phrase (1), or fallback (0). Reciprocal rank fusion orders ties, followed by ASIN. The confidence gate uses the winning product's dense similarity. A phrase match may appear in the shortlist when that score is low. Display sorting remains independent of relevance order.

## Unseen partner discovery

Run the following after building the train-only graph and fitting the pairwise ranker.

```powershell
& $ml -m offline.stages.benchmark_novel
& $ml -m offline.stages.boost_ranker
```

The first command evaluates [validation](novel-validation.json) and [test](novel-test.json) separately. The discovery policy removes every known neighbor of the anchor from the combined candidate pool, then recomputes ranks and applies the same pairwise model. The benchmark fails if a known pair occurs in the relevance labels. The API uses the full local adjacency, while evaluation sees training edges only.

On 2,000 retrospective test queries, exclusion removed 1.69 products per query on average. Pairwise nDCG@10 rose from 0.03455 to 0.03688 (+6.7%). The paired 95% bootstrap interval for the absolute gain was [+0.00156, +0.00327]. Recall@10 rose from 0.03778 to 0.03893. The split assigns repeated pairs to training first, so this metric rewards excluding known pairs by construction. Known partners may still be valuable for ordinary recommendations.

Use `unseen_only=true` with `axis=bought-together` for this filter. Add `learned=true` to reproduce the ranking policy. Other axes return 422. A missing graph returns 503. An anchor with no recorded edges has no exclusions. Filters operate within the retrieved pool and can leave fewer than the requested number of results.

### Offline experiments

* Only 43.2% of test queries had a relevant candidate. Adding up to 100 high-degree products in the anchor's training graph partition increased coverage to 49.2% and mean pool recall from 13.88% to 16.92%. Ties use ASIN order. This larger pool has no measured top-ten gain yet and remains offline.
* The [tree experiment](boosted-test.json) fits 80 depth-three trees on validation queries with up to 20 sampled negatives per positive. It adds anchor degree and degree-normalized Adamic-Adar to the pairwise features. The exported [model](boosted.json) uses numeric JSON and batched NumPy inference. Training checks score parity against scikit-learn. Test nDCG@10 was 0.03325 versus 0.03455 for pairwise. The paired difference interval includes zero. The API continues to use the pairwise model when learned scoring is requested.

## Graph refresh and release checks

With the existing local Qdrant REST and gRPC ports forwarded, run
`python -m offline.stages.graph_release` in the ML environment once per graph.
Use `--verify-only` for subsequent checks. Creation refuses to overwrite a
collection. An interrupted upload requires inspection before manual cleanup.
The [verified snapshot](graph-release.json) covers all 1,356,431 graph points,
with exact counts and 257 sampled vector and catalog checks.

Start the refreshed service with
`scripts/local.ps1 -RequirePartners -GraphCollection amazan-graph-93caa3ae6849e188`.
For rollback, unset QDRANT_GRAPH_COLLECTION and omit the switch. The extra
collection serves point reads only. The original collection still owns text and
image search, payloads and its original graph ANN index. Use the full rebuild below for the DVC build_index stage. A graph refresh does not rebuild
the separate compiled partner table.

Run `python -m offline.stages.soak` against that service on port 8765.
The [mixed run](soak.json) used a local RTX 4050 laptop and a Minikube
port-forward. The three windows replay the same pools and can benefit from
cache warming. Their 9,800 requests all succeeded. The slowest batch p95
was 2.083 seconds for text. This short test cannot establish long-term
availability. CI checks the recorded evidence using a floor of 40 successful
requests/s per window, a five-second batch p95 ceiling and zero failures.
Run the workload again to measure code or hardware changes.

Use `python scripts/release.py backend.zip` from the repository root for a
tracked-file backend snapshot. Use `--working-tree` to include new nonignored
source files during development. Extract into an empty directory and run
`uv sync --locked --python 3.12 --only-group test` followed by
`uv run --no-sync python -m pytest -q`. The manual Backend checks workflow
also verifies the extracted package and attaches it to the workflow run.
The archive excludes the corpus, model cache and local credentials.

## Learned candidate retrieval

Run `python -m offline.stages.learned_retrieval` in the ML environment.
The [experiment](learned-retrieval.json) uses 1,000 cold and 1,000 warm
anchors per split with no overlap across these or earlier benchmark manifests.
It measures first-stage ordering on a balanced sample. It cannot update the
aggregate listwise quality estimate. The wide control reranks up to 400 exact
catalog text neighbors by training degree. The other methods score all 286,652
training nodes with the same log-degree prior. They exclude the anchor and
known partners. Unreachable labels remain misses.

A ridge projection from text and image features predicts average partner text
using training edges. Validation Recall@100 selected weight 0.1 from 0.1,
0.25 and 0.5 on top of text plus 0.2 times image similarity. On test the
visual control reached 8.53% Recall@100, the projection 8.42% and the wide
control 7.70%. Cold recall was 10.24%, 10.07% and 9.63% respectively.
The projection's paired nDCG@10 interval against the wide control crossed
zero. Keep it offline. GPU timing covers joint scoring of multiple variants
in batches of up to 64, excluding wide retrieval. The ML test suite overlapped
the run, so timing is diagnostic only. Peak PyTorch allocation was 5.02 GB.

## Full collection release

Keep the local REST and gRPC ports 6333 and 6334 forwarded to svc/qdrant
in amazan-infra. Forward 9000 to svc/minio for DVC. In a PowerShell session,
set AMAZAN_BUILD_COLLECTION to a new physical collection name for each build.
Never reuse an existing name. Check host disk headroom for temporary optimizer
segments and the write-ahead log as well as the final index.

1. Run `.venv/Scripts/dvc.exe repro -s build_index`. Check the stage exit
   status and `.venv/Scripts/dvc.exe status`. Restoring the DVC marker alone
   cannot recreate Qdrant. Use --force for an intentional same-input rebuild.
2. Run `.venv-ml/Scripts/python.exe -m offline.stages.verify_index`. This checks
   exact counts by vector, HNSW coverage, payload indexes, sampled source
   parity, every missing-image product, and ANN queries on all three axes.
3. Use `scripts/local.ps1 -CollectionName $env:AMAZAN_BUILD_COLLECTION -RequirePartners`
   for a candidate smoke test. Set AMAZAN_TEST_URL to http://127.0.0.1:8765 and
   QDRANT_COLLECTION to the candidate for the live API and wire tests.
4. Run the verifier again with `--promote $env:AMAZAN_BUILD_COLLECTION`.
   If replacing an alias, also specify --previous and its current physical
   target. Use a single release operator. The delete and create operations
   run in one alias update. The local launcher discovers amazan-live on
   subsequent starts. Direct API launches need QDRANT_COLLECTION=amazan-live.
   For immediate local rollback pass `-CollectionName amazan-products` to
   the launcher. Retain the previous collection until rollback is unnecessary.
5. Run `.venv/Scripts/dvc.exe push` then `.venv/Scripts/dvc.exe status -c`.
   Commit the updated lock and benchmark evidence together after review.

### December 30 full rebuild

The new collection took 613.7 seconds to upload and 2,566.8 seconds including
HNSW on the local i5-13450HX. The Minikube CPU cap was temporarily increased
from 2 to 10, and memory from 8 to 12 GiB. Optimizer threads were temporarily
set to zero partway through upload as temporary disk usage approached 30 GiB.
The final optimizer limit was 12. The compacted collection occupied about
5.8 GiB. These build times are machine-specific. Budget extra host disk for
Docker virtual disk growth even after Qdrant removes temporary files.

After restoring the original limits, [the new mixed run](soak-full-index.json)
served 8,544 successful requests in 137.371 seconds without degradation.
The earlier [overlay run](soak.json) served 9,800 in 138.999 seconds.
The new first window was slower, especially on pairwise and text requests.
The windows pass the existing gates, but cache state and concurrent laptop
work were uncontrolled. Repeat on isolated hardware before promising latency.

## Local snapshot recovery drill

The [recovery report](recovery.json) records a 6,223,697,920-byte snapshot.
Qdrant completed creation in 78.64 seconds and recovery in 136.98 seconds.
The destination was a separate physical collection on the same node.
Verification checked all three named vector counts, payload indexes, HNSW,
483 source products, all 226 missing images, and ANN smoke queries. The
live alias remained on the source. Temporary copies were removed afterwards.

To repeat with ports 6333 and 6334 forwarded, resolve amazan-live to its
physical name. POST /collections/{source}/snapshots and save the returned
name and checksum. Choose an unused target and confirm adequate temporary
disk space. PUT /collections/{target}/snapshots/recover with the absolute
file URI under /qdrant/snapshots/{source}/, the checksum and snapshot priority.
Wait for green. In the ML environment call offline.stages.verify_index.verify
with the local Qdrant client and a copy of the build stats whose collection
field names the target. Compare the result against full-index.json and confirm
the alias before cleaning up only the drill target and its source snapshot.

The local snapshot volume uses emptyDir. This verifies restore mechanics.
Production needs durable off-node copies and a separate node-loss exercise.
