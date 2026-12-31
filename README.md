# Amazan

**Multimodal e-commerce search & complementary product discovery across 1,356,431 products on a single RTX 4050 laptop (6 GB VRAM).**

[![CI](https://github.com/Uzumaki-na/amazan/actions/workflows/checks.yml/badge.svg)](https://github.com/Uzumaki-na/amazan/actions/workflows/checks.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776ab)
![Qdrant 1.20.3](https://img.shields.io/badge/Qdrant-1.20.3-dc244c)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)

## Verified Results at a Glance

Every number below maps directly to a committed report in [`benchmarks/`](benchmarks/) with input SHA-256 hashes, query manifests, and paired bootstrap 95% confidence intervals.

| Area | Headline Result | Exact Scope & Definition | Evidence |
| --- | --- | --- | --- |
| **Full Index Scale** | **1,356,431** products / **4,069,067** `fp16` HNSW vectors (`~5.8 GiB` on disk) | `1024-d` BGE-M3 text + `512-d` CLIP image (`226` missing) + `64-d` GraphSAGE; **`613.7 s` upload / `2,566.8 s` full wall time** incl. HNSW (Minikube bumped 2→10 CPU, 8→12 GiB during build) | [full-index.json](benchmarks/full-index.json) |
| **Partner Discovery** | **Listwise `0.04170` nDCG@10** (+18.4% vs pairwise unseen, CI `[+0.00466, +0.00834]`) | Matched **8,000-anchor** replication, train-only graph, unobserved co-review pairs (`31.5%` fit-anchor overlap; retrospective holdout). Refreshed 10k history: **`0.04503`** (`0.05` target unmet) | [partners.json](benchmarks/partners.json), [history.json](benchmarks/history.json) |
| **Coverage Ceiling** | **`51.92%` zero-hit @ top-100** (oracle upper bound `0.25783` nDCG@10) | Controlled 5k untouched-anchor test: widening pool 200→800 lifts raw pool hit **`53.1% → 71.5%`**, yet frozen ranker still drops ~18 pp before top-100; multi-channel union adds **`+0.01220` Recall@100** (`95% CI [+0.0087, +0.0158]`) | [coverage.json](benchmarks/coverage.json) |
| **Shopping Search** | **BGE reranker `76.25%` exact@1** (`0.8877` nDCG@10); CPU trees **`71.60%`** vs `68.05%` word coverage | **Conditional ranking only** on 4,951 judged US Amazon ESCI pools (`32,744` pairs). Does *not* measure full-catalog retrieval recall | [esci.json](benchmarks/esci.json), [esci-rank.json](benchmarks/esci-rank.json) |
| **Serving Throughput** | **Listwise `200.1 req/s` (`72 ms` p95)** vs pairwise `11.4 req/s` (`2,093 ms` p95) | Standalone concurrency 10 (**17.5x / 15.5x** reversed), anchors with graph history; excludes `196.47 s` offline build. **Not a universal SLA** | [http-listwise.json](benchmarks/http-listwise.json), [http-pairwise.json](benchmarks/http-pairwise.json) |
| **Mixed-Load Soak** | **8,544 / 8,544 reqs succeeded** (`56.0–67.7 req/s`, 0 errors) | Three ~45 s closed-loop windows on full index; worst batch p95 ranged **`1.21 s` (listwise) – `3.66 s` (unique text)** under shared single-node laptop contention (2 CPU / 8 GiB Qdrant) | [soak-full-index.json](benchmarks/soak-full-index.json) |
| **Checkpoint Integrity** | **Caught `+25.1 pp` silent failure** (`51.2% → 76.2%` exact@1) | Load-time SHA-256 verification flagged a corrupted local `bge-reranker-v2-m3` file before serving | [checkpoint-repair.json](benchmarks/checkpoint-repair.json) |
| **Snapshot Recovery** | **`6.22 GB` snapshot:** `78.64 s` create / `136.98 s` restore | Same-node `emptyDir` drill with exact count/HNSW/source parity verification (not off-node DR) | [recovery.json](benchmarks/recovery.json) |

> **Honest framing:** Neither the historical `157.53 ms` warm latency nor the `200.1 req/s` standalone listwise number is a universal SLA. The live API uses approximate HNSW search; offline benchmarks use exact tiled retrieval and retrospective splits.

## Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline Pipeline (DVC + CUDA RTX 4050)"]
    Raw["Amazon Reviews 2023\n(1.36M products, 19 cats)"] --> Feat["Polars Features +\nValidation Split"]
    Feat --> Enc["BGE-M3 1024-d\nCLIP 512-d\nGraphSAGE 64-d"]
    Feat --> Graph["CSR Adjacency +\nSQLite FTS5 Titles"]
    Enc --> Partner["Offline Listwise Trainer\n(listwise.json, 38.7 KB)"]
    Graph --> Partner
    Partner --> Mmap["Compiled Top-100 Table\n(300k anchors, 450.6 MB mmap)"]
  end

  subgraph Serving["Online Serving (Hexagonal FastAPI)"]
    API["api/ Routers\n(search, similar, explain, bundle)"] --> Ports["core/ports\n(ANN, Encoder, Reranker)"]
    Ports --> Qdrant["Qdrant 1.20.3\n(4.07M fp16 HNSW vectors)"]
    Ports --> SQLite["SQLite FTS5\n+ title_trees.json (66.4 KB)"]
    Ports --> MmapRead["Memory-Mapped\nPartner Profiles"]
  end

  Enc --> Qdrant
  Graph --> SQLite
  Mmap --> MmapRead
```

*Clean boundary:* `api/` depends only on `core/ports` interfaces (never concrete adapters or offline modules). Artifacts are mutated strictly offline and checksum-verified at load time.

## Verify It Yourself (One Command Each)

| Verification Tier | Command | Needs GPU / Minikube? | What It Proves |
| --- | --- | --- | --- |
| **1. Real-Data Ranking (CPU)** | `uv run python scripts/repro_esci.py` | **No** (~2 min incl. download; Apache-2.0 ESCI) | Downloads & SHA-256-verifies both official US ESCI parquets, evaluates the checked-in `66.4 KB` [title_trees.json](core/title_trees.json) on **17,130 pools** (`336,089` pairs): **`0.82779` nDCG@10 / `80.82%` exact@1** vs `0.79846` / `76.46%` word coverage (`+0.02933`, CI `[+0.02717, +0.03142]`), and verifies exact parity with [esci-public.json](benchmarks/esci-public.json). Add `--catalog` to match [esci-rank.json](benchmarks/esci-rank.json) locally or `--train` to refit |
| **2. Interactive API & Showcase** | `docker compose up --build --wait` | **No** (CPU, 512 MB cap) | Serves `/docs`, 4 synthetic sandbox examples at [`/demo`](http://127.0.0.1:8000/demo), and **576 frozen real-model predictions** at [`/showcase/P00018`](http://127.0.0.1:8000/showcase/P00018?budget_cents=9000) |
| **3. Tests & Evidence Checks** | `uv run pytest -q` (or `make verify`) | **No** | Verifies API contracts, ranking logic, sample disjointness, checksums, and bootstrap intervals across `benchmarks/` |
| **4. Regenerate All Charts** | `.venv-ml\Scripts\python.exe scripts/make_charts.py` | **No** | Rebuilds all 4 figures in `docs/assets/` verbatim from committed JSON reports |

> **Why ESCI for third-party repro?** [Amazon Science ESCI](https://github.com/amazon-science/esci-data) is **Apache-2.0**, so anyone can download and verify real ranking results cleanly. Amazon Reviews 2023 (McAuley Lab) has no open-source redistribution license, so raw titles, reviews, and images are **never** committed to this repository. Both trained checkpoints are already checked in as tiny JSON files: [listwise.json](benchmarks/listwise.json) (`38.7 KB`) and [title_trees.json](core/title_trees.json) (`66.4 KB`).

## Benchmark Evidence

### Partner Discovery & Why Reranking Hits a Wall

![Partner ranking progression and coverage ceiling](docs/assets/partner_ranking.png)

**Controlled follow-up on 5,000 completely untouched warm test anchors** (zero overlap with all 7 prior manifests and `listwise-fit.txt`, [coverage.json](benchmarks/coverage.json)):

![Multi-channel candidate union vs frozen ranker bottleneck](docs/assets/candidate_coverage.png)

- **Structural reachability is 98.96%:** `98.5%` of test edges lie inside the same category partition (`0.0%` cross-partition by split construction; `1.5%` unseen nodes; `1.04%` structural zero-hit floor).
- **Widening beats single-cutoff pools, but the frozen ranker is mismatched:** Expanding 200→800 lifts raw candidate pool hit from **`53.08%` → `71.50%`** (`+18.42 pp`), yet `zero_hit@100` only moves `54.44% → 53.48%`. Nearly **18% of queries lose an already-retrieved positive** when the frozen ranker truncates 800 → 100.
- **Multi-channel union boosts Recall@100:** Combining 5 distinct channels (`baseline`, `AA+resource`, `walk3+path3`, `neighbor-content affinity`, `content`) lifts Recall@100 from `0.17198` → **`0.18418`** (`+0.01220`, `95% CI [+0.00873, +0.01584]`) and beats `wider_800` by `+0.00448` (`95% CI [+0.00250, +0.00661]`). Because `nDCG@10` delta CIs still cross zero, **the serving index stays unchanged** — the right next step is retraining on the 800-candidate distribution, not another heuristic tweak.

### Serving Performance: Standalone Win vs. Mixed-Load Reality

![Standalone throughput vs mixed-load tail latency](docs/assets/serving_latency.png)

- Precomputing top-100 listwise profiles moves sparse graph walks offline (`196.47 s`, `822.94 MiB` peak GPU alloc, `450.6 MB` mmap for `300,399` anchors), yielding **17.5x / 15.5x** throughput at concurrency 10 over on-demand pairwise scoring.
- Under closed-loop mixed load (`soak-full-index.json`), Qdrant contention on the single-node laptop pod (2 CPU / 8 GiB RAM, `QDRANT_MAX_SEARCHES=3`) pushes even non-GPU `listwise` p95 from `72 ms` standalone to **`1,206 ms`** in window 1 (`261–268 ms` warm). Peak GPU VRAM on `unique-8` hits `5,578 / 6,144 MiB` (`91%`).
- `title_lookup` runs two sequential SQLite FTS5 queries plus a filtered Qdrant vector search (`589 ms` p95 vs `357 ms` for `unique-8`), explaining its overhead over pure dense+rerank.

### Shopping Search & Checkpoint Integrity War Story

![Amazon ESCI conditional ranking and checkpoint repair](docs/assets/esci_search.png)

- On 240 fresh 5-token known-item title fragments ([fresh-lookup.json](benchmarks/fresh-lookup.json)), phrase-aware `title_lookup` hit **`74.6%` @ 1 / `95.8%` @ 10** vs `53.3%` / `87.5%` for dense+BM25 and `26.3%` / `62.9%` for dense alone.
- Load-time SHA-256 verification caught a silently corrupted local `bge-reranker-v2-m3` file scoring `51.18%` exact@1 (`0.7911` nDCG@10) before repair brought it to **`76.25%`** (`0.8877` nDCG@10).

## API Highlights

| Endpoint | Purpose |
| --- | --- |
| `POST /api/v1/search` | Text, image, or weighted joint search; opt-in `lexical`, `title_lookup`, `title_model` (CPU trees), and `rerank_k` |
| `GET /api/v1/similar/{asin}?axis=` | `textual` / `visual` (same category default) or cross-category `bought-together` (`partner_model=listwise`, `unseen_only=true`, `diversity=0..1`) |
| `GET /api/v1/explain/{asin}?anchor_asin=&axis=` | Signal breakdown: category match, budget fit, graph/visual cosine, rerank logit, counterfactual ranks |
| `GET /api/v1/bundle/{asin}?budget_cents=&max_items=` | Distinct-category add-on selector under an integer-cent budget (compatibility unverified) |
| `GET /showcase` & `GET /demo` | 576 anonymous frozen predictions of the full-graph listwise model + 12-product synthetic offline CPU sandbox |

## Key Engineering Lessons & Known Limits

1. **Public demo scope:** `/api/v1` in `docker compose` runs offline on CPU with **12 synthetic products** (title tokens + RGB swatches) to demonstrate API contracts without shipping restricted data. `/showcase` serves **576 frozen predictions** from the real listwise model with anonymous codes and synthetic prices.
2. **Evaluation scope:** ESCI scores are **conditional on provided judged pools**, not full-catalog retrieval recall. Partner metrics evaluate retrospective co-review pairs (not basket intent or compatibility), with `31.5%` fit-anchor overlap on `replication` (`2,521/8,000`).
3. **What we tried and declined to promote:** Category-specific adaptive retrieval (`+1.09%` over baseline, inconclusive vs wider retrieval alone, [adaptive.json](benchmarks/adaptive.json)), boosted trees (`0.03325` vs `0.03455` pairwise, [boosted-test.json](benchmarks/boosted-test.json)), and ridge partner projection (CI crossed zero vs wide control, [learned-retrieval.json](benchmarks/learned-retrieval.json)).
4. **Full engineering review:** See [benchmarks/engineering-review.md](benchmarks/engineering-review.md) and [benchmarks/README.md](benchmarks/README.md) for full methodology, reproduction commands, and Azure CPU cost notes ([deploy/azure-student.md](deploy/azure-student.md)).

---

## Local Full Stack Setup (Prepared Corpus + CUDA)

### Environments (two venvs — do not mix)

| Env | Python | Purpose |
| --- | --- | --- |
| `.venv/` (`uv run`) | 3.12+ (light) | `pytest`, `ruff`, `scripts/repro_esci.py`, DVC control-plane stages (`category_labels`, `normalize_features`, `bought_together_edges`, `lexical`, `validation_split`, `neighbors`) |
| `.venv-ml/` (explicit path) | 3.12 + CUDA torch | GPU stages (`embed_text`, `embed_images`, `train_gnn`, `embed_graph`, `build_index`, `evaluate`, `partner_pipeline`), live API server, chart generation |

```powershell
# Light verification (no GPU or cluster needed)
uv sync
uv run ruff check api core offline scripts
uv run pytest -q
uv run python scripts/repro_esci.py

# Prepared full local stack (requires Windows + Docker + populated Minikube Qdrant + CUDA)
.\scripts\local.ps1 -CheckOnly
.\scripts\local.ps1
```

### Offline Pipeline (`dvc.yaml`)

`dvc.yaml` defines 14 stage executions (`category_labels`, `normalize_features`, `embed_text`, `embed_images`, `bought_together_edges`, `lexical`, `validation_split`, `neighbors@train`, `neighbors@full`, `train_gnn`, `embed_graph`, `embed_graph_train_only`, `build_index`, `evaluate`). One-time acquisitions (`category_labels.py` full download, `acquire_reviews.py`, `register_gnn.py`, `export_onnx.py`) stay outside `dvc repro`. See [benchmarks/README.md](benchmarks/README.md) for safe alias-promoted index rebuilds.

### Repository Layout

```text
amazan/
├── core/          # Shared config, ports (ANNPort, EncoderPort, RerankerPort), adapters, title_trees.json
├── api/           # FastAPI service, hexagonal routers, demo sandbox, showcase.json
├── offline/       # DVC pipeline stages, partner ranking trainer, benchmark scripts
├── scripts/       # repro_esci.py, make_charts.py, local.ps1, release.py
├── benchmarks/    # JSON evidence reports, listwise.json (38.7 KB), sample manifests, methodology
├── deploy/        # Demo Dockerfile, Minikube k8s manifests, Azure CPU & HF Spaces runbooks
├── docs/assets/   # Auto-generated charts built directly from benchmarks/*.json
├── web/           # Static HTML UI explorations (React SPA not yet built)
├── Makefile       # Cross-platform shortcuts (test, lint, repro-esci, charts, demo)
├── compose.yaml   # Hardened CPU demo + frozen showcase container
└── LICENSE        # MIT (code only; dataset attributions inside)
```

---

## Historical Experiments & Archive

> [!NOTE]
> The numbers below **predate** the validation/test split subdivision, verified checkpoint repair, and current serving policy. They are retained strictly for provenance and are **not** comparable to the headline results above.

- **Pre-split leak-free eval (`Data(amazan)/eval/eval_report.md`, 2,000 queries, top-50 pool, unverified historical reranker):**
  - TF-IDF `0.0128` nDCG@10 | Dense BGE-M3 `0.0152` | Dense + Rerank `0.0058` | Dense + GraphSAGE `0.0215` (cold-start preserved at `0.0324`) | Dense + GraphSAGE + Rerank `0.0074` | Common Neighbors `0.0366` | Adamic-Adar `0.0377`.
- **Single-workload serving benchmark (`Data(amazan)/eval/latency_bench.json`, 20 unique queries, old config):**
  - Warm (`N=100`): `p50 141.67 ms` | `p95 157.53 ms` | `p99 165.83 ms` | `2,504.0 MiB` VRAM reserved.
  - Cold (`N=20`): `p50 244.30 ms` | `p95 287.46 ms` | `max 398.17 ms`.
- **HNSW fidelity check (`Data(amazan)/eval/hnsw_recall_bench.json`, 50 queries, `ef_search=256` vs brute force):**
  - Mean `recall@10 = 0.9920`; Qdrant warm `p50 10.69 ms` / `p95 64.95 ms`; cold `p50 98.60 ms` / `p95 442.78 ms`; `isBestSeller=true` count (`7,712`) `99.43 ms`.
- **Legacy local milestone:** Search API milestone originally recorded `102` tests; current CI + local ML suites have expanded substantially (see [benchmarks/engineering-review.md](benchmarks/engineering-review.md#6-engineering-evidence-and-release-status)).

## Citations

- **Amazon Reviews 2023:** Yupeng Hou, Jiacheng Li, Zhankui He, An Yan, Xiusi Chen, Julian McAuley. *"Bridging Language and Items for Retrieval and Recommendation."* ACL 2024.
- **Amazon ESCI (Shopping Queries Dataset, Apache-2.0):** Chandan K. Reddy et al. *"Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving Product Search."* KDD Cup 2022.
