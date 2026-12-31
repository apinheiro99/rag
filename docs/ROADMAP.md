# RAG Roadmap

**Last verified:** 2026-12-28

**Scope:** durable priorities, verified status, and deferred proposals. The [architecture](architecture.md) remains the system-design reference. See [Codex Operating Guide](CODEX_OPERATING_GUIDE.md) for work and Git rules.

## Priority order

| Priority | Work | Status |
|---|---|---|
| **P1 — Checkpoint** | Keep a clear code rollback point before substantive work. | **Done for code.** The repository has **checkpoint-2026.12.5**; current **main** is at **v2026.12.000006** / **74804b9**. A Git tag protects source history only; it is not a database or private-data backup. |
| **P2 — Minimum reliable RAG** | Establish reliable retrieval and reranking on a fixed, graded corpus before adding advanced retrieval designs. | **In progress.** The optimizer and local runner are implemented. Real Qwen3-Reranker-4B results exist in private **rag-private/data/rag-optimizer/runs.jsonl**: 50 questions × 3 repetitions, 150/150 successful; nDCG 88.39% vs 84.06% original-order baseline (+4.33 percentage points); Top-1 96/150 vs 78/150; mean rerank latency ~269 ms. This measures ordering of supplied candidates; it does **not** measure retrieval recall, answer correctness, ingestion quality, or end-to-end RAG quality. Model/parameter comparisons and an end-to-end evaluation remain open. |
| **P3 — UI/UX mock first** | Use the RAG literature and design references to produce a complete navigable HTML mockup; André approves the interaction/layout before implementation. | **Not started as a new full redesign.** Existing screen references and the Optimizer screen are already in the product. Do not treat that as approval of a different site-wide redesign. |

## P2 work breakdown

1. **Complete the reranker/model comparison.** Run the checked-in local runner against the approved model shortlist and supported parameter space; preserve raw records and resumable checkpoints in private storage. Compare quality and latency on the same graded questions. Do not promote a model from a small subset alone.
2. **Validate finalist stability.** Repeat promising configurations, report mean and standard deviation, then validate finalists on the full 50-question set with three repetitions. Use the Pareto frontier to show nDCG and latency trade-offs; do not invent a weighted score.
3. **Run a separate end-to-end RAG evaluation.** Include retrieval recall/rank, answer evidence/correctness, source provenance, empty-result behavior, duplicates, and latency. Precomputed candidate reranking results cannot substitute for this.
4. **Fix observed corpus/import defects from evidence.** Revisit cover/TOC/noise, duplicated or irrelevant passages, the previously reported failed documents, automatic/manual classification provenance, pause/resume, and collection/destination administration. Reproduce each issue against the current HEAD and corpus before changing code.

## Verified implementation and delivery state

- The existing retrieval path already includes dense/vector search, PostgreSQL full-text lexical retrieval, reciprocal-rank fusion, deterministic decomposition for explicit comparisons, adaptive result count, heading expansion, and an evidence graph. These are implemented capabilities, not proposals for a new engine. A prior advanced evaluation recorded 12/12 known-source recall; that historical result does not establish answer correctness or cover the current graded reranker dataset.
- A `llama.cpp` rerank backend for `qwen3-reranker-8b` exists in the search and classification paths (`docs/architecture.md`, Rerank backends). Real-server smoke passed with 8B Q8_0; a new 18-query set showed 8B slightly ahead of 4B (inconclusive, `docs/reranker_benchmark_18q.json`); no production default changed.
- Reranker comparison (2026-12-31, one run, same 50 graded questions x 10 candidates, dataset SHA-256 `eb5a3a17…`, llama.cpp router `b1-4ce0974`, RTX 4080; retrieval order alone nDCG 0.841, top-1 26; no errors). Mean nDCG / top-1 / mean latency: Supertron-2-8B Q8_0 0.901 / 36 / 454 ms; Qwen3-Reranker-4B Q4_K_M 0.884 / 32 / 279 ms; bge-reranker-v2-m3 Q8_0 0.880 / 32 / 87 ms; Qwen3-Reranker-8B Q8_0 0.876 / 27 / 421 ms. Single pass per model; no production default changed.
- `scripts/compare_rerankers.py` runs that comparison against a running router; the Optimizer tab offers a double-click Windows launcher for the router (`app/static/downloads/llama-rag.cmd`). The Optimizer itself still starts its own server.
- The RAG Optimizer is integrated into the RAG UI. It can create a run, download a user-run local llama.cpp package, import a report, and display per-configuration metrics/raw-derived charts. The web app does not launch a process on the user's desktop.
- Search-space discovery is based on the installed llama.cpp server's supported flags. The optimizer implements Sobol sampling, TPE, multi-objective PSO (MOPSO), and a genetic multi-objective sampler (NSGA-II), with explicit budgets, cache/Pareto history, checkpoint/resume, and per-question records. These algorithms are implemented; a broad real-world optimization across the approved models is not yet evidenced by the private run log.
- Current tracked Git state inspected: **main** at **74804b9** (**v2026.12.000006**), matching **origin/main**. GitLab pipeline **2301** succeeded on 2026-12-28, including validation, staging deployment/E2E, release tag, GitHub publication, and production deployment. The production rollback job is manual and was not run.

## Later work and proposals

These items are not part of P2 unless André reprioritizes them:

- **GitHub publication policy:** the current pipeline publishes from the GitLab-controlled main release. The desired “latest approved snapshot without public development history” policy still needs a concrete CI design and review; no force-push or history rewrite is authorized by this roadmap.
- **Settings and model lifecycle:** verify reranker enable/disable persistence and model selection against the deployed UI; future model selectors should enumerate supported LM Studio models for embedding, reranking, and classification. The model autosave change is merged, but operational verification should be recorded before calling the user-visible issue closed.
- **Import administration:** automatic/manual provenance, resumable batch analysis, actionable document errors, and editable collections/destinations.
- **Inference backend lifecycle:** evaluate Ollama/llama.cpp versus LM Studio on the user's actual hardware. Any service manager must distinguish a service it started from one already in use and must not stop another consumer's process.
- **Integrated optimizer operation:** a UI-triggered optimizer that can safely schedule user-selected models/configurations and recommend a Pareto trade-off. Current supported architecture is a user-started local runner; web-to-desktop process control is not implemented.
- **Multilingual query transformation:** test optional Portuguese-to-English translation or equivalent query rewrites while preserving technical tokens; measure retrieval quality and added inference cost before implementation.
- **Query expansion/fusion:** evaluate Multi-Query Retrieval, RAG-Fusion/RRF, HyDE, and related combinations against current retrieval, with semantic-drift checks and independent queries.
- **Advanced retrieval:** hierarchical/parent-child retrieval, multi-hop, graph summary methods (such as RAPTOR), ColBERT, and CUDA work only after a measured gap in the current baseline. Existing deterministic decomposition and evidence graph are not the same as those full techniques.
- **Privacy and latency gates:** query text is currently persisted; retention/redaction is an explicit owner decision. Keep P95/P99 as observability and do not add a threshold or CI gate until André approves a baseline/SLO.

## Engineering and language decisions

- Project principles: KISS, YAGNI, SOLID, DRY, Agile, TDD, cohesive single ownership, and object-oriented design where it improves cohesion.
- Keep Python for the RAG backend. TypeScript is the source language for new or touched frontend code; migrate a legacy JavaScript file when it is modified. No wholesale Rust rewrite without a measured bottleneck.
- Do not change embedding dimensions or reindex the corpus as part of model comparison without an explicit migration plan and owner approval.

## Data and evidence handling

- Keep the graded benchmark and raw optimizer records under **rag-private/data/rag-optimizer/**; never commit them to the public repository.
- Each evaluation should capture the model and quantization, backend/version, hardware, effective server arguments, question ID, raw rerank output, score, latency, status/error, repetition, and aggregate metrics.
- A model-ranking benchmark on precomputed candidates answers “which reranker orders these candidates best?” It does not answer “does the full RAG retrieve and answer correctly?”
