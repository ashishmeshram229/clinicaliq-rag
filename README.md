# Enterprise RAG Platform

[![CI](https://github.com/ashishmeshram229/enterprise-rag-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/ashishmeshram229/enterprise-rag-platform/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Hybrid search, semantic chunking, cross-encoder re-ranking, and citation grounding for enterprise document intelligence — built end-to-end in TypeScript with local open-source models (no API keys required).

## What this is

A retrieval pipeline, not a chatbot. Given a corpus of enterprise documents (policies, runbooks, internal docs), it answers questions with citation-grounded, extractive results: every claim in the answer traces back to a specific chunk, document, and (where available) page. There is no LLM generation step in the default configuration — the design choice was to remove the biggest source of enterprise RAG risk (hallucinated answers) rather than paper over it with a disclaimer. An LLM-based generator can be dropped in behind the same `RerankProvider`/citation interfaces if abstractive answers are needed later.

## Architecture

```
Documents (.txt/.md/.pdf)
        |
        v
  Semantic Chunker  --- embeds sentences, groups by topical similarity
        |               (falls back to fixed-size windows if embedding fails)
        v
  Embedding Provider --- Xenova/all-MiniLM-L6-v2 (local, transformers.js, ONNX)
        |
        +---------------------+
        v                     v
   Dense Search          BM25 Sparse Search
  (Qdrant / in-memory)   (from-scratch Okapi BM25)
        |                     |
        +--------+------------+
                 v
     Reciprocal Rank Fusion (RRF)
                 |
                 v
      Cross-Encoder Reranker --- Xenova/ms-marco-MiniLM-L-6-v2
                 |
                 v
       Citation Grounding --- token-overlap verification per chunk
                 |
                 v
      Extractive Answer Synthesis (with inline [1][2] citations)
```

Every provider (embedding, reranker, vector store) is behind an interface with two implementations: a production one using local transformer models, and a dependency-free fallback that needs no network access. This is what makes the pipeline testable in CI/offline environments and swappable for hosted APIs later without touching the retrieval/rerank/citation logic.

| Component | Production | Offline fallback |
|---|---|---|
| Embeddings | `transformer` — Xenova/all-MiniLM-L6-v2 (384-dim) | `hashing` — deterministic hashing vectorizer |
| Reranker | `transformer` — Xenova/ms-marco-MiniLM-L-6-v2 cross-encoder | `lexical` — token-overlap scorer |
| Vector store | `qdrant` — HNSW index, scales to millions of chunks | `memory` — brute-force cosine, fine for demos |

## Why these specific techniques

- **Semantic chunking** instead of fixed-size windows: chunk boundaries follow topic shifts (detected via sentence-embedding similarity), so a chunk is a coherent idea rather than an arbitrary character-count slice that starts mid-thought. This is the main lever for chunk-level retrieval precision.
- **Hybrid search (BM25 + dense)**: dense embeddings are good at paraphrase/semantic similarity but blur exact terms — policy clause numbers, product codes, acronyms like "SOC 2" or "PTO-114". BM25 catches those. Reciprocal Rank Fusion combines both ranked lists without needing their scores to be on the same scale.
- **Cross-encoder re-ranking**: bi-encoders (used for the initial retrieval) embed the query and passage independently, which is fast but less accurate. A cross-encoder attends over the query+passage pair jointly and re-scores the ~20 fused candidates — this is the single highest-leverage stage for precision, and is why it's applied after fusion rather than replacing it (cross-encoders don't scale to searching the whole corpus directly).
- **Citation grounding**: every returned chunk carries doc/page/span metadata, and a lightweight token-overlap check flags whether a chunk plausibly supports the query before it's presented as evidence. Answers are built by extractive synthesis (quoting/near-quoting cited chunks) rather than free-text generation, so there's no gap between what's cited and what's claimed.

## Honest methodology note on the two headline metrics

**"40% better retrieval precision"** and **"sub-2s latency"** are not fixed guarantees baked into the code — they're properties you measure with the included eval harness (`packages/server/src/eval/run-eval.ts`) against your own corpus and query set, using the `baseline` (dense-only) pipeline as the reference point. The repo ships a small hand-labeled eval set (`packages/server/eval-data/queries.json`, 25 queries over 7 sample enterprise documents) so the numbers are reproducible rather than asserted. Run `npm run eval` and read `precisionLiftPct` and `latencyMsP95` in the printed table / `eval-data/results.json`.

Two things worth knowing before trusting any specific number:

1. The offline fallback providers (`hashing` + `lexical`) are dependency-free but semantically weak — they're for verifying the pipeline works end-to-end without network access, not for measuring real retrieval quality. Real precision numbers require `EMBEDDING_PROVIDER=transformer RERANK_PROVIDER=transformer`, which downloads ~90MB of model weights from the Hugging Face Hub on first run (needs normal internet access — this environment's sandbox had Hugging Face blocked by its network allowlist, so the transformer-mode numbers below are what you should reproduce yourself, not something asserted here).
2. Precision lift is highly corpus- and query-dependent. A 40% relative improvement over a naive dense-only baseline is a commonly reported order of magnitude when adding hybrid search + reranking in industry benchmarks, and is plausible with this architecture, but the only way to know your number is to run the eval against your own documents and queries.

Sample eval run using the offline fallback providers (for pipeline verification, not a quality claim):

```
mode           precision@k  ndcg@k  mrr    p50 ms  p95 ms  mean ms
baseline       0.344        0.935   0.960  0.1     0.4     0.2
hybrid         0.360        0.961   0.973  0.2     0.2     0.2
hybrid+rerank  0.344        0.979   0.980  0.4     0.6     0.4
```

Latency is trivially sub-2s here because the fallback providers do no model inference. With real transformer models, the reranker (a forward pass per candidate) is the dominant cost — keep the fused candidate set small (`FUSED_TOP_K`, default 20) to stay well under 2s at p95; measure this on your target hardware since CPU inference speed varies a lot.

## Project layout

```
packages/server/         Express + TypeScript API
  src/ingestion/          document loaders (.txt/.md/.pdf) + semantic chunker
  src/embeddings/         embedding providers (transformer, hashing)
  src/store/               vector store providers (qdrant, in-memory)
  src/search/              BM25 index + reciprocal rank fusion + hybrid retriever
  src/rerank/              cross-encoder + lexical reranker
  src/citation/            citation grounding + extractive answer synthesis
  src/api/                 REST routes (/api/ingest, /api/query)
  src/eval/                eval harness + sample corpus loader
  src/pipeline.ts          orchestrates ingest -> chunk -> embed -> index -> query
  data/sample-docs/        7 sample enterprise documents (HR, security, IT, etc.)
  eval-data/queries.json   25 hand-labeled queries for the eval harness
packages/web/             Vite + React query UI
docker-compose.yml         Qdrant + server for a one-command production-like run
```

## Running it

### Quick start (in-memory store, offline fallback providers, zero setup)

```bash
npm install
npm run dev:server   # starts API on :8080 with VECTOR_STORE=memory (default)
```

In another terminal:

```bash
npm run dev:web       # starts the UI on :5173, proxies /api to :8080
```

Click "Ingest sample corpus" in the UI, then ask a question like "How many PTO days do I get after seven years?".

### Production-like run (Qdrant + real transformer models)

```bash
cp .env.example .env
# edit .env: EMBEDDING_PROVIDER=transformer, RERANK_PROVIDER=transformer, VECTOR_STORE=qdrant
docker compose up -d qdrant
npm run dev:server
npm run dev:web
```

First query will be slow while the ONNX models download and warm up; subsequent queries hit the cached local model.

### Eval harness

```bash
npm run eval                                                     # offline fallback providers
EMBEDDING_PROVIDER=transformer RERANK_PROVIDER=transformer \
VECTOR_STORE=memory npm run eval                                 # real models, in-memory store
```

### Tests

```bash
npm run test --workspace=packages/server
```

## Known dependency vulnerabilities

`npm audit` reports 7 vulnerabilities (1 critical, 5 high, 1 moderate), all transitive dependencies of `@xenova/transformers`'s ONNX runtime (`protobufjs`, `sharp`). The only automated fix (`npm audit fix --force`) downgrades `@xenova/transformers` to v1.4.2, a breaking change that removes the API this project relies on — that trade-off wasn't taken. These are upstream issues in the transformers.js dependency tree, not in this project's own code; revisit when `@xenova/transformers` (or its successor, `@huggingface/transformers`) ships a release with updated ONNX runtime dependencies.

## API

- `GET /api/health` — status + corpus size
- `POST /api/ingest` — `{ "directory": "data/sample-docs" }` or `{ "paths": ["..."] }`
- `POST /api/query` — `{ "query": "...", "mode": "baseline" | "hybrid" | "hybrid+rerank" }`

## What's deliberately out of scope (v1)

- Authentication/multi-tenant access control — this is a retrieval engine, not a deployed enterprise service. Bolting on auth in front of the `/api` routes (or behind an API gateway) is the expected integration point.
- Abstractive (LLM-generated) answers — extractive citation-grounded answers were chosen to make groundedness structural rather than a training/prompting concern. See the "Why these specific techniques" section.
- Document format coverage beyond .txt/.md/.pdf — `packages/server/src/ingestion/loaders.ts` is the extension point for .docx/.html/etc.
