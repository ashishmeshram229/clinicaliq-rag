/**
 * Eval harness: measures retrieval precision and end-to-end latency across
 * three pipeline configurations against a hand-labeled query set, so the
 * platform's headline claims (retrieval precision improvement, sub-2s
 * latency) are backed by a reproducible number instead of asserted.
 *
 *   baseline       = dense vector search only (single embedding model, no BM25, no rerank)
 *   hybrid         = BM25 + dense fused via Reciprocal Rank Fusion, no rerank
 *   hybrid+rerank  = hybrid retrieval + cross-encoder reranking (full pipeline)
 *
 * Usage:
 *   npm run eval                          # uses config from env (defaults to hashing/lexical, in-memory)
 *   EMBEDDING_PROVIDER=transformer RERANK_PROVIDER=transformer npm run eval
 */
import { writeFile } from "node:fs/promises";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { loadConfig } from "../config/index.js";
import { createEmbeddingProvider } from "../embeddings/index.js";
import { createRerankProvider } from "../rerank/index.js";
import { RagPipeline, type QueryMode } from "../pipeline.js";
import { loadSampleCorpus } from "./load-sample-corpus.js";
import { mean, ndcgAtK, percentile, precisionAtK, reciprocalRank } from "./metrics.js";

const __dirname = dirname(fileURLToPath(import.meta.url));

interface LabeledQuery {
  id: string;
  query: string;
  relevantDocs: string[];
}

const MODES: QueryMode[] = ["baseline", "hybrid", "hybrid+rerank"];
const K = 5;

async function main() {
  const config = loadConfig();
  const embedder = createEmbeddingProvider(config.embeddingProvider);
  const reranker = createRerankProvider(config.rerankProvider);

  console.log("Eval configuration:");
  console.log(`  embedding provider: ${embedder.name}`);
  console.log(`  rerank provider:    ${reranker.name}`);
  console.log(`  vector store:       ${config.vectorStore}\n`);

  const pipeline = new RagPipeline(embedder, reranker, config);

  console.log("Loading and ingesting sample corpus...");
  const docs = await loadSampleCorpus();
  const { chunkCount } = await pipeline.ingest(docs);
  console.log(`Ingested ${docs.length} documents -> ${chunkCount} chunks.\n`);

  const queriesPath = join(__dirname, "..", "..", "eval-data", "queries.json");
  const queries: LabeledQuery[] = JSON.parse(await readFileUtf8(queriesPath));

  const report: Record<string, any> = { config: { embedder: embedder.name, reranker: reranker.name, k: K }, modes: {} };

  for (const mode of MODES) {
    const precisions: number[] = [];
    const ndcgs: number[] = [];
    const mrrs: number[] = [];
    const latencies: number[] = [];

    for (const q of queries) {
      const result = await pipeline.query(q.query, mode);
      const retrievedTitles = result.results.map((r) => r.docTitle);
      const relevant = new Set(q.relevantDocs);

      precisions.push(precisionAtK(retrievedTitles, relevant, K));
      ndcgs.push(ndcgAtK(retrievedTitles, relevant, K));
      mrrs.push(reciprocalRank(retrievedTitles, relevant));
      latencies.push(result.timings.totalMs);
    }

    const sortedLatencies = [...latencies].sort((a, b) => a - b);
    report.modes[mode] = {
      precisionAtK: round(mean(precisions)),
      ndcgAtK: round(mean(ndcgs)),
      mrr: round(mean(mrrs)),
      latencyMsP50: round(percentile(sortedLatencies, 50)),
      latencyMsP95: round(percentile(sortedLatencies, 95)),
      latencyMsMean: round(mean(latencies)),
    };
  }

  const baseline = report.modes["baseline"];
  const full = report.modes["hybrid+rerank"];
  const precisionLift = baseline.precisionAtK > 0
    ? ((full.precisionAtK - baseline.precisionAtK) / baseline.precisionAtK) * 100
    : null;
  report.summary = {
    precisionLiftPct: precisionLift === null ? "n/a (baseline precision is 0)" : round(precisionLift),
    sub2sAtP95: full.latencyMsP95 < 2000,
  };

  printTable(report);

  const outPath = join(__dirname, "..", "..", "eval-data", "results.json");
  await writeFile(outPath, JSON.stringify(report, null, 2), "utf-8");
  console.log(`\nFull results written to ${outPath}`);
}

function printTable(report: any) {
  console.log("Results (K =", report.config.k, "):\n");
  const header = ["mode", "precision@k", "ndcg@k", "mrr", "p50 ms", "p95 ms", "mean ms"];
  const rows = Object.entries(report.modes).map(([mode, m]: [string, any]) => [
    mode,
    m.precisionAtK.toFixed(3),
    m.ndcgAtK.toFixed(3),
    m.mrr.toFixed(3),
    m.latencyMsP50.toFixed(1),
    m.latencyMsP95.toFixed(1),
    m.latencyMsMean.toFixed(1),
  ]);
  const widths = header.map((h, i) => Math.max(h.length, ...rows.map((r) => r[i].length)));
  const fmt = (cols: string[]) => cols.map((c, i) => c.padEnd(widths[i])).join("  ");
  console.log(fmt(header));
  console.log(widths.map((w) => "-".repeat(w)).join("  "));
  rows.forEach((r) => console.log(fmt(r)));

  console.log("\nSummary:");
  console.log(`  Precision@k lift (hybrid+rerank vs baseline): ${report.summary.precisionLiftPct}%`);
  console.log(`  Sub-2s p95 latency (hybrid+rerank): ${report.summary.sub2sAtP95}`);
}

function round(n: number): number {
  return Math.round(n * 1000) / 1000;
}

async function readFileUtf8(path: string): Promise<string> {
  const { readFile } = await import("node:fs/promises");
  return readFile(path, "utf-8");
}

main().catch((err) => {
  console.error("Eval failed:", err);
  process.exit(1);
});
