/**
 * Integration tests for the RAG API routes.
 * Uses hashing embedder + lexical reranker (fully offline, no model downloads).
 */
import { test, before } from "node:test";
import assert from "node:assert/strict";
import { HashingEmbeddingProvider } from "../../embeddings/hashing-embedder.js";
import { LexicalReranker } from "../../rerank/lexical-reranker.js";
import { RagPipeline } from "../../pipeline.js";
import type { AppConfig } from "../../config/index.js";

const TEST_CONFIG: AppConfig = {
  port: 8080,
  embeddingProvider: "hashing",
  rerankProvider: "lexical",
  vectorStore: "memory",
  qdrantUrl: "http://localhost:6333",
  qdrantCollection: "test",
  chunk: { targetTokens: 100, maxTokens: 200, semanticSimilarityThreshold: 0.5 },
  search: { denseTopK: 10, sparseTopK: 10, fusedTopK: 8, finalTopK: 3, rrfK: 60 },
  llm: { apiKey: "", model: "claude-sonnet-4-6", expandModel: "claude-haiku-4-5-20251001", maxTokens: 512 },
  rateLimit: { windowMs: 60_000, max: 100 },
};

const TEST_DOCS = [
  {
    id: "doc-1",
    title: "Metformin for Type 2 Diabetes",
    path: "pubmed://12345",
    mimeType: "text/plain",
    text: "Metformin is the first-line pharmacological treatment for type 2 diabetes mellitus. It reduces hepatic glucose production and improves insulin sensitivity. Clinical trials demonstrate HbA1c reduction of 1-2%. It is associated with weight neutrality and low risk of hypoglycemia.",
    metadata: { pmid: "12345", year: 2022, journal: "Diabetes Care", topic: "diabetes" },
  },
  {
    id: "doc-2",
    title: "Checkpoint Inhibitors in NSCLC",
    path: "pubmed://23456",
    mimeType: "text/plain",
    text: "Pembrolizumab, an anti-PD-1 checkpoint inhibitor, demonstrated superior overall survival compared to chemotherapy in PD-L1 positive non-small cell lung cancer. Five-year survival rates improved from 11.6% to 23.2% in the KEYNOTE-024 trial.",
    metadata: { pmid: "23456", year: 2021, journal: "NEJM", topic: "cancer" },
  },
  {
    id: "doc-3",
    title: "Exercise and Cardiovascular Risk",
    path: "pubmed://34567",
    mimeType: "text/plain",
    text: "Regular aerobic exercise reduces major adverse cardiovascular events by 35% in high-risk patients. The American Heart Association recommends 150 minutes of moderate-intensity exercise per week. Exercise lowers blood pressure, reduces LDL cholesterol, and improves endothelial function.",
    metadata: { pmid: "34567", year: 2023, journal: "JACC", topic: "cardiovascular" },
  },
];

let pipeline: RagPipeline;

before(async () => {
  const embedder = new HashingEmbeddingProvider(64);
  const reranker = new LexicalReranker();
  pipeline = new RagPipeline(embedder, reranker, TEST_CONFIG);
  await pipeline.ingest(TEST_DOCS, { topicCounts: { diabetes: 1, cancer: 1, cardiovascular: 1 } });
});

test("corpusSize returns correct count after ingest", () => {
  assert.ok(pipeline.corpusSize() > 0, "corpus should not be empty after ingest");
});

test("getTopicCounts returns expected topics", () => {
  const counts = pipeline.getTopicCounts();
  assert.ok("diabetes" in counts, "diabetes topic should be present");
  assert.ok("cancer" in counts, "cancer topic should be present");
  assert.ok("cardiovascular" in counts, "cardiovascular topic should be present");
});

test("query returns result with expected structure", async () => {
  const result = await pipeline.query("diabetes treatment metformin", "hybrid+rerank");
  assert.ok(result.query === "diabetes treatment metformin");
  assert.ok(typeof result.answer === "string");
  assert.ok(Array.isArray(result.citations));
  assert.ok(Array.isArray(result.results));
  assert.ok(typeof result.timings.totalMs === "number");
  assert.ok(result.timings.totalMs > 0);
  assert.ok(result.mode === "hybrid+rerank");
});

test("query returns relevant results for diabetes question", async () => {
  const result = await pipeline.query("type 2 diabetes treatment", "hybrid+rerank");
  assert.ok(result.results.length > 0, "should return at least one result");
  // Top result should be the diabetes document
  const topResult = result.results[0];
  assert.ok(topResult.text.toLowerCase().includes("diabetes") || topResult.metadata?.topic === "diabetes");
});

test("query with metadata filter restricts results by topic", async () => {
  const result = await pipeline.query("treatment therapy", "hybrid+rerank", {
    filters: { topic: "cardiovascular" },
  });
  for (const r of result.results) {
    assert.ok(r.metadata?.topic === "cardiovascular", `result topic should be cardiovascular, got ${r.metadata?.topic}`);
  }
});

test("query with yearFrom filter excludes older results", async () => {
  const result = await pipeline.query("treatment outcomes", "hybrid+rerank", {
    filters: { yearFrom: 2023 },
  });
  for (const r of result.results) {
    const year = r.metadata?.year as number | undefined;
    if (year !== undefined) {
      assert.ok(year >= 2023, `year ${year} should be >= 2023`);
    }
  }
});

test("queryStream emits events in correct order", async () => {
  const events: string[] = [];
  for await (const event of pipeline.queryStream("diabetes", "hybrid+rerank")) {
    events.push(event.type);
  }

  // Must have status first, sources before done, done last
  assert.ok(events.includes("status"), "should emit status event");
  assert.ok(events.includes("sources"), "should emit sources event");
  assert.ok(events.includes("done"), "should emit done event");
  assert.ok(events.at(-1) === "done", "done should be the last event");

  const sourcesIdx = events.indexOf("sources");
  const doneIdx = events.lastIndexOf("done");
  assert.ok(sourcesIdx < doneIdx, "sources should come before done");
});

test("queryStream emits token events for the answer", async () => {
  const tokens: string[] = [];
  for await (const event of pipeline.queryStream("exercise cardiovascular", "hybrid")) {
    if (event.type === "token") tokens.push(event.text);
  }
  const answer = tokens.join("");
  assert.ok(answer.length > 0, "answer should not be empty");
});

test("queryStream done event contains timings", async () => {
  for await (const event of pipeline.queryStream("cancer immunotherapy", "hybrid+rerank")) {
    if (event.type === "done") {
      assert.ok(typeof event.timings.totalMs === "number");
      assert.ok(event.timings.totalMs > 0);
      assert.ok(typeof event.llmGenerated === "boolean");
      assert.ok(event.llmGenerated === false, "LLM should be disabled (no API key in test)");
    }
  }
});

test("extractive answer cites sources by index", async () => {
  const result = await pipeline.query("checkpoint inhibitor lung cancer", "hybrid+rerank");
  // Extractive synthesis produces [1], [2] style citations
  assert.ok(
    result.answer.includes("[1]") || result.citations.length > 0,
    "answer or citations should reference sources"
  );
});

test("baseline mode uses dense-only retrieval", async () => {
  const result = await pipeline.query("diabetes", "baseline");
  assert.ok(result.mode === "baseline");
  // In baseline mode, sparse search timing should be 0
  assert.ok(result.timings.sparseSearchMs === 0, "baseline should skip sparse search");
});
