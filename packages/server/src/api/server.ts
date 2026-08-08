import express from "express";
import cors from "cors";
import { loadConfig } from "../config/index.js";
import { createEmbeddingProvider } from "../embeddings/index.js";
import { createRerankProvider } from "../rerank/index.js";
import { RagPipeline } from "../pipeline.js";
import { createRouter } from "./routes.js";

async function main() {
  const config = loadConfig();
  const embedder = createEmbeddingProvider(config.embeddingProvider);
  const reranker = createRerankProvider(config.rerankProvider);
  const pipeline = new RagPipeline(embedder, reranker, config);

  const app = express();
  app.use(cors());
  app.use(express.json({ limit: "10mb" }));

  // Structured latency logging middleware for observability.
  app.use((req, res, next) => {
    const start = performance.now();
    res.on("finish", () => {
      const ms = (performance.now() - start).toFixed(1);
      console.log(`${req.method} ${req.path} -> ${res.statusCode} (${ms}ms)`);
    });
    next();
  });

  app.use("/api", createRouter(pipeline));

  app.listen(config.port, () => {
    console.log(`Enterprise RAG Platform API listening on :${config.port}`);
    console.log(`  embedding provider: ${embedder.name}`);
    console.log(`  rerank provider:    ${reranker.name}`);
    console.log(`  vector store:       ${config.vectorStore}`);
  });
}

main().catch((err) => {
  console.error("Fatal error starting server:", err);
  process.exit(1);
});
