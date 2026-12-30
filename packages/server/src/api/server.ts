import express, { type Request, type Response, type NextFunction } from "express";
import cors from "cors";
import pino from "pino";
import rateLimit from "express-rate-limit";
import { loadConfig } from "../config/index.js";
import { createEmbeddingProvider } from "../embeddings/index.js";
import { createRerankProvider } from "../rerank/index.js";
import { RagPipeline } from "../pipeline.js";
import { createRouter } from "./routes.js";

export const logger = pino({
  level: process.env.LOG_LEVEL ?? "info",
  transport:
    process.env.NODE_ENV !== "production"
      ? { target: "pino-pretty", options: { colorize: true } }
      : undefined,
});

/** Structured request logging middleware using pino directly. */
function requestLogger(req: Request, res: Response, next: NextFunction): void {
  const start = performance.now();
  res.on("finish", () => {
    const ms = parseFloat((performance.now() - start).toFixed(1));
    const level = res.statusCode >= 500 ? "error" : "info";
    logger[level](
      { method: req.method, url: req.url, status: res.statusCode, ms },
      `${req.method} ${req.url} → ${res.statusCode} (${ms}ms)`
    );
  });
  next();
}

async function main() {
  const config = loadConfig();
  const embedder = createEmbeddingProvider(config.embeddingProvider);
  const reranker = createRerankProvider(config.rerankProvider);
  const pipeline = new RagPipeline(embedder, reranker, config);

  const app = express();
  app.use(cors());
  app.use(express.json({ limit: "10mb" }));
  app.use(requestLogger);

  // Rate limiting — applied before routes
  app.use(
    "/api",
    rateLimit({
      windowMs: config.rateLimit.windowMs,
      max: config.rateLimit.max,
      standardHeaders: true,
      legacyHeaders: false,
      message: { error: "Too many requests, please try again shortly." },
    })
  );

  app.use("/api", createRouter(pipeline, config));

  const server = app.listen(config.port, () => {
    logger.info(
      {
        port: config.port,
        embeddingProvider: embedder.name,
        rerankProvider: reranker.name,
        vectorStore: config.vectorStore,
        llm: config.llm.apiKey ? config.llm.model : "disabled (no API key)",
      },
      "ClinicalIQ RAG API ready"
    );
  });

  // Graceful shutdown
  const shutdown = () => {
    logger.info("Shutting down...");
    server.close(() => process.exit(0));
    setTimeout(() => process.exit(1), 10_000);
  };
  process.on("SIGTERM", shutdown);
  process.on("SIGINT", shutdown);
}

main().catch((err) => {
  logger.error({ err }, "Fatal error starting server");
  process.exit(1);
});
