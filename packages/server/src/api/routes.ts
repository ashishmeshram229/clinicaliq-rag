import { Router, type Request, type Response } from "express";
import { z } from "zod";
import { readdir } from "node:fs/promises";
import { join, extname, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import type { RagPipeline, QueryMode } from "../pipeline.js";
import type { AppConfig } from "../config/index.js";
import { loadDocuments } from "../ingestion/loaders.js";
import { loadPubMedDocuments } from "../ingestion/pubmed-loader.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const PUBMED_DATA_DIR = join(__dirname, "..", "..", "data", "pubmed");
const SAMPLE_DOCS_DIR = join(__dirname, "..", "..", "data", "sample-docs");

const QuerySchema = z.object({
  query: z.string().min(1).max(1000),
  mode: z.enum(["baseline", "hybrid", "hybrid+rerank"]).optional(),
  expand: z.boolean().optional(),
  filters: z
    .object({
      topic: z.string().optional(),
      yearFrom: z.number().int().min(1900).max(2100).optional(),
      yearTo: z.number().int().min(1900).max(2100).optional(),
    })
    .optional(),
});

const IngestSchema = z.object({
  paths: z.array(z.string()).optional(),
  directory: z.string().optional(),
  source: z.enum(["pubmed", "sample"]).optional(),
});

export function createRouter(pipeline: RagPipeline, config: AppConfig): Router {
  const router = Router();

  // ── Health ────────────────────────────────────────────────────────────────
  router.get("/health", (_req: Request, res: Response) => {
    res.json({
      status: "ok",
      corpusSize: pipeline.corpusSize(),
      topicCounts: pipeline.getTopicCounts(),
      llmEnabled: !!config.llm.apiKey,
      llmModel: config.llm.apiKey ? config.llm.model : null,
    });
  });

  // ── Ingest ────────────────────────────────────────────────────────────────
  router.post("/ingest", async (req: Request, res: Response) => {
    const parsed = IngestSchema.safeParse(req.body);
    if (!parsed.success) {
      return res.status(400).json({ error: parsed.error.flatten() });
    }

    try {
      const { source } = parsed.data;

      // PubMed JSON source
      if (source === "pubmed") {
        const { docs, topicCounts } = await loadPubMedDocuments(PUBMED_DATA_DIR);
        if (docs.length === 0) {
          return res.status(404).json({
            error:
              "No PubMed data found. Run `npm run fetch:pubmed` first to download abstracts.",
          });
        }
        const result = await pipeline.ingest(docs, { topicCounts });
        return res.json({
          ingestedDocs: docs.length,
          topicCounts,
          ...result,
        });
      }

      // Sample documents source
      if (source === "sample") {
        const files = await readdir(SAMPLE_DOCS_DIR);
        const supported = new Set([".txt", ".md", ".pdf"]);
        const paths = files
          .filter((f) => supported.has(extname(f).toLowerCase()))
          .map((f) => join(SAMPLE_DOCS_DIR, f));
        const docs = await loadDocuments(paths);
        const result = await pipeline.ingest(docs);
        return res.json({ ingestedDocs: docs.length, ...result });
      }

      // Explicit paths / directory
      let paths = parsed.data.paths ?? [];
      if (parsed.data.directory) {
        const files = await readdir(parsed.data.directory);
        const supported = new Set([".txt", ".md", ".pdf"]);
        paths = paths.concat(
          files
            .filter((f) => supported.has(extname(f).toLowerCase()))
            .map((f) => join(parsed.data.directory as string, f))
        );
      }
      if (paths.length === 0) {
        return res
          .status(400)
          .json({ error: "Provide paths, directory, or source (pubmed|sample)" });
      }
      const docs = await loadDocuments(paths);
      const result = await pipeline.ingest(docs);
      res.json({ ingestedDocs: docs.length, ...result });
    } catch (err: unknown) {
      res
        .status(500)
        .json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  // ── Query (synchronous) ───────────────────────────────────────────────────
  router.post("/query", async (req: Request, res: Response) => {
    const parsed = QuerySchema.safeParse(req.body);
    if (!parsed.success) {
      return res.status(400).json({ error: parsed.error.flatten() });
    }
    try {
      const { query, mode, expand, filters } = parsed.data;
      const result = await pipeline.query(
        query,
        (mode ?? "hybrid+rerank") as QueryMode,
        { expand, filters }
      );
      res.json(result);
    } catch (err: unknown) {
      res
        .status(500)
        .json({ error: err instanceof Error ? err.message : String(err) });
    }
  });

  // ── Query (streaming SSE) ─────────────────────────────────────────────────
  router.post("/query/stream", async (req: Request, res: Response) => {
    const parsed = QuerySchema.safeParse(req.body);
    if (!parsed.success) {
      return res.status(400).json({ error: parsed.error.flatten() });
    }

    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");
    res.setHeader("X-Accel-Buffering", "no"); // disable nginx buffering
    res.flushHeaders();

    const write = (event: string, data: unknown) => {
      res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    };

    try {
      const { query, mode, expand, filters } = parsed.data;
      for await (const event of pipeline.queryStream(
        query,
        (mode ?? "hybrid+rerank") as QueryMode,
        { expand, filters }
      )) {
        write(event.type, event);
      }
    } catch (err: unknown) {
      write("error", { message: err instanceof Error ? err.message : String(err) });
    } finally {
      res.end();
    }
  });

  // ── Documents ─────────────────────────────────────────────────────────────
  router.get("/documents", (_req: Request, res: Response) => {
    res.json({
      totalChunks: pipeline.corpusSize(),
      topicBreakdown: pipeline.getTopicCounts(),
    });
  });

  return router;
}
