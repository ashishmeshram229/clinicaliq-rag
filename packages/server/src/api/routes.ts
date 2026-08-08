import { Router, type Request, type Response } from "express";
import { z } from "zod";
import { readdir } from "node:fs/promises";
import { join, extname } from "node:path";
import type { RagPipeline } from "../pipeline.js";
import { loadDocuments } from "../ingestion/loaders.js";

const QuerySchema = z.object({
  query: z.string().min(1),
  mode: z.enum(["baseline", "hybrid", "hybrid+rerank"]).optional(),
});

const IngestPathsSchema = z.object({
  paths: z.array(z.string()).optional(),
  directory: z.string().optional(),
});

export function createRouter(pipeline: RagPipeline): Router {
  const router = Router();

  router.get("/health", (_req: Request, res: Response) => {
    res.json({ status: "ok", corpusSize: pipeline.corpusSize() });
  });

  router.post("/ingest", async (req: Request, res: Response) => {
    const parsed = IngestPathsSchema.safeParse(req.body);
    if (!parsed.success) {
      return res.status(400).json({ error: parsed.error.flatten() });
    }

    try {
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
        return res.status(400).json({ error: "No paths or directory provided" });
      }

      const docs = await loadDocuments(paths);
      const result = await pipeline.ingest(docs);
      res.json({ ingestedDocs: docs.length, ...result });
    } catch (err: any) {
      res.status(500).json({ error: err.message ?? String(err) });
    }
  });

  router.post("/query", async (req: Request, res: Response) => {
    const parsed = QuerySchema.safeParse(req.body);
    if (!parsed.success) {
      return res.status(400).json({ error: parsed.error.flatten() });
    }
    try {
      const result = await pipeline.query(parsed.data.query, parsed.data.mode ?? "hybrid+rerank");
      res.json(result);
    } catch (err: any) {
      res.status(500).json({ error: err.message ?? String(err) });
    }
  });

  return router;
}
