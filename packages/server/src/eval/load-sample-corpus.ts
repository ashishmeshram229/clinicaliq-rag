import { readdir } from "node:fs/promises";
import { join, dirname, extname } from "node:path";
import { fileURLToPath } from "node:url";
import { loadDocuments } from "../ingestion/loaders.js";
import type { SourceDocument } from "../types/index.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
export const SAMPLE_DOCS_DIR = join(__dirname, "..", "..", "data", "sample-docs");

export async function loadSampleCorpus(): Promise<SourceDocument[]> {
  const files = await readdir(SAMPLE_DOCS_DIR);
  const supported = new Set([".txt", ".md", ".pdf"]);
  const paths = files
    .filter((f) => supported.has(extname(f).toLowerCase()))
    .map((f) => join(SAMPLE_DOCS_DIR, f));
  return loadDocuments(paths);
}
