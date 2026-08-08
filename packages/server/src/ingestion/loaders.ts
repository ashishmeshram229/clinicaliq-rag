import { readFile } from "node:fs/promises";
import { basename, extname } from "node:path";
import { randomUUID } from "node:crypto";
import type { SourceDocument } from "../types/index.js";

/**
 * Loads a single document from disk into a normalized SourceDocument.
 * Supports .txt, .md, and .pdf. Extend here for .docx/.html as needed.
 */
export async function loadDocument(path: string): Promise<SourceDocument> {
  const ext = extname(path).toLowerCase();
  const title = basename(path);

  let text: string;
  let mimeType: string;

  if (ext === ".pdf") {
    const buf = await readFile(path);
    const pdfParse = (await import("pdf-parse")).default;
    const parsed = await pdfParse(buf);
    text = parsed.text;
    mimeType = "application/pdf";
  } else if (ext === ".md") {
    const raw = await readFile(path, "utf-8");
    const matter = (await import("gray-matter")).default;
    const { content } = matter(raw);
    text = content;
    mimeType = "text/markdown";
  } else {
    text = await readFile(path, "utf-8");
    mimeType = "text/plain";
  }

  return {
    id: randomUUID(),
    title,
    path,
    mimeType,
    text: text.trim(),
  };
}

export async function loadDocuments(paths: string[]): Promise<SourceDocument[]> {
  const docs: SourceDocument[] = [];
  for (const p of paths) {
    docs.push(await loadDocument(p));
  }
  return docs;
}
