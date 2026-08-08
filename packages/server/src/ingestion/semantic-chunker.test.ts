import { test } from "node:test";
import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { semanticChunk } from "./semantic-chunker.js";
import { HashingEmbeddingProvider } from "../embeddings/hashing-embedder.js";
import type { SourceDocument } from "../types/index.js";

test("semanticChunk splits a long document into multiple non-empty chunks", async () => {
  const embedder = new HashingEmbeddingProvider(64);
  const text = Array.from({ length: 30 }, (_, i) => `This is sentence number ${i} about topic ${i % 5}.`).join(
    " "
  );
  const doc: SourceDocument = {
    id: randomUUID(),
    title: "test.txt",
    path: "test.txt",
    mimeType: "text/plain",
    text,
  };

  const chunks = await semanticChunk(doc, embedder, {
    targetTokens: 50,
    maxTokens: 100,
    similarityThreshold: 0.5,
  });

  assert.ok(chunks.length > 1, "expected multiple chunks for a long document");
  for (const c of chunks) {
    assert.ok(c.text.length > 0);
    assert.equal(c.docId, doc.id);
  }
});

test("semanticChunk handles a single-sentence document", async () => {
  const embedder = new HashingEmbeddingProvider(64);
  const doc: SourceDocument = {
    id: randomUUID(),
    title: "short.txt",
    path: "short.txt",
    mimeType: "text/plain",
    text: "Just one short sentence.",
  };
  const chunks = await semanticChunk(doc, embedder, {
    targetTokens: 50,
    maxTokens: 100,
    similarityThreshold: 0.5,
  });
  assert.equal(chunks.length, 1);
});
