import { test } from "node:test";
import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { BM25Index } from "./bm25-index.js";
import type { Chunk } from "../types/index.js";

function chunk(docTitle: string, text: string): Chunk {
  return {
    id: randomUUID(),
    docId: docTitle,
    docTitle,
    chunkIndex: 0,
    text,
    startOffset: 0,
    endOffset: text.length,
  };
}

test("BM25Index ranks exact keyword matches above unrelated text", () => {
  const idx = new BM25Index();
  idx.build([
    chunk("a.txt", "The corporate travel policy requires flights booked 14 days in advance."),
    chunk("b.txt", "The office plant watering schedule is every Tuesday and Friday."),
    chunk("c.txt", "Security incidents must be reported within one hour of discovery."),
  ]);

  const results = idx.search("flight booking advance notice", 3);
  assert.ok(results.length > 0, "expected at least one result");
  assert.equal(results[0].docTitle, "a.txt");
});

test("BM25Index returns empty array for empty corpus", () => {
  const idx = new BM25Index();
  idx.build([]);
  assert.deepEqual(idx.search("anything", 5), []);
});
