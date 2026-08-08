import { test } from "node:test";
import assert from "node:assert/strict";
import { reciprocalRankFusion } from "./fusion.js";
import type { ScoredChunk } from "../types/index.js";

function sc(id: string, score: number): ScoredChunk {
  return {
    id,
    docId: "doc",
    docTitle: "doc",
    chunkIndex: 0,
    text: id,
    startOffset: 0,
    endOffset: 0,
    score,
  };
}

test("reciprocalRankFusion boosts items appearing in both lists", () => {
  const dense = [sc("A", 0.9), sc("B", 0.8), sc("C", 0.7)];
  const sparse = [sc("B", 5), sc("D", 4), sc("A", 3)];

  const fused = reciprocalRankFusion([dense, sparse], 60, 10);
  const ids = fused.map((f) => f.id);

  // A and B appear in both lists so should outrank C and D, which appear once.
  assert.ok(ids.indexOf("A") < ids.indexOf("C"));
  assert.ok(ids.indexOf("B") < ids.indexOf("D"));
});

test("reciprocalRankFusion respects topK", () => {
  const dense = [sc("A", 1), sc("B", 1), sc("C", 1)];
  const fused = reciprocalRankFusion([dense], 60, 2);
  assert.equal(fused.length, 2);
});
