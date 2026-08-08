import type { ScoredChunk } from "../types/index.js";

/**
 * Reciprocal Rank Fusion: combines two ranked lists (dense + sparse) into one
 * by rank position rather than raw score, which sidesteps the problem that
 * cosine similarity and BM25 scores live on incomparable scales. Score for a
 * chunk = sum over lists of 1 / (k + rank). k damps the influence of any
 * single list's top hit so no one retriever dominates.
 */
export function reciprocalRankFusion(
  lists: ScoredChunk[][],
  k: number,
  topK: number
): ScoredChunk[] {
  const fused = new Map<string, ScoredChunk & { fusedScore: number }>();

  lists.forEach((list) => {
    list.forEach((chunk, rank) => {
      const contribution = 1 / (k + rank + 1);
      const existing = fused.get(chunk.id);
      if (existing) {
        existing.fusedScore += contribution;
      } else {
        fused.set(chunk.id, { ...chunk, fusedScore: contribution });
      }
    });
  });

  const result = Array.from(fused.values())
    .sort((a, b) => b.fusedScore - a.fusedScore)
    .slice(0, topK)
    .map((c) => ({
      ...c,
      score: c.fusedScore,
      scores: { fused: c.fusedScore },
    }));

  return result;
}
