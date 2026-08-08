import type { Chunk, RerankProvider } from "../types/index.js";
import { tokenizeWords } from "../util/text.js";

/**
 * Dependency-free fallback reranker using query/passage token overlap
 * (weighted Jaccard-ish score) plus a small bonus for exact phrase matches.
 * Not a substitute for a real cross-encoder, but keeps the rerank stage
 * functional offline/in CI. Swap RERANK_PROVIDER=transformer for production.
 */
export class LexicalReranker implements RerankProvider {
  readonly name = "lexical-overlap";

  async rerank(query: string, candidates: Chunk[]): Promise<{ chunk: Chunk; score: number }[]> {
    const queryTokens = new Set(tokenizeWords(query));
    const queryLower = query.toLowerCase();

    const scored = candidates.map((chunk) => {
      const chunkTokens = tokenizeWords(chunk.text);
      const chunkTokenSet = new Set(chunkTokens);
      let overlap = 0;
      for (const t of queryTokens) if (chunkTokenSet.has(t)) overlap++;
      const overlapScore = queryTokens.size > 0 ? overlap / queryTokens.size : 0;
      const phraseBonus = chunk.text.toLowerCase().includes(queryLower) ? 0.5 : 0;
      return { chunk, score: overlapScore + phraseBonus };
    });

    scored.sort((a, b) => b.score - a.score);
    return scored;
  }
}
