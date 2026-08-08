import type { EmbeddedChunk, ScoredChunk, VectorStore } from "../types/index.js";
import { cosineSimilarity } from "../util/text.js";

/**
 * Brute-force in-memory vector store. O(n) per query, fine up to tens of
 * thousands of chunks. Used for local dev/testing and CI where standing up
 * Qdrant isn't practical; swap VECTOR_STORE=qdrant for production scale.
 */
export class InMemoryVectorStore implements VectorStore {
  readonly name = "in-memory";
  private items: EmbeddedChunk[] = [];

  async init(_dimension: number): Promise<void> {
    // no-op
  }

  async upsert(chunks: EmbeddedChunk[]): Promise<void> {
    const byId = new Map(this.items.map((c) => [c.id, c]));
    for (const c of chunks) byId.set(c.id, c);
    this.items = Array.from(byId.values());
  }

  async search(vector: number[], topK: number): Promise<ScoredChunk[]> {
    const scored: ScoredChunk[] = this.items.map((item) => ({
      ...item,
      score: cosineSimilarity(vector, item.embedding),
    }));
    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, topK);
  }

  async clear(): Promise<void> {
    this.items = [];
  }

  size(): number {
    return this.items.length;
  }
}
