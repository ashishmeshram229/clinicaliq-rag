import type { Chunk, ScoredChunk } from "../types/index.js";
import { tokenizeWords } from "../util/text.js";

/**
 * Classic Okapi BM25 sparse retriever, implemented from scratch (no native
 * deps) over the in-process chunk set. This is the "keyword" half of hybrid
 * search: it catches exact terms, IDs, codes, and acronyms that dense
 * embeddings often blur together (e.g. "SOC 2", "clause 4.2", "PTO-114"),
 * which is the main failure mode hybrid search is designed to patch.
 */
export class BM25Index {
  private k1 = 1.5;
  private b = 0.75;

  private chunks: Chunk[] = [];
  private docFreq: Map<string, number> = new Map();
  private termFreqs: Map<string, number>[] = [];
  private docLengths: number[] = [];
  private avgDocLength = 0;

  build(chunks: Chunk[]): void {
    this.chunks = chunks;
    this.docFreq.clear();
    this.termFreqs = [];
    this.docLengths = [];

    for (const chunk of chunks) {
      const tokens = tokenizeWords(chunk.text);
      const tf = new Map<string, number>();
      for (const t of tokens) tf.set(t, (tf.get(t) || 0) + 1);
      this.termFreqs.push(tf);
      this.docLengths.push(tokens.length);
      for (const term of tf.keys()) {
        this.docFreq.set(term, (this.docFreq.get(term) || 0) + 1);
      }
    }

    this.avgDocLength =
      this.docLengths.reduce((a, b) => a + b, 0) / Math.max(1, this.docLengths.length);
  }

  search(query: string, topK: number): ScoredChunk[] {
    if (this.chunks.length === 0) return [];
    const queryTerms = Array.from(new Set(tokenizeWords(query)));
    const N = this.chunks.length;

    const scores = this.chunks.map((chunk, idx) => {
      const tf = this.termFreqs[idx];
      const docLen = this.docLengths[idx] || 1;
      let score = 0;
      for (const term of queryTerms) {
        const df = this.docFreq.get(term) || 0;
        if (df === 0) continue;
        const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
        const f = tf.get(term) || 0;
        if (f === 0) continue;
        const numerator = f * (this.k1 + 1);
        const denominator = f + this.k1 * (1 - this.b + (this.b * docLen) / this.avgDocLength);
        score += idf * (numerator / denominator);
      }
      return { chunk, score };
    });

    scores.sort((a, b) => b.score - a.score);
    return scores
      .filter((s) => s.score > 0)
      .slice(0, topK)
      .map((s) => ({ ...s.chunk, score: s.score }));
  }

  size(): number {
    return this.chunks.length;
  }
}
