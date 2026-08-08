import type { EmbeddingProvider } from "../types/index.js";
import { tokenizeWords } from "../util/text.js";

/**
 * Deterministic, dependency-free embedding provider using the hashing trick
 * (a la scikit-learn's HashingVectorizer): each token is hashed into one of
 * `dimension` buckets with a signed count, then the vector is L2-normalized.
 *
 * This exists so the pipeline can run fully offline with zero downloads and
 * zero network calls — useful for CI, air-gapped environments, and local
 * development/testing. It captures lexical overlap but not real semantics,
 * so retrieval quality is lower than the transformer provider; swap
 * EMBEDDING_PROVIDER=transformer for production-quality embeddings.
 */
export class HashingEmbeddingProvider implements EmbeddingProvider {
  readonly name = "hashing-vectorizer";
  readonly dimension: number;

  constructor(dimension = 384) {
    this.dimension = dimension;
  }

  async embed(texts: string[]): Promise<number[][]> {
    return texts.map((t) => this.embedOne(t));
  }

  private embedOne(text: string): number[] {
    const vec = new Array(this.dimension).fill(0);
    const tokens = tokenizeWords(text);
    for (const token of tokens) {
      const h = hash32(token);
      const bucket = h % this.dimension;
      const sign = (h >>> 31) % 2 === 0 ? 1 : -1;
      vec[bucket] += sign;
    }
    // Add character n-grams for partial robustness to token mismatch.
    for (let i = 0; i < text.length - 2; i++) {
      const gram = text.slice(i, i + 3).toLowerCase();
      const h = hash32(gram);
      const bucket = h % this.dimension;
      vec[bucket] += 0.25;
    }
    let norm = 0;
    for (const x of vec) norm += x * x;
    norm = Math.sqrt(norm) || 1;
    return vec.map((x) => x / norm);
  }
}

function hash32(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}
