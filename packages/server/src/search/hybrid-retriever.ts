import type { Chunk, EmbeddedChunk, EmbeddingProvider, ScoredChunk, VectorStore } from "../types/index.js";
import type { AppConfig } from "../config/index.js";
import { BM25Index } from "./bm25-index.js";
import { reciprocalRankFusion } from "./fusion.js";

export interface RetrieveOptions {
  /** "dense" = dense-only baseline, "hybrid" = BM25 + dense fused via RRF */
  mode: "dense" | "hybrid";
  topK?: number;
}

export interface RetrieveResult {
  results: ScoredChunk[];
  timings: { embedMs: number; denseSearchMs: number; sparseSearchMs: number; fusionMs: number };
}

/**
 * Orchestrates the retrieval stage: embeds the query, searches the dense
 * vector store, searches the BM25 sparse index, and fuses both with RRF.
 * Also owns the chunk corpus so BM25 and citation lookups have full text
 * available (the vector store payload duplicates this for standalone
 * queries, but keeping an in-process index avoids a round trip per chunk).
 */
export class HybridRetriever {
  private bm25 = new BM25Index();
  private chunksById = new Map<string, Chunk>();

  constructor(
    private embedder: EmbeddingProvider,
    private vectorStore: VectorStore,
    private config: AppConfig
  ) {}

  async index(chunks: Chunk[], embeddings: number[][]): Promise<void> {
    for (const c of chunks) this.chunksById.set(c.id, c);
    this.bm25.build(Array.from(this.chunksById.values()));

    await this.vectorStore.init(this.embedder.dimension);
    const embedded: EmbeddedChunk[] = chunks.map((c, i) => ({ ...c, embedding: embeddings[i] }));
    await this.vectorStore.upsert(embedded);
  }

  getChunk(id: string): Chunk | undefined {
    return this.chunksById.get(id);
  }

  async retrieve(query: string, options: RetrieveOptions): Promise<RetrieveResult> {
    const t0 = performance.now();
    const [queryVector] = await this.embedder.embed([query]);
    const embedMs = performance.now() - t0;

    const t1 = performance.now();
    const denseResults = await this.vectorStore.search(queryVector, this.config.search.denseTopK);
    const denseSearchMs = performance.now() - t1;

    if (options.mode === "dense") {
      const topK = options.topK ?? this.config.search.finalTopK;
      return {
        results: denseResults.slice(0, topK).map((r) => ({ ...r, scores: { dense: r.score } })),
        timings: { embedMs, denseSearchMs, sparseSearchMs: 0, fusionMs: 0 },
      };
    }

    const t2 = performance.now();
    const sparseResults = this.bm25.search(query, this.config.search.sparseTopK);
    const sparseSearchMs = performance.now() - t2;

    const t3 = performance.now();
    const fused = reciprocalRankFusion(
      [denseResults, sparseResults],
      this.config.search.rrfK,
      options.topK ?? this.config.search.fusedTopK
    );
    const fusionMs = performance.now() - t3;

    return {
      results: fused,
      timings: { embedMs, denseSearchMs, sparseSearchMs, fusionMs },
    };
  }

  corpusSize(): number {
    return this.chunksById.size;
  }
}
