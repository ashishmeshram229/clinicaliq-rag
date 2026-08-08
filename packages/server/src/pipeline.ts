import type { Chunk, EmbeddingProvider, QueryResult, RerankProvider, SourceDocument } from "./types/index.js";
import type { AppConfig } from "./config/index.js";
import { HybridRetriever } from "./search/hybrid-retriever.js";
import { semanticChunk } from "./ingestion/semantic-chunker.js";
import { buildCitations, synthesizeAnswer } from "./citation/grounding.js";
import { createVectorStore } from "./store/index.js";

export type QueryMode = "baseline" | "hybrid" | "hybrid+rerank";

/**
 * Top-level orchestrator wiring ingestion -> chunking -> embedding ->
 * indexing -> retrieval -> rerank -> citation grounding. This is the object
 * both the HTTP API and the eval harness call into, so the two never drift
 * out of sync on what "the pipeline" actually does.
 */
export class RagPipeline {
  readonly retriever: HybridRetriever;

  constructor(
    private embedder: EmbeddingProvider,
    private reranker: RerankProvider,
    private config: AppConfig
  ) {
    const vectorStore = createVectorStore(config);
    this.retriever = new HybridRetriever(embedder, vectorStore, config);
  }

  async ingest(docs: SourceDocument[]): Promise<{ chunkCount: number }> {
    const allChunks: Chunk[] = [];
    for (const doc of docs) {
      const chunks = await semanticChunk(doc, this.embedder, {
        targetTokens: this.config.chunk.targetTokens,
        maxTokens: this.config.chunk.maxTokens,
        similarityThreshold: this.config.chunk.semanticSimilarityThreshold,
      });
      allChunks.push(...chunks);
    }
    if (allChunks.length === 0) return { chunkCount: 0 };

    const embeddings = await this.embedder.embed(allChunks.map((c) => c.text));
    await this.retriever.index(allChunks, embeddings);
    return { chunkCount: allChunks.length };
  }

  async query(query: string, mode: QueryMode = "hybrid+rerank"): Promise<QueryResult> {
    const totalStart = performance.now();

    const retrieveMode = mode === "baseline" ? "dense" : "hybrid";
    const { results, timings } = await this.retriever.retrieve(query, {
      mode: retrieveMode,
      topK: mode === "hybrid+rerank" ? this.config.search.fusedTopK : this.config.search.finalTopK,
    });

    let finalResults = results;
    let rerankMs = 0;
    if (mode === "hybrid+rerank") {
      const rerankStart = performance.now();
      const reranked = await this.reranker.rerank(query, results);
      rerankMs = performance.now() - rerankStart;
      finalResults = reranked
        .slice(0, this.config.search.finalTopK)
        .map(({ chunk, score }) => ({
          ...chunk,
          score,
          scores: { ...(results.find((r) => r.id === chunk.id)?.scores || {}), rerank: score },
        }));
    } else {
      finalResults = results.slice(0, this.config.search.finalTopK);
    }

    const citations = buildCitations(query, finalResults);
    const answer = synthesizeAnswer(query, citations);
    const totalMs = performance.now() - totalStart;

    return {
      query,
      answer,
      citations,
      results: finalResults,
      timings: { ...timings, rerankMs, totalMs },
      mode,
    };
  }

  corpusSize(): number {
    return this.retriever.corpusSize();
  }
}
