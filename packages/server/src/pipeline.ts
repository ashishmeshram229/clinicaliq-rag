import type {
  Chunk,
  EmbeddingProvider,
  MetadataFilter,
  QueryResult,
  QueryTimings,
  RerankProvider,
  ScoredChunk,
  SourceDocument,
  StreamEvent,
} from "./types/index.js";
import type { AppConfig } from "./config/index.js";
import { HybridRetriever } from "./search/hybrid-retriever.js";
import { semanticChunk } from "./ingestion/semantic-chunker.js";
import { buildCitations, synthesizeAnswer } from "./citation/grounding.js";
import { createVectorStore } from "./store/index.js";
import { generateAnswer } from "./llm/generator.js";
import { expandQuery } from "./llm/query-expander.js";

export type QueryMode = "baseline" | "hybrid" | "hybrid+rerank";

export interface QueryOptions {
  filters?: MetadataFilter;
  expand?: boolean;
}

export class RagPipeline {
  readonly retriever: HybridRetriever;
  private topicCounts = new Map<string, number>();

  constructor(
    private embedder: EmbeddingProvider,
    private reranker: RerankProvider,
    private config: AppConfig
  ) {
    const vectorStore = createVectorStore(config);
    this.retriever = new HybridRetriever(embedder, vectorStore, config);
  }

  async ingest(
    docs: SourceDocument[],
    meta?: { topicCounts?: Record<string, number> }
  ): Promise<{ chunkCount: number }> {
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

    if (meta?.topicCounts) {
      for (const [topic, count] of Object.entries(meta.topicCounts)) {
        this.topicCounts.set(topic, (this.topicCounts.get(topic) || 0) + count);
      }
    }

    return { chunkCount: allChunks.length };
  }

  /**
   * Streaming pipeline: yields StreamEvents in order:
   *   status → (status) → sources → token... → done
   * Falls back to extractive synthesis when no LLM API key is configured.
   */
  async *queryStream(
    query: string,
    mode: QueryMode = "hybrid+rerank",
    opts?: QueryOptions
  ): AsyncGenerator<StreamEvent> {
    const totalStart = performance.now();

    yield { type: "status", message: "Searching knowledge base..." };

    // Optional multi-query expansion for better recall
    let searchQueries = [query];
    if (opts?.expand && this.config.llm.apiKey) {
      try {
        searchQueries = await expandQuery(query, this.config.llm);
      } catch {
        // Fall back silently to original query
      }
    }

    const retrieveMode = mode === "baseline" ? "dense" : "hybrid";
    const topK =
      mode === "hybrid+rerank"
        ? this.config.search.fusedTopK
        : this.config.search.finalTopK;

    // Retrieve — run expanded queries in parallel, merge by best score
    let allResults: ScoredChunk[];
    let retrievalTimings: { embedMs: number; denseSearchMs: number; sparseSearchMs: number; fusionMs: number };

    if (searchQueries.length === 1) {
      const { results, timings } = await this.retriever.retrieve(query, {
        mode: retrieveMode,
        topK,
      });
      allResults = results;
      retrievalTimings = timings;
    } else {
      const retrievals = await Promise.all(
        searchQueries.map((q) =>
          this.retriever.retrieve(q, {
            mode: retrieveMode,
            topK: Math.ceil(topK * 0.6),
          })
        )
      );
      retrievalTimings = retrievals[0].timings;
      // Deduplicate by chunk ID, keeping highest score
      const seen = new Map<string, ScoredChunk>();
      for (const { results } of retrievals) {
        for (const chunk of results) {
          const existing = seen.get(chunk.id);
          if (!existing || chunk.score > existing.score) {
            seen.set(chunk.id, chunk);
          }
        }
      }
      allResults = [...seen.values()].sort((a, b) => b.score - a.score);
    }

    // Apply metadata filters post-retrieval
    if (opts?.filters) {
      allResults = applyMetadataFilters(allResults, opts.filters);
    }

    // Rerank
    let finalResults = allResults;
    let rerankMs = 0;
    if (mode === "hybrid+rerank" && allResults.length > 0) {
      const rerankStart = performance.now();
      const reranked = await this.reranker.rerank(query, allResults);
      rerankMs = performance.now() - rerankStart;
      finalResults = reranked
        .slice(0, this.config.search.finalTopK)
        .map(({ chunk, score }) => ({
          ...chunk,
          score,
          scores: {
            ...(allResults.find((r) => r.id === chunk.id)?.scores || {}),
            rerank: score,
          },
        }));
    } else {
      finalResults = allResults.slice(0, this.config.search.finalTopK);
    }

    const citations = buildCitations(query, finalResults);

    yield {
      type: "sources",
      citations,
      results: finalResults,
      timings: { ...retrievalTimings, rerankMs },
    };

    // LLM or extractive synthesis
    const llmStart = performance.now();
    const hasLLM = !!this.config.llm.apiKey && citations.length > 0;

    if (hasLLM) {
      yield { type: "status", message: "Generating answer..." };
      try {
        for await (const token of generateAnswer(query, citations, this.config.llm)) {
          yield { type: "token", text: token };
        }
      } catch (err: unknown) {
        // LLM failed — fall back to extractive
        const answer = synthesizeAnswer(query, citations);
        yield { type: "token", text: answer };
      }
    } else {
      const answer = synthesizeAnswer(query, citations);
      yield { type: "token", text: answer };
    }

    const llmMs = performance.now() - llmStart;
    const totalMs = performance.now() - totalStart;

    yield {
      type: "done",
      timings: { ...retrievalTimings, rerankMs, llmMs, totalMs },
      llmGenerated: hasLLM,
      expandedQueries: searchQueries.length > 1 ? searchQueries : undefined,
    };
  }

  /**
   * Non-streaming query — collects the stream into a single QueryResult.
   * Used by the eval harness and the synchronous /api/query endpoint.
   */
  async query(
    query: string,
    mode: QueryMode = "hybrid+rerank",
    opts?: QueryOptions
  ): Promise<QueryResult> {
    let answer = "";
    let citations: QueryResult["citations"] = [];
    let results: QueryResult["results"] = [];
    let timings: QueryTimings = {
      embedMs: 0,
      denseSearchMs: 0,
      sparseSearchMs: 0,
      fusionMs: 0,
      rerankMs: 0,
      totalMs: 0,
    };
    let llmGenerated = false;
    let expandedQueries: string[] | undefined;

    for await (const event of this.queryStream(query, mode, opts)) {
      if (event.type === "token") answer += event.text;
      if (event.type === "sources") {
        citations = event.citations;
        results = event.results;
      }
      if (event.type === "done") {
        timings = event.timings;
        llmGenerated = event.llmGenerated;
        expandedQueries = event.expandedQueries;
      }
    }

    return { query, answer, citations, results, timings, mode, llmGenerated, expandedQueries };
  }

  corpusSize(): number {
    return this.retriever.corpusSize();
  }

  getTopicCounts(): Record<string, number> {
    return Object.fromEntries(this.topicCounts);
  }
}

function applyMetadataFilters(
  chunks: ScoredChunk[],
  filters: MetadataFilter
): ScoredChunk[] {
  return chunks.filter((chunk) => {
    const meta = (chunk.metadata || {}) as Record<string, unknown>;
    if (filters.topic && meta.topic !== filters.topic) return false;
    if (filters.yearFrom && typeof meta.year === "number" && meta.year < filters.yearFrom) return false;
    if (filters.yearTo && typeof meta.year === "number" && meta.year > filters.yearTo) return false;
    return true;
  });
}
