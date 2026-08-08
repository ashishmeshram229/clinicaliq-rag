/**
 * Core domain types shared across ingestion, search, rerank, and citation modules.
 */

export interface SourceDocument {
  id: string;
  title: string;
  path: string;
  mimeType: string;
  text: string;
  metadata?: Record<string, unknown>;
}

export interface Chunk {
  id: string;
  docId: string;
  docTitle: string;
  /** Position of this chunk within the document, 0-indexed */
  chunkIndex: number;
  text: string;
  /** Character offsets into the original document text, for citation grounding */
  startOffset: number;
  endOffset: number;
  /** Optional page number for paginated formats like PDF */
  page?: number;
  metadata?: Record<string, unknown>;
}

export interface EmbeddedChunk extends Chunk {
  embedding: number[];
}

export interface ScoredChunk extends Chunk {
  score: number;
  /** Per-stage score breakdown for observability/debugging */
  scores?: {
    dense?: number;
    sparse?: number;
    fused?: number;
    rerank?: number;
  };
}

export interface Citation {
  chunkId: string;
  docId: string;
  docTitle: string;
  page?: number;
  snippet: string;
  score: number;
  /** Whether the citation's span was verified to lexically overlap the claim it supports */
  grounded: boolean;
}

export interface QueryResult {
  query: string;
  answer: string;
  citations: Citation[];
  results: ScoredChunk[];
  timings: {
    embedMs: number;
    denseSearchMs: number;
    sparseSearchMs: number;
    fusionMs: number;
    rerankMs: number;
    totalMs: number;
  };
  mode: "baseline" | "hybrid" | "hybrid+rerank";
}

export interface EmbeddingProvider {
  readonly name: string;
  readonly dimension: number;
  embed(texts: string[]): Promise<number[][]>;
}

export interface RerankProvider {
  readonly name: string;
  rerank(query: string, candidates: Chunk[]): Promise<{ chunk: Chunk; score: number }[]>;
}

export interface VectorStore {
  readonly name: string;
  init(dimension: number): Promise<void>;
  upsert(chunks: EmbeddedChunk[]): Promise<void>;
  search(vector: number[], topK: number): Promise<ScoredChunk[]>;
  clear(): Promise<void>;
}
