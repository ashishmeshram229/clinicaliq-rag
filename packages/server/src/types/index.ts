/**
 * Core domain types shared across ingestion, search, rerank, citation, and LLM modules.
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
  chunkIndex: number;
  text: string;
  startOffset: number;
  endOffset: number;
  page?: number;
  metadata?: Record<string, unknown>;
}

export interface EmbeddedChunk extends Chunk {
  embedding: number[];
}

export interface ScoredChunk extends Chunk {
  score: number;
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
  grounded: boolean;
  metadata?: Record<string, unknown>;
}

export interface QueryTimings {
  embedMs: number;
  denseSearchMs: number;
  sparseSearchMs: number;
  fusionMs: number;
  rerankMs: number;
  llmMs?: number;
  totalMs: number;
}

export interface QueryResult {
  query: string;
  answer: string;
  citations: Citation[];
  results: ScoredChunk[];
  timings: QueryTimings;
  mode: "baseline" | "hybrid" | "hybrid+rerank";
  llmGenerated?: boolean;
  expandedQueries?: string[];
}

export type StreamEvent =
  | { type: "status"; message: string }
  | { type: "sources"; citations: Citation[]; results: ScoredChunk[]; timings: Partial<QueryTimings> }
  | { type: "token"; text: string }
  | { type: "done"; timings: QueryTimings; llmGenerated: boolean; expandedQueries?: string[] }
  | { type: "error"; message: string };

export interface MetadataFilter {
  topic?: string;
  yearFrom?: number;
  yearTo?: number;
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
