export type QueryMode = "baseline" | "hybrid" | "hybrid+rerank";

export interface Citation {
  chunkId: string;
  docId: string;
  docTitle: string;
  page?: number;
  snippet: string;
  score: number;
  grounded: boolean;
}

export interface ScoredChunk {
  id: string;
  docTitle: string;
  chunkIndex: number;
  text: string;
  score: number;
  scores?: { dense?: number; sparse?: number; fused?: number; rerank?: number };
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
  mode: QueryMode;
}
