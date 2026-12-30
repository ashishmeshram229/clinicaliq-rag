export type QueryMode = "baseline" | "hybrid" | "hybrid+rerank";

export interface Citation {
  chunkId: string;
  docId: string;
  docTitle: string;
  page?: number;
  snippet: string;
  score: number;
  grounded: boolean;
  metadata?: {
    pmid?: string;
    year?: number;
    journal?: string;
    authors?: string[];
    meshTerms?: string[];
    doi?: string;
    topic?: string;
    source?: string;
  };
}

export interface ScoredChunk {
  id: string;
  docTitle: string;
  chunkIndex: number;
  text: string;
  score: number;
  metadata?: Record<string, unknown>;
  scores?: { dense?: number; sparse?: number; fused?: number; rerank?: number };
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
  mode: QueryMode;
  llmGenerated?: boolean;
  expandedQueries?: string[];
}

export type StreamEventType =
  | { type: "status"; message: string }
  | { type: "sources"; citations: Citation[]; results: ScoredChunk[]; timings: Partial<QueryTimings> }
  | { type: "token"; text: string }
  | { type: "done"; timings: QueryTimings; llmGenerated: boolean; expandedQueries?: string[] }
  | { type: "error"; message: string };

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  status?: string;
  citations?: Citation[];
  timings?: QueryTimings;
  llmGenerated?: boolean;
  expandedQueries?: string[];
  isStreaming?: boolean;
  error?: string;
}

export interface MetadataFilter {
  topic?: string;
  yearFrom?: number;
  yearTo?: number;
}

export interface HealthResponse {
  status: string;
  corpusSize: number;
  topicCounts: Record<string, number>;
  llmEnabled: boolean;
  llmModel: string | null;
}

export const TOPICS = [
  { value: "", label: "All Topics" },
  { value: "cardiovascular", label: "Cardiovascular" },
  { value: "diabetes", label: "Diabetes" },
  { value: "cancer", label: "Cancer" },
  { value: "mental_health", label: "Mental Health" },
  { value: "infectious", label: "Infectious Disease" },
];

export const MODES: { value: QueryMode; label: string; description: string }[] = [
  { value: "baseline", label: "Dense", description: "Vector search only" },
  { value: "hybrid", label: "Hybrid", description: "BM25 + dense + RRF" },
  { value: "hybrid+rerank", label: "Full Pipeline", description: "Hybrid + cross-encoder rerank" },
];
