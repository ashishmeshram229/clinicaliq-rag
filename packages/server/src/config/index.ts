export type EmbeddingProviderKind = "transformer" | "hashing";
export type RerankProviderKind = "transformer" | "lexical";
export type VectorStoreKind = "qdrant" | "memory";

export interface AppConfig {
  port: number;
  embeddingProvider: EmbeddingProviderKind;
  rerankProvider: RerankProviderKind;
  vectorStore: VectorStoreKind;
  qdrantUrl: string;
  qdrantCollection: string;
  chunk: {
    targetTokens: number;
    maxTokens: number;
    semanticSimilarityThreshold: number;
  };
  search: {
    denseTopK: number;
    sparseTopK: number;
    fusedTopK: number;
    finalTopK: number;
    rrfK: number;
  };
}

function envInt(key: string, fallback: number): number {
  const v = process.env[key];
  if (!v) return fallback;
  const n = Number.parseInt(v, 10);
  return Number.isFinite(n) ? n : fallback;
}

function envFloat(key: string, fallback: number): number {
  const v = process.env[key];
  if (!v) return fallback;
  const n = Number.parseFloat(v);
  return Number.isFinite(n) ? n : fallback;
}

export function loadConfig(): AppConfig {
  return {
    port: envInt("PORT", 8080),
    embeddingProvider: (process.env.EMBEDDING_PROVIDER as EmbeddingProviderKind) || "transformer",
    rerankProvider: (process.env.RERANK_PROVIDER as RerankProviderKind) || "transformer",
    vectorStore: (process.env.VECTOR_STORE as VectorStoreKind) || "memory",
    qdrantUrl: process.env.QDRANT_URL || "http://localhost:6333",
    qdrantCollection: process.env.QDRANT_COLLECTION || "rag_chunks",
    chunk: {
      targetTokens: envInt("CHUNK_TARGET_TOKENS", 220),
      maxTokens: envInt("CHUNK_MAX_TOKENS", 400),
      semanticSimilarityThreshold: envFloat("CHUNK_SIMILARITY_THRESHOLD", 0.55),
    },
    search: {
      denseTopK: envInt("DENSE_TOP_K", 25),
      sparseTopK: envInt("SPARSE_TOP_K", 25),
      fusedTopK: envInt("FUSED_TOP_K", 20),
      finalTopK: envInt("FINAL_TOP_K", 5),
      rrfK: envInt("RRF_K", 60),
    },
  };
}
