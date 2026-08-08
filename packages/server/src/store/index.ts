import type { VectorStore } from "../types/index.js";
import type { AppConfig } from "../config/index.js";
import { InMemoryVectorStore } from "./memory-store.js";
import { QdrantVectorStore } from "./qdrant-store.js";

export function createVectorStore(config: AppConfig): VectorStore {
  switch (config.vectorStore) {
    case "qdrant":
      return new QdrantVectorStore(config.qdrantUrl, config.qdrantCollection);
    case "memory":
      return new InMemoryVectorStore();
    default:
      throw new Error(`Unknown vector store: ${config.vectorStore}`);
  }
}

export * from "./memory-store.js";
export * from "./qdrant-store.js";
