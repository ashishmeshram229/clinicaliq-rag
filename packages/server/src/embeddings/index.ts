import type { EmbeddingProvider } from "../types/index.js";
import type { EmbeddingProviderKind } from "../config/index.js";
import { TransformerEmbeddingProvider } from "./transformer-embedder.js";
import { HashingEmbeddingProvider } from "./hashing-embedder.js";

export function createEmbeddingProvider(kind: EmbeddingProviderKind): EmbeddingProvider {
  switch (kind) {
    case "transformer":
      return new TransformerEmbeddingProvider();
    case "hashing":
      return new HashingEmbeddingProvider();
    default:
      throw new Error(`Unknown embedding provider: ${kind}`);
  }
}

export * from "./transformer-embedder.js";
export * from "./hashing-embedder.js";
