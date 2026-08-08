import type { RerankProvider } from "../types/index.js";
import type { RerankProviderKind } from "../config/index.js";
import { TransformerReranker } from "./transformer-reranker.js";
import { LexicalReranker } from "./lexical-reranker.js";

export function createRerankProvider(kind: RerankProviderKind): RerankProvider {
  switch (kind) {
    case "transformer":
      return new TransformerReranker();
    case "lexical":
      return new LexicalReranker();
    default:
      throw new Error(`Unknown rerank provider: ${kind}`);
  }
}

export * from "./transformer-reranker.js";
export * from "./lexical-reranker.js";
