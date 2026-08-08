import { QdrantClient } from "@qdrant/js-client-rest";
import type { EmbeddedChunk, ScoredChunk, VectorStore } from "../types/index.js";

/**
 * Qdrant-backed dense vector store. This is the production path: Qdrant
 * handles HNSW indexing so search stays sub-linear as the corpus grows into
 * the millions of chunks, which the in-memory store cannot do.
 */
export class QdrantVectorStore implements VectorStore {
  readonly name = "qdrant";
  private client: QdrantClient;
  private collection: string;

  constructor(url: string, collection: string) {
    this.client = new QdrantClient({ url });
    this.collection = collection;
  }

  async init(dimension: number): Promise<void> {
    const collections = await this.client.getCollections();
    const exists = collections.collections.some((c) => c.name === this.collection);
    if (!exists) {
      await this.client.createCollection(this.collection, {
        vectors: { size: dimension, distance: "Cosine" },
      });
    }
  }

  async upsert(chunks: EmbeddedChunk[]): Promise<void> {
    if (chunks.length === 0) return;
    await this.client.upsert(this.collection, {
      wait: true,
      points: chunks.map((c) => ({
        id: c.id,
        vector: c.embedding,
        payload: {
          docId: c.docId,
          docTitle: c.docTitle,
          chunkIndex: c.chunkIndex,
          text: c.text,
          startOffset: c.startOffset,
          endOffset: c.endOffset,
          page: c.page ?? null,
        },
      })),
    });
  }

  async search(vector: number[], topK: number): Promise<ScoredChunk[]> {
    const res = await this.client.query(this.collection, {
      query: vector,
      limit: topK,
      with_payload: true,
    });
    return res.points.map((r: any) => {
      const p = r.payload as Record<string, unknown>;
      return {
        id: String(r.id),
        docId: String(p.docId),
        docTitle: String(p.docTitle),
        chunkIndex: Number(p.chunkIndex),
        text: String(p.text),
        startOffset: Number(p.startOffset),
        endOffset: Number(p.endOffset),
        page: p.page == null ? undefined : Number(p.page),
        score: r.score,
      };
    });
  }

  async clear(): Promise<void> {
    await this.client.deleteCollection(this.collection);
  }
}
