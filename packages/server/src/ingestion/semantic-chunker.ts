import { randomUUID } from "node:crypto";
import type { Chunk, EmbeddingProvider, SourceDocument } from "../types/index.js";
import { cosineSimilarity, estimateTokens, splitSentences } from "../util/text.js";

export interface ChunkerOptions {
  targetTokens: number;
  maxTokens: number;
  similarityThreshold: number;
}

/**
 * Semantic chunking: walks sentence-by-sentence, embedding each sentence and
 * comparing it against the running centroid of the *current* chunk. As long as
 * the new sentence stays topically similar (cosine >= threshold) and the chunk
 * hasn't hit its token ceiling, it's merged in. A similarity drop or token
 * ceiling starts a new chunk. This tracks topic shifts instead of chopping
 * text at arbitrary fixed-size boundaries, which is the main lever for
 * retrieval precision: chunks end up topically coherent, so a query embedding
 * matches a whole idea rather than a fragment of one idea + a fragment of the
 * next.
 *
 * Falls back to fixed-size sentence windows if the document is too short to
 * benefit from similarity comparison, or if embedding fails.
 */
export async function semanticChunk(
  doc: SourceDocument,
  embedder: EmbeddingProvider,
  options: ChunkerOptions
): Promise<Chunk[]> {
  const sentences = splitSentences(doc.text);
  if (sentences.length === 0) return [];
  if (sentences.length === 1) {
    return [makeChunk(doc, 0, sentences[0], doc.text)];
  }

  let embeddings: number[][];
  try {
    embeddings = await embedder.embed(sentences);
  } catch (err) {
    return fixedWindowChunk(doc, sentences, options);
  }

  const chunks: Chunk[] = [];
  let currentSentences: string[] = [sentences[0]];
  let currentVectors: number[][] = [embeddings[0]];
  let currentTokens = estimateTokens(sentences[0]);

  const centroid = (vectors: number[][]): number[] => {
    const dim = vectors[0].length;
    const out = new Array(dim).fill(0);
    for (const v of vectors) {
      for (let i = 0; i < dim; i++) out[i] += v[i];
    }
    return out.map((x) => x / vectors.length);
  };

  for (let i = 1; i < sentences.length; i++) {
    const sentence = sentences[i];
    const vector = embeddings[i];
    const sentenceTokens = estimateTokens(sentence);
    const sim = cosineSimilarity(centroid(currentVectors), vector);

    const wouldExceedMax = currentTokens + sentenceTokens > options.maxTokens;
    const pastTargetAndTopicShift =
      currentTokens >= options.targetTokens && sim < options.similarityThreshold;

    if (wouldExceedMax || pastTargetAndTopicShift) {
      chunks.push(finalizeChunk(doc, chunks.length, currentSentences));
      currentSentences = [sentence];
      currentVectors = [vector];
      currentTokens = sentenceTokens;
    } else {
      currentSentences.push(sentence);
      currentVectors.push(vector);
      currentTokens += sentenceTokens;
    }
  }
  if (currentSentences.length > 0) {
    chunks.push(finalizeChunk(doc, chunks.length, currentSentences));
  }

  return chunks;
}

function fixedWindowChunk(doc: SourceDocument, sentences: string[], options: ChunkerOptions): Chunk[] {
  const chunks: Chunk[] = [];
  let current: string[] = [];
  let tokens = 0;
  for (const sentence of sentences) {
    const t = estimateTokens(sentence);
    if (tokens + t > options.maxTokens && current.length > 0) {
      chunks.push(finalizeChunk(doc, chunks.length, current));
      current = [];
      tokens = 0;
    }
    current.push(sentence);
    tokens += t;
  }
  if (current.length > 0) chunks.push(finalizeChunk(doc, chunks.length, current));
  return chunks;
}

function finalizeChunk(doc: SourceDocument, index: number, sentences: string[]): Chunk {
  const text = sentences.join(" ");
  return makeChunk(doc, index, text, doc.text);
}

function makeChunk(doc: SourceDocument, index: number, text: string, fullText: string): Chunk {
  const startOffset = fullText.indexOf(text.slice(0, Math.min(40, text.length)));
  return {
    id: randomUUID(),
    docId: doc.id,
    docTitle: doc.title,
    chunkIndex: index,
    text,
    startOffset: startOffset >= 0 ? startOffset : 0,
    endOffset: (startOffset >= 0 ? startOffset : 0) + text.length,
    metadata: doc.metadata,
  };
}
