import type { Chunk, RerankProvider } from "../types/index.js";

/**
 * Cross-encoder reranker using transformers.js running
 * Xenova/ms-marco-MiniLM-L-6-v2, a distilled MS MARCO cross-encoder trained
 * specifically for query-passage relevance scoring. Unlike the bi-encoder
 * used for retrieval (which embeds query and passage independently), a
 * cross-encoder attends over the query and passage jointly, which is slower
 * per-pair but substantially more accurate at judging relevance. This is
 * the single highest-leverage stage for precision: it re-scores the ~20
 * fused candidates and promotes the ones that actually answer the query,
 * demoting lexically-similar-but-irrelevant matches that slipped through
 * BM25/dense retrieval.
 */
export class TransformerReranker implements RerankProvider {
  readonly name = "transformer:Xenova/ms-marco-MiniLM-L-6-v2";

  private pipelinePromise: Promise<any> | null = null;

  private async getPipeline() {
    if (!this.pipelinePromise) {
      this.pipelinePromise = (async () => {
        const { AutoTokenizer, AutoModelForSequenceClassification } = await import(
          "@xenova/transformers"
        );
        const modelId = "Xenova/ms-marco-MiniLM-L-6-v2";
        const tokenizer = await AutoTokenizer.from_pretrained(modelId);
        const model = await AutoModelForSequenceClassification.from_pretrained(modelId);
        return { tokenizer, model };
      })();
    }
    return this.pipelinePromise;
  }

  async rerank(query: string, candidates: Chunk[]): Promise<{ chunk: Chunk; score: number }[]> {
    if (candidates.length === 0) return [];
    const { tokenizer, model } = await this.getPipeline();

    const scored: { chunk: Chunk; score: number }[] = [];
    for (const chunk of candidates) {
      const inputs = await tokenizer(query, {
        text_pair: chunk.text,
        padding: true,
        truncation: true,
      });
      const output = await model(inputs);
      // ms-marco-MiniLM cross-encoders emit a single relevance logit.
      const logit = output.logits.data[0] as number;
      scored.push({ chunk, score: logit });
    }

    scored.sort((a, b) => b.score - a.score);
    return scored;
  }
}
