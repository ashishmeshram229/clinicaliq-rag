import type { EmbeddingProvider } from "../types/index.js";

/**
 * Local, open-source embedding provider using transformers.js running
 * Xenova/all-MiniLM-L6-v2 (a distilled sentence-transformers model, 384-dim,
 * ONNX runtime, CPU-friendly). No API key, no external inference service —
 * the model weights are downloaded once from the Hugging Face Hub on first
 * use and cached locally (see HF_HOME / TRANSFORMERS_CACHE).
 */
export class TransformerEmbeddingProvider implements EmbeddingProvider {
  readonly name = "transformer:Xenova/all-MiniLM-L6-v2";
  readonly dimension = 384;

  private pipelinePromise: Promise<any> | null = null;

  private async getPipeline() {
    if (!this.pipelinePromise) {
      this.pipelinePromise = (async () => {
        const { pipeline } = await import("@xenova/transformers");
        return pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
      })();
    }
    return this.pipelinePromise;
  }

  async embed(texts: string[]): Promise<number[][]> {
    if (texts.length === 0) return [];
    const extractor = await this.getPipeline();
    const results: number[][] = [];
    for (const text of texts) {
      const output = await extractor(text, { pooling: "mean", normalize: true });
      results.push(Array.from(output.data as Float32Array));
    }
    return results;
  }
}
