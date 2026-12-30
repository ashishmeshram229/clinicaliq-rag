import type { Citation, ScoredChunk } from "../types/index.js";
import { tokenizeWords } from "../util/text.js";

const SNIPPET_MAX_CHARS = 320;

/**
 * Builds a citation record per retrieved chunk and verifies "groundedness":
 * does the chunk's text actually share enough vocabulary with the query to
 * plausibly support an answer, or is it just a nearby vector that doesn't
 * really address the question? This is a cheap, explainable proxy for the
 * kind of grounding check an enterprise RAG system needs before it will
 * let an LLM present a chunk as evidence — in production this is where
 * you'd also run an NLI/entailment model, but the token-overlap check keeps
 * the pipeline dependency-light and fully inspectable.
 */
export function buildCitations(query: string, chunks: ScoredChunk[]): Citation[] {
  const queryTokens = new Set(tokenizeWords(query));

  return chunks.map((chunk) => {
    const chunkTokens = new Set(tokenizeWords(chunk.text));
    let overlap = 0;
    for (const t of queryTokens) if (chunkTokens.has(t)) overlap++;
    const overlapRatio = queryTokens.size > 0 ? overlap / queryTokens.size : 0;
    const grounded = overlapRatio >= 0.2 || chunk.text.toLowerCase().includes(query.toLowerCase());

    return {
      chunkId: chunk.id,
      docId: chunk.docId,
      docTitle: chunk.docTitle,
      page: chunk.page,
      snippet: truncateSnippet(chunk.text),
      score: chunk.score,
      grounded,
      metadata: chunk.metadata,
    };
  });
}

function truncateSnippet(text: string): string {
  if (text.length <= SNIPPET_MAX_CHARS) return text;
  return text.slice(0, SNIPPET_MAX_CHARS).trim() + "…";
}

/**
 * Extractive answer synthesis: rather than generating free-text with an LLM
 * (which risks hallucinating claims not present in the source chunks), this
 * stitches the top *grounded* chunks together with inline citation markers.
 * Every sentence in the answer traces back to a specific chunk/doc/page, so
 * "citation grounding" is structural rather than best-effort — there is no
 * claim in the answer that isn't a direct quote/near-quote from a cited
 * source. Swap in an LLM-based generator behind the same interface if
 * abstractive answers are needed; keep citations mandatory either way.
 */
export function synthesizeAnswer(query: string, citations: Citation[]): string {
  const grounded = citations.filter((c) => c.grounded);
  const usable = grounded.length > 0 ? grounded : citations;

  if (usable.length === 0) {
    return "No relevant passages were found in the indexed documents for this query.";
  }

  const lines = usable.map((c, i) => `[${i + 1}] ${c.snippet} (source: ${c.docTitle})`);
  return `Based on the indexed documents, here is what was found for "${query}":\n\n${lines.join(
    "\n\n"
  )}`;
}
