import Anthropic from "@anthropic-ai/sdk";
import type { Citation } from "../types/index.js";
import type { LLMConfig } from "../config/index.js";

const SYSTEM_PROMPT = `You are ClinicalIQ, an evidence-based medical research assistant. Your role is to synthesize information from peer-reviewed medical literature to answer clinical questions accurately and clearly.

Core guidelines:
- Answer based ONLY on the provided source passages — do not introduce external knowledge
- Use inline citations: [1], [2], etc., immediately after each claim
- Use precise medical terminology while remaining accessible
- Distinguish between strong, moderate, and preliminary evidence
- Note if findings are conflicting, limited, or require clinical judgment
- Never recommend specific treatments without noting to consult a healthcare provider

Response format:
- Start with a direct, 1-2 sentence answer
- Follow with supporting evidence organized logically
- For complex topics, use headers (## Section Name)
- End with: "**Evidence summary:** [quality] evidence from [N] source(s)"`;

export async function* generateAnswer(
  query: string,
  citations: Citation[],
  config: LLMConfig
): AsyncGenerator<string> {
  const client = new Anthropic({ apiKey: config.apiKey });

  const context = citations
    .map((c, i) => {
      const meta = c.metadata as Record<string, unknown> | undefined;
      const journal = meta?.journal ? ` (${meta.journal}, ${meta.year})` : "";
      return `[${i + 1}] **${c.docTitle}**${journal}\n${c.snippet}`;
    })
    .join("\n\n---\n\n");

  const stream = client.messages.stream({
    model: config.model,
    max_tokens: config.maxTokens,
    system: [
      {
        type: "text" as const,
        text: SYSTEM_PROMPT,
        cache_control: { type: "ephemeral" as const },
      },
    ],
    messages: [
      {
        role: "user",
        content: `Sources from medical literature:\n\n${context}\n\n---\n\nQuestion: ${query}\n\nProvide a comprehensive, evidence-based answer with inline citations.`,
      },
    ],
  });

  for await (const chunk of stream) {
    if (
      chunk.type === "content_block_delta" &&
      chunk.delta.type === "text_delta"
    ) {
      yield chunk.delta.text;
    }
  }
}
