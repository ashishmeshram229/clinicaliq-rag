import Anthropic from "@anthropic-ai/sdk";
import type { LLMConfig } from "../config/index.js";

/**
 * Multi-query expansion: generates 2 alternative search queries using different
 * medical terminology. Improves recall by finding relevant passages that don't
 * lexically match the original query but cover the same clinical concept.
 * Uses the cheaper/faster Haiku model — expansion latency should be < 500ms.
 */
export async function expandQuery(
  query: string,
  config: LLMConfig
): Promise<string[]> {
  const client = new Anthropic({ apiKey: config.apiKey });

  const response = await client.messages.create({
    model: config.expandModel,
    max_tokens: 200,
    messages: [
      {
        role: "user",
        content: `You are helping retrieve medical literature. Generate exactly 2 alternative search queries for the question below using different clinical terminology or phrasing. Each query should approach the topic from a slightly different angle to improve recall.

Output only the 2 queries, one per line, no numbering, no explanations.

Question: ${query}`,
      },
    ],
  });

  const text =
    response.content[0].type === "text" ? response.content[0].text : "";
  const expanded = text
    .split("\n")
    .map((q) => q.trim())
    .filter((q) => q.length > 10)
    .slice(0, 2);

  return [query, ...expanded];
}
