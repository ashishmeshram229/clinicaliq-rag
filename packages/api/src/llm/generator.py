from __future__ import annotations
from typing import AsyncGenerator
import anthropic
from ..types import Citation, LLMConfig

SYSTEM_PROMPT = """\
You are ClinicalIQ, a medical literature assistant. Answer questions \
using only the provided source excerpts. Cite sources inline as [1], [2], etc. \
Be concise, accurate, and do not speculate beyond the evidence. \
If the sources do not contain enough information to answer the question, say so.\
"""


def _build_context(citations: list[Citation]) -> str:
    lines = []
    for i, c in enumerate(citations, 1):
        journal = c.metadata.get("journal", "")
        year = c.metadata.get("year", "")
        meta = f"{journal}, {year}".strip(", ")
        label = f"**{c.doc_title}**" + (f" ({meta})" if meta else "")
        lines.append(f"[{i}] {label}\n{c.snippet}")
    return "\n\n".join(lines)


async def generate_answer(
    query: str,
    citations: list[Citation],
    config: LLMConfig,
) -> AsyncGenerator[str, None]:
    if not config.api_key:
        return
    client = anthropic.AsyncAnthropic(api_key=config.api_key)
    context = _build_context(citations)
    user_msg = f"Sources:\n\n{context}\n\nQuestion: {query}"

    async with client.messages.stream(
        model=config.model,
        max_tokens=config.max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    ) as stream:
        async for text in stream.text_stream:
            yield text
