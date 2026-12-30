from __future__ import annotations
import anthropic
from ..types import LLMConfig

EXPAND_PROMPT = """\
Generate exactly 2 alternative search queries for the following medical question \
using different terminology or phrasings. Output only the queries, one per line, \
with no numbering or explanation.\
"""


async def expand_query(query: str, config: LLMConfig) -> list[str]:
    if not config.api_key:
        return [query]
    client = anthropic.AsyncAnthropic(api_key=config.api_key)
    try:
        message = await client.messages.create(
            model=config.expand_model,
            max_tokens=200,
            messages=[{"role": "user", "content": f"{EXPAND_PROMPT}\n\nQuery: {query}"}],
        )
        raw = message.content[0].text if message.content else ""
        alternatives = [
            line.strip()
            for line in raw.splitlines()
            if line.strip() and len(line.strip()) > 5
        ][:2]
        return [query] + alternatives
    except Exception:
        return [query]
