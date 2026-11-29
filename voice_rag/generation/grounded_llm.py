"""Grounded generation with claim-level citation markers."""
import re

from langchain_openai import ChatOpenAI

_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, streaming=True)

PROMPT = """You are a concise voice agent.
Answer using ONLY the retrieved context below.

Rules:
- Answer in 1-2 short sentences suitable for spoken delivery.
- After every factual claim, append a citation marker like [chunk_id].
- If the context does not contain the answer, say so plainly with [no_answer].
- Never invent facts beyond the retrieved context.

Retrieved context:
{context}

User question: {query}

Spoken answer with citations:"""

CITATION = re.compile(r"\[([\w_\-]+)\]")


async def grounded_generate(query, chunks):
    """Yield response tokens."""
    context = "\n\n".join(
        f"[{c['id']}] ({c['type']}, p.{c.get('page', '?')})\n{c['content']}"
        for c in chunks
    ) or "[no context retrieved]"
    prompt = PROMPT.format(context=context, query=query)
    async for chunk in _llm.astream(prompt):
        if chunk.content:
            yield chunk.content


def strip_citations(text: str) -> str:
    return CITATION.sub("", text).strip()
