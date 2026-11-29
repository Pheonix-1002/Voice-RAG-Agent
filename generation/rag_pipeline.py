
from __future__ import annotations

from generation.llm import generate_answer
from retrieval.search import search_documents
from config import settings


def answer_question(
    question: str,
    history: list[dict] | None = None,
) -> dict:

    # Search for relevant document passages.
    matches = search_documents(
        question,
        limit=settings.top_k,
    )

    context_parts = []
    sources = []
    used_chars = 0

    for item in matches:
        text = item["text"]

        block = (
            f"[Source: {item['source']}, page {item['page']}]\n"
            f"{text}"
        )

        if used_chars + len(block) > settings.max_context_chars:
            break

        context_parts.append(block)
        sources.append(item)
        used_chars += len(block)

    context = "\n\n---\n\n".join(context_parts)

    # Generate a response even when no documents are available.
    answer = generate_answer(
        question=question,
        context=context,
        history=history,
    )

    return {
        "answer": answer,
        "sources": sources,
    }
