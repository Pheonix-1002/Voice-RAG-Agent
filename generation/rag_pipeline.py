
from __future__ import annotations

from generation.llm import generate_answer
from retrieval.search import search_documents
from config import settings


def answer_question(
    question: str,
    history: list[dict] | None = None,
    selected_documents: list[str] | None = None,
) -> dict:

    matches = []

    # Search PDFs only when the user explicitly selects documents.
    if selected_documents:
        matches = search_documents(
            query=question,
            limit=settings.top_k,
            selected_documents=selected_documents,
        )

    context_parts = []
    sources = []
    used_chars = 0

    for item in matches:
        block = (
            f"[Source: {item['source']}, page {item['page']}]\n"
            f"{item['text']}"
        )

        if used_chars + len(block) > settings.max_context_chars:
            break

        context_parts.append(block)
        sources.append(item)
        used_chars += len(block)

    context = "\n\n---\n\n".join(context_parts)

    answer = generate_answer(
        question=question,
        context=context,
        history=history,
    )

    return {
        "answer": answer,
        "sources": sources,
    }
