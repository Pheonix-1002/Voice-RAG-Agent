from __future__ import annotations

from generation.llm import generate_answer
from retrieval.search import search_documents
from config import settings


def answer_question(question: str) -> dict:
    matches = search_documents(question, limit=settings.top_k)
    if not matches:
        return {
            "answer": (
                "I could not find relevant passages. Upload and index "
                "documents first, or try a more specific question."
            ),
            "sources": [],
        }

    context_parts = []
    sources = []
    used_chars = 0

    for item in matches:
        text = item["text"]
        block = (
            f"[Source: {item['source']}, page {item['page']}]\n{text}"
        )
        if used_chars + len(block) > settings.max_context_chars:
            break
        context_parts.append(block)
        sources.append(item)
        used_chars += len(block)

    context = "\n\n---\n\n".join(context_parts)
    answer = generate_answer(question, context)
    return {"answer": answer, "sources": sources}
