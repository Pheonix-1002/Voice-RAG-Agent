from __future__ import annotations

from generation.llm import generate_answer, generate_answer_stream
from retrieval.search import search_documents
from config import settings


def _retrieve_context(
    question: str,
    selected_documents: list[str] | None = None,
) -> tuple[str, list[dict]]:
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
            f"[Source: {item['source']}, page {item['page']}]\\n"
            f"{item['text']}"
        )

        if used_chars + len(block) > settings.max_context_chars:
            break

        context_parts.append(block)
        sources.append(item)
        used_chars += len(block)

    return "\\n\\n---\\n\\n".join(context_parts), sources


def answer_question(
    question: str,
    history: list[dict] | None = None,
    selected_documents: list[str] | None = None,
) -> dict:
    """Non-streaming version retained for compatibility."""
    context, sources = _retrieve_context(question, selected_documents)

    answer = generate_answer(
        question=question,
        context=context,
        history=history,
    )

    return {"answer": answer, "sources": sources}


def answer_question_stream(
    question: str,
    history: list[dict] | None = None,
    selected_documents: list[str] | None = None,
) -> dict:
    """Return a Gemini text stream and the PDF sources used for context."""
    context, sources = _retrieve_context(question, selected_documents)

    answer_stream = generate_answer_stream(
        question=question,
        context=context,
        history=history,
    )

    return {"answer_stream": answer_stream, "sources": sources}
