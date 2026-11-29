
from __future__ import annotations

from retrieval.embeddings import embed_texts
from retrieval.vector_store import query_chunks


def search_documents(
    query: str,
    limit: int = 5,
    selected_documents: list[str] | None = None,
) -> list[dict]:

    vector = embed_texts([query])[0]

    return query_chunks(
        vector,
        limit=limit,
        selected_documents=selected_documents,
    )
