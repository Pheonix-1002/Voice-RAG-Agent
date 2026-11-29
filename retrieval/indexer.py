
from __future__ import annotations

from ingestion.chunker import chunk_text
from retrieval.embeddings import embed_texts
from retrieval.vector_store import upsert_chunks


def index_documents(pages: list[dict]) -> int:
    chunks: list[dict] = []

    for page in pages:
        for text in chunk_text(page["text"]):
            chunks.append(
                {
                    "text": text,
                    "source": page["source"],
                    "page": page["page"],
                    "file_hash": page.get("file_hash", ""),
                }
            )

    if not chunks:
        return 0

    vectors = embed_texts([chunk["text"] for chunk in chunks])

    return upsert_chunks(chunks, vectors)
