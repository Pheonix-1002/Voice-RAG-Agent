from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from qdrant_client import QdrantClient, models

from config import settings
from retrieval.embeddings import embedding_dimension


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    Path(settings.qdrant_path).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=settings.qdrant_path)


def ensure_collection() -> None:
    client = get_qdrant_client()
    name = settings.collection_name
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=embedding_dimension(),
                distance=models.Distance.COSINE,
            ),
        )


def upsert_chunks(
    chunks: list[dict],
    vectors: list[list[float]],
) -> int:
    if len(chunks) != len(vectors):
        raise ValueError("Each chunk must have exactly one embedding.")

    ensure_collection()
    points = []
    for chunk, vector in zip(chunks, vectors):
        points.append(
            models.PointStruct(
                id=str(uuid4()),
                vector=vector,
                payload={
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": int(chunk["page"]),
                },
            )
        )

    if points:
        get_qdrant_client().upsert(
            collection_name=settings.collection_name,
            points=points,
            wait=True,
        )
    return len(points)


def query_chunks(vector: list[float], limit: int) -> list[dict]:
    ensure_collection()
    response = get_qdrant_client().query_points(
        collection_name=settings.collection_name,
        query=vector,
        limit=limit,
        with_payload=True,
    )
    results = []
    for point in response.points:
        payload = point.payload or {}
        results.append(
            {
                "text": payload.get("text", ""),
                "source": payload.get("source", "unknown"),
                "page": payload.get("page", 0),
                "score": point.score,
            }
        )
    return results
