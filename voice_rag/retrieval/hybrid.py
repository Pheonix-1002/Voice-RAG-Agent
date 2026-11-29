"""Hybrid dense + sparse retrieval with RRF fusion via Qdrant Query API."""
from qdrant_client.models import (
    PrefetchQuery, SparseVector, FusionQuery, Fusion,
)
from ingestion.indexer import aclient, _dense, _sparse, COLLECTION


async def hybrid_search(query: str, top_k: int = 10):
    """Return fused top-k payloads for the query."""
    dense_vec = _dense.encode(query, normalize_embeddings=True).tolist()
    sp = list(_sparse.embed([query]))[0]

    prefetch = [
        PrefetchQuery(
            query=SparseVector(
                indices=sp.indices.tolist(),
                values=sp.values.tolist(),
            ),
            using="sparse",
            limit=top_k * 2,
        ),
        PrefetchQuery(query=dense_vec, using="dense", limit=top_k * 2),
    ]

    res = await aclient.query_points(
        collection_name=COLLECTION,
        prefetch=prefetch,
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )
    return [p.payload for p in res.points]
