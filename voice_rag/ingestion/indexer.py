"""Index chunks into Qdrant with dense + sparse vectors in one collection."""
import os

from qdrant_client import QdrantClient, AsyncQdrantClient
from qdrant_client.models import (
    VectorParams, SparseVectorParams, Distance,
    PointStruct, SparseVector, PayloadSchemaType,
)
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = "voice_docs"

client = QdrantClient(url=QDRANT_URL)
aclient = AsyncQdrantClient(url=QDRANT_URL)

_dense = SentenceTransformer("BAAI/bge-m3")
_sparse = SparseTextEmbedding("Qdrant/bm25")


def ensure_collection():
    names = [c.name for c in client.get_collections().collections]
    if COLLECTION in names:
        return
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            "dense": VectorParams(
                size=_dense.get_sentence_embedding_dimension(),
                distance=Distance.COSINE,
            ),
        },
        sparse_vectors_config={"sparse": SparseVectorParams()},
    )
    client.create_payload_index(COLLECTION, "type", PayloadSchemaType.KEYWORD)


def index_chunks(chunks):
    ensure_collection()
    if not chunks:
        return 0
    points = []
    for c in chunks:
        dense = _dense.encode(c["content"], normalize_embeddings=True).tolist()
        sp = list(_sparse.embed([c["content"]]))[0]
        points.append(PointStruct(
            id=abs(hash(c["id"])) % (10 ** 12),
            vector={
                "dense": dense,
                "sparse": SparseVector(
                    indices=sp.indices.tolist(),
                    values=sp.values.tolist(),
                ),
            },
            payload=c,
        ))
    client.upsert(COLLECTION, points)
    return len(points)
