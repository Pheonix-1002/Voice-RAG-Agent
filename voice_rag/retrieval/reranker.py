"""Cross-encoder reranking to top-N."""
from sentence_transformers import CrossEncoder

_reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")


def rerank(query, candidates, top_n: int = 3):
    if not candidates:
        return []
    pairs = [(query, c["content"]) for c in candidates]
    scores = _reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [c for c, _ in ranked[:top_n]]
