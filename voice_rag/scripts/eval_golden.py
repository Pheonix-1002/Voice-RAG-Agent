"""Evaluate the RAG pipeline against a golden set of questions."""
import asyncio
import json
import sys
from pathlib import Path

from retrieval.hybrid import hybrid_search
from retrieval.reranker import rerank
from generation.grounded_llm import grounded_generate
from safety.guards import output_guard
from eval.harness import claim_faithfulness


async def run_query(query):
    cands = await hybrid_search(query, top_k=10)
    chunks = rerank(query, cands, top_n=3)
    response = ""
    async for token in grounded_generate(query, chunks):
        response += token
    ok, safe = output_guard(response, chunks)
    if not ok:
        safe = "[no_answer]"
    faith = await claim_faithfulness(safe, chunks)
    return {
        "query": query,
        "response": safe,
        "n_chunks": len(chunks),
        "faithfulness": faith,
        "chunks": [c["id"] for c in chunks],
    }


async def main(path):
    records = [
        json.loads(line)
        for line in Path(path).read_text().splitlines() if line.strip()
    ]
    if not records:
        print("Empty golden set")
        return

    results = []
    for r in records:
        res = await run_query(r["query"])
        res["id"] = r["id"]
        res["answerable"] = r.get("answerable", True)
        res["expected_chunks"] = r.get("chunks", [])
        if res["expected_chunks"]:
            hit = any(c in res["chunks"] for c in res["expected_chunks"])
        else:
            hit = None
        res["chunk_recall"] = hit
        results.append(res)
        print(f"  {r['id']:>4}  faith={res['faithfulness']:.2f}  "
              f"recall={hit}  chunks={res['n_chunks']}")

    answerable = [r for r in results if r["answerable"] and r["expected_chunks"]]
    if answerable:
        recall = sum(1 for r in answerable if r["chunk_recall"]) / len(answerable)
        print(f"\nChunk recall (answerable): {recall:.3f}")

    faith = sum(r["faithfulness"] for r in results) / len(results)
    print(f"Avg faithfulness: {faith:.3f}")

    unanswerable = [r for r in results if not r["answerable"]]
    if unanswerable:
        refused = sum(1 for r in unanswerable if "[no_answer]" in r["response"])
        false_conf = 1 - refused / len(unanswerable)
        print(f"False-confidence on unanswerable: {false_conf:.3f}")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/golden_set.sample.jsonl"
    asyncio.run(main(path))
