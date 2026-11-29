"""Voice-specific evaluation harness.

Measures three things per turn:
  - claim-level faithfulness (0.0 - 1.0)
  - false-confidence on unanswerable queries (None when chunks are non-empty)
  - grounding decay across multi-turn probes (helper below)

Runs asynchronously after the turn so it never touches the latency-critical path.
"""
import json
import time
from pathlib import Path

from langchain_openai import ChatOpenAI

_judge = ChatOpenAI(model="gpt-4o-mini", temperature=0)


async def claim_faithfulness(response: str, chunks):
    if not chunks:
        return 0.0 if response.strip() else 1.0
    context = "\n\n".join(c["content"] for c in chunks)
    prompt = (
        "Rate how well the ANSWER is supported by the CONTEXT on a scale of 0.0 to 1.0.\n"
        "Decompose the answer into atomic claims; score the fraction supported by context.\n"
        "Return ONLY a float.\n\n"
        f"CONTEXT:\n{context}\n\nANSWER:\n{response}"
    )
    try:
        result = await _judge.ainvoke(prompt)
        return max(0.0, min(1.0, float(result.content.strip())))
    except Exception:
        return 0.0


async def evaluate_turn(query, response, chunks, turn_index, history):
    faith = await claim_faithfulness(response, chunks)
    false_confidence = None
    if not chunks:
        false_confidence = (
            1.0 if response.strip() and "[no_answer]" not in response.lower() else 0.0
        )
    record = {
        "turn": turn_index,
        "query": query,
        "response": response,
        "n_chunks": len(chunks),
        "faithfulness": faith,
        "false_confidence": false_confidence,
        "timestamp": time.time(),
    }
    _append(record)
    return record


def grounding_decay(turn1_score, turn5_score):
    if turn1_score is None or turn5_score is None:
        return 0.0
    return max(0.0, (turn1_score - turn5_score) / max(turn1_score, 1e-9))


def _append(record, path="eval/turns.jsonl"):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(record) + "\n")
