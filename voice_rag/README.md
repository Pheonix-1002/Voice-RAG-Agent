# Voice RAG Agent

Streaming voice RAG with partial-transcript retrieval, hybrid search +
cross-encoder reranking, claim-level grounded generation, VAD-gated barge-in,
a two-checkpoint safety layer, and a voice-specific evaluation harness.

## Quick start

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -e .
python -m spacy download en_core_web_sm

# 2. Copy env and fill in API keys
cp .env.example .env

# 3. Start Qdrant
make up

# 4. Drop PDFs into ./docs and index
mkdir -p docs && cp /path/to/your.pdf docs/
make index

# 5. Run interactive text mode (no audio hardware needed)
python main.py

# 6. Evaluate against the golden set
make eval
```

## Architecture

```
[mic] -> Deepgram streaming ASR -> partial transcript (conf >= 0.75)
                                        |
                                        v
                             hybrid_search (Qdrant RRF: dense + sparse)
                                        |
                                        v
                             rerank (bge-reranker-v2-m3 -> top 3)
                                        |
                         (runs in parallel with LLM warm-up)
                                        |
      final transcript ---------------> grounded_llm (claim-level citations)
                                        |
                                        v
                                   output_guard
                                        |
                                        v
                              Cartesia streaming TTS
                                        |
                                        v
                                   [speaker]
```

Retrieval fires on the partial transcript while the LLM warms up, so
retrieval latency hides inside LLM time-to-first-token rather than adding to
perceived latency. Target TTFA is 600-800 ms on a warm endpoint.

## What is measured

* **Per-stage latency**: `hybrid_search`, `rerank`, `llm_ttft`, `tts_first_chunk`.
  Reported as p50 / p95 in `telemetry.py`, printed at the end of text mode.
* **Claim-level faithfulness** on every turn via `eval/harness.py`.
* **False-confidence rate** on unanswerable golden-set queries.
* **Grounding decay** across multi-turn probes (see `data/golden_set.sample.jsonl`).

## Files

| Path | Purpose |
|---|---|
| `ingestion/docling_parser.py` | Layout-aware PDF -> chunks (tables -> Markdown, figures -> captions) |
| `ingestion/indexer.py` | Qdrant upsert (dense BGE-M3 + sparse BM25 in one collection) |
| `retrieval/hybrid.py` | Qdrant Query API RRF fusion of dense + sparse prefetch |
| `retrieval/reranker.py` | Cross-encoder rerank to top-3 |
| `voice/asr.py` | Deepgram streaming ASR, partial-triggered retrieval |
| `voice/entity_guard.py` | High-stakes entity detection with word-confidence alignment |
| `voice/turn_controller.py` | Silero VAD + barge-in with context preservation |
| `voice/tts.py` | Cartesia SSE streaming TTS |
| `generation/grounded_llm.py` | 1-2 sentence grounded answers with [chunk_id] markers |
| `safety/guards.py` | Input guard (PII, injection) + output guard (groundedness) |
| `eval/harness.py` | Faithfulness, false-confidence, grounding decay |
| `telemetry.py` | Per-stage p50/p95 latency tracker |
| `main.py` | Session orchestrator (text mode by default) |
| `scripts/index_docs.py` | Batch PDF indexer |
| `scripts/eval_golden.py` | Golden-set evaluator |

## Wiring audio mode

Text mode is sufficient to run the full pipeline end-to-end. To wire live
audio, install `pyaudio`, create two `asyncio.Queue` objects (mic frames in,
speaker frames out), pass them to `VoiceRAGSession(audio_in, audio_out)`, and
call `session.run_audio()`. Deepgram word confidences for the entity guard are
already captured in `StreamingASR.last_word_confidences`.

## Known limitations

* Streaming TTS: `voice/tts.py` synthesizes the full utterance to preserve the
  output-guard-before-speech invariant. Sentence-level streaming with per-sentence
  guards is the next upgrade.
* Entity confirmation: on high-stakes entities with low ASR confidence the agent
  asks for confirmation but does not yet block on the answer. v1 continues with
  the original transcript; production would repair and re-retrieve.
* `claimlens` is optional. When absent, `eval/harness.py` falls back to a GPT-4o-mini
  judge so the project runs without extra deps.
