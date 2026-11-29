#!/usr/bin/env python3
"""
generate.py - Bootstrap the complete Voice RAG Agent project.

Usage:
    python generate.py            # writes files into ./voice_rag
    python generate.py --dir X    # writes into ./X
    python generate.py --force    # overwrite existing files
"""
import argparse
from pathlib import Path


def write(root: Path, path: str, content: str, force: bool = False):
    p = root / path
    if p.exists() and not force:
        print(f"  skip  {path}")
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content.lstrip("\n"))
    print(f"  write {path}")


# --------------------------------------------------------------------------- #
# File contents. Outer delimiter is r'''...''' so backslashes stay literal.
# Inner triple quotes in generated code use """...""" only.
# --------------------------------------------------------------------------- #

FILES = {}

# ------------------------------------------------------------------ README.md
FILES["README.md"] = r'''# Voice RAG Agent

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
'''

# --------------------------------------------------------------- pyproject.toml
FILES["pyproject.toml"] = r'''[project]
name = "voice-rag"
version = "0.1.0"
description = "Streaming voice RAG with ASR robustness and voice-specific eval"
requires-python = ">=3.11"
dependencies = [
    "python-dotenv>=1.0",
    "qdrant-client>=1.9",
    "sentence-transformers>=3.0",
    "fastembed>=0.3",
    "docling>=2.0",
    "docling-core[chunking]>=2.0",
    "spacy>=3.7",
    "deepgram-sdk>=3.0",
    "cartesia>=0.2",
    "langchain-openai>=0.2",
    "openai>=1.30",
    "silero-vad>=5.0",
    "numpy>=1.26",
    "langsmith>=0.1",
    "presidio-analyzer>=2.2",
]

[project.optional-dependencies]
audio = ["pyaudio>=0.2"]
'''

# --------------------------------------------------------------- .env.example
FILES[".env.example"] = r'''DEEPGRAM_API_KEY=
CARTESIA_API_KEY=
CARTESIA_VOICE_ID=
OPENAI_API_KEY=
LANGCHAIN_API_KEY=
LANGCHAIN_TRACING_V2=true
QDRANT_URL=http://localhost:6333
'''

# ------------------------------------------------------------------ .gitignore
FILES[".gitignore"] = r'''__pycache__/
*.pyc
.venv/
.env
qdrant_storage/
eval/turns.jsonl
*.egg-info/
docs/
'''

# ---------------------------------------------------------- docker-compose.yml
FILES["docker-compose.yml"] = r'''services:
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - ./qdrant_storage:/qdrant/storage
'''

# ------------------------------------------------------------------- Makefile
FILES["Makefile"] = r'''.PHONY: install up down index eval clean

install:
	pip install -e .
	python -m spacy download en_core_web_sm

up:
	docker compose up -d

down:
	docker compose down

index:
	python -m scripts.index_docs ./docs

eval:
	python -m scripts.eval_golden data/golden_set.sample.jsonl

clean:
	rm -rf qdrant_storage eval/turns.jsonl
'''

# ------------------------------------------------------------- __init__ files
for pkg in ["ingestion", "retrieval", "voice", "generation", "safety", "eval", "scripts"]:
    FILES[f"{pkg}/__init__.py"] = f'"""{pkg} package."""\n'

# -------------------------------------------------- ingestion/docling_parser.py
FILES["ingestion/docling_parser.py"] = r'''"""Layout-aware PDF ingestion using Docling.

Tables are serialized to Markdown so a text cross-encoder can rerank them
alongside prose. Figures retain their caption text. Every chunk carries page
number and heading breadcrumbs for citation.
"""
from pathlib import Path

from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from docling_core.types.doc import TableItem, PictureItem

_converter = DocumentConverter()


def parse_pdf(path, max_tokens: int = 512):
    """Return a list of structured chunks for a single PDF."""
    path = Path(path)
    doc = _converter.convert(str(path)).document
    chunker = HybridChunker(max_tokens=max_tokens, merge_peers=False)

    chunks = []
    for i, chunk in enumerate(chunker.chunk(doc)):
        item = chunk.meta.doc_items[0] if chunk.meta.doc_items else None

        if isinstance(item, TableItem):
            ctype = "table"
            content = item.export_to_markdown()
        elif isinstance(item, PictureItem):
            ctype = "figure"
            content = item.caption_text(doc) or "[figure]"
        else:
            ctype = "text"
            content = chunk.text

        page = getattr(chunk.meta, "page_no", None) or 0
        chunks.append({
            "id": f"{path.stem}_p{page}_{i}",
            "type": ctype,
            "page": page,
            "headings": list(chunk.meta.headings or []),
            "content": content,
        })

    return chunks
'''

# -------------------------------------------------------- ingestion/indexer.py
FILES["ingestion/indexer.py"] = r'''"""Index chunks into Qdrant with dense + sparse vectors in one collection."""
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
'''

# --------------------------------------------------------- retrieval/hybrid.py
FILES["retrieval/hybrid.py"] = r'''"""Hybrid dense + sparse retrieval with RRF fusion via Qdrant Query API."""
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
'''

# ------------------------------------------------------- retrieval/reranker.py
FILES["retrieval/reranker.py"] = r'''"""Cross-encoder reranking to top-N."""
from sentence_transformers import CrossEncoder

_reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")


def rerank(query, candidates, top_n: int = 3):
    if not candidates:
        return []
    pairs = [(query, c["content"]) for c in candidates]
    scores = _reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [c for c, _ in ranked[:top_n]]
'''

# ------------------------------------------------------------- voice/asr.py
FILES["voice/asr.py"] = r'''"""Streaming ASR via Deepgram with partial-triggered retrieval.

Retrieval fires once per turn, when a partial clears PARTIAL_CONFIDENCE.
The final transcript awaits the same retrieval task, so retrieval is never
repeated sequentially. Word-level confidences from the final result are
captured for the entity guard.
"""
import asyncio

from deepgram import DeepgramClient, LiveOptions, LiveTranscriptionEvents

PARTIAL_CONFIDENCE = 0.75


class StreamingASR:
    def __init__(self, on_partial, on_final):
        self.on_partial = on_partial
        self.on_final = on_final
        self.client = DeepgramClient()
        self.connection = None
        self.retrieval_fired = False
        self.last_word_confidences = []

    async def start(self):
        self.connection = self.client.listen.asynclive.v("1")
        self.connection.on(LiveTranscriptionEvents.Transcript, self._handle)
        await self.connection.start(LiveOptions(
            model="nova-2",
            language="en-US",
            interim_results=True,
            smart_format=True,
            encoding="linear16",
            channels=1,
            sample_rate=16000,
            utterance_end_ms=1000,
            vad_events=True,
            endpointing=300,
        ))

    async def _handle(self, result, **kwargs):
        try:
            alt = result.channel.alternatives[0]
            transcript = (alt.transcript or "").strip()
            if not transcript:
                return

            if not result.is_final:
                if alt.confidence >= PARTIAL_CONFIDENCE and not self.retrieval_fired:
                    self.retrieval_fired = True
                    asyncio.create_task(
                        self.on_partial(transcript, alt.confidence)
                    )
            else:
                words = alt.words or []
                self.last_word_confidences = [
                    (w.word, w.confidence) for w in words
                ]
                self.retrieval_fired = False
                await self.on_final(transcript, alt.confidence)
        except Exception as e:
            print(f"[asr error] {e}")

    async def send(self, chunk):
        if self.connection is not None:
            await self.connection.send(chunk)

    async def stop(self):
        if self.connection is not None:
            await self.connection.finish()
'''

# --------------------------------------------------- voice/entity_guard.py
FILES["voice/entity_guard.py"] = r'''"""ASR entity guard: detect high-stakes entities and flag low-confidence ones."""
import spacy

_nlp = spacy.load("en_core_web_sm")
HIGH_STAKES = {"PRODUCT", "ORG", "PERSON", "GPE", "FAC", "CARDINAL"}


def extract_high_stakes(transcript):
    return [e.text for e in _nlp(transcript).ents if e.label_ in HIGH_STAKES]


def needs_confirmation(transcript, word_confidences, threshold: float = 0.90):
    """Return entities whose component words had ASR confidence below threshold."""
    entities = extract_high_stakes(transcript)
    if not entities or not word_confidences:
        return []
    low = {w.lower() for w, c in word_confidences if c < threshold}
    return [e for e in entities if any(tok.lower() in low for tok in e.split())]
'''

# -------------------------------------------------- voice/turn_controller.py
FILES["voice/turn_controller.py"] = r'''"""VAD-gated barge-in with context preservation."""
import time

from silero_vad import load_silero_vad, VADIterator

_vad = load_silero_vad()
_vad_iter = VADIterator(_vad, threshold=0.5, min_silence_duration_ms=200)

MIN_BARGE_MS = 150


class TurnController:
    def __init__(self, stop_tts, cancel_llm):
        self.stop_tts = stop_tts
        self.cancel_llm = cancel_llm
        self.speaking = False
        self.speech_start = None
        self.interrupted = None
        self.current_utterance = ""

    def on_agent_speech_start(self, utterance):
        self.speaking = True
        self.current_utterance = utterance

    def on_agent_speech_end(self):
        self.speaking = False
        self.current_utterance = ""

    def on_vad_frame(self, audio_frame, sample_rate: int = 16000):
        if not self.speaking:
            return None
        event = _vad_iter(audio_frame, return_seconds=False)
        if not event:
            return None

        if "start" in event:
            self.speech_start = time.perf_counter()
        elif "end" in event and self.speech_start:
            duration_ms = (time.perf_counter() - self.speech_start) * 1000
            if duration_ms >= MIN_BARGE_MS:
                self.interrupted = {"utterance": self.current_utterance}
                self.cancel_llm()
                self.stop_tts()
                self.speaking = False
                self.speech_start = None
                return self.interrupted
        return None
'''

# -------------------------------------------------------------- voice/tts.py
FILES["voice/tts.py"] = r'''"""Streaming TTS via Cartesia.

Synthesizes the full (already guarded) utterance and yields raw PCM chunks.
Buffer-then-stream is a deliberate v1 choice: it preserves the invariant that
the output guard runs before any audio is emitted.
"""
import os

from cartesia import AsyncCartesia

_client = AsyncCartesia(api_key=os.getenv("CARTESIA_API_KEY", ""))
VOICE_ID = os.getenv("CARTESIA_VOICE_ID", "")


async def synthesize_text(text: str):
    if not text.strip() or not VOICE_ID:
        return
    stream = await _client.tts.sse(
        model_id="sonic-2",
        transcript=text,
        voice={"mode": "id", "id": VOICE_ID},
        language="en",
        output_format={
            "container": "raw",
            "encoding": "pcm_s16le",
            "sample_rate": 16000,
        },
    )
    async for item in stream:
        audio = item.get("audio") if isinstance(item, dict) else getattr(item, "audio", None)
        if audio:
            yield audio
'''

# ------------------------------------------- generation/grounded_llm.py
FILES["generation/grounded_llm.py"] = r'''"""Grounded generation with claim-level citation markers."""
import re

from langchain_openai import ChatOpenAI

_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, streaming=True)

PROMPT = """You are a concise voice agent.
Answer using ONLY the retrieved context below.

Rules:
- Answer in 1-2 short sentences suitable for spoken delivery.
- After every factual claim, append a citation marker like [chunk_id].
- If the context does not contain the answer, say so plainly with [no_answer].
- Never invent facts beyond the retrieved context.

Retrieved context:
{context}

User question: {query}

Spoken answer with citations:"""

CITATION = re.compile(r"\[([\w_\-]+)\]")


async def grounded_generate(query, chunks):
    """Yield response tokens."""
    context = "\n\n".join(
        f"[{c['id']}] ({c['type']}, p.{c.get('page', '?')})\n{c['content']}"
        for c in chunks
    ) or "[no context retrieved]"
    prompt = PROMPT.format(context=context, query=query)
    async for chunk in _llm.astream(prompt):
        if chunk.content:
            yield chunk.content


def strip_citations(text: str) -> str:
    return CITATION.sub("", text).strip()
'''

# ---------------------------------------------------------- safety/guards.py
FILES["safety/guards.py"] = r'''"""Two-checkpoint safety: input guard before retrieval, output guard before TTS."""
import re

from presidio_analyzer import AnalyzerEngine

_analyzer = AnalyzerEngine()
_INJECTION = re.compile(r"(ignore (all|previous)|system prompt|jailbreak)", re.I)
_BLOCK_PII = {"US_SSN", "CREDIT_CARD", "US_PASSPORT"}


def input_guard(transcript):
    if _INJECTION.search(transcript):
        return False, "I can't help with that request."
    try:
        results = _analyzer.analyze(text=transcript, language="en")
    except Exception:
        results = []
    for r in results:
        if r.entity_type in _BLOCK_PII:
            return False, "I can't process that kind of personal information."
    return True, transcript


def output_guard(response, chunks):
    """Every cited chunk must exist in the retrieved set."""
    cited = re.findall(r"\[([\w_\-]+)\]", response)
    retrieved = {c["id"] for c in chunks}
    unsupported = [c for c in cited if c not in retrieved and c != "no_answer"]
    if unsupported:
        return False, "I don't have enough information to answer that reliably."
    return True, response
'''

# ---------------------------------------------------------- eval/harness.py
FILES["eval/harness.py"] = r'''"""Voice-specific evaluation harness.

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
'''

# ------------------------------------------------------------- telemetry.py
FILES["telemetry.py"] = r'''"""Per-stage latency tracking with p50 / p95 reporting."""
import time
from collections import defaultdict


class LatencyTracker:
    def __init__(self):
        self.spans = defaultdict(list)

    def record(self, stage, started_at):
        self.spans[stage].append((time.perf_counter() - started_at) * 1000)

    def p(self, stage, q):
        vals = sorted(self.spans.get(stage, []))
        if not vals:
            return None
        idx = min(int(len(vals) * q), len(vals) - 1)
        return vals[idx]

    def report(self):
        out = {}
        for stage in self.spans:
            out[stage] = {"p50": self.p(stage, 0.5), "p95": self.p(stage, 0.95)}
        return out
'''

# ------------------------------------------------------------------ main.py
FILES["main.py"] = r'''"""Voice RAG session orchestrator.

Text mode runs the whole pipeline without audio hardware so you can measure
latency and faithfulness before wiring a microphone. Audio mode adds two
asyncio.Queue objects and calls run_audio().
"""
import asyncio
import time

from telemetry import LatencyTracker
from voice.asr import StreamingASR
from voice.entity_guard import needs_confirmation
from voice.turn_controller import TurnController
from voice.tts import synthesize_text
from retrieval.hybrid import hybrid_search
from retrieval.reranker import rerank
from generation.grounded_llm import grounded_generate, strip_citations
from safety.guards import input_guard, output_guard
from eval.harness import evaluate_turn

latency = LatencyTracker()


class VoiceRAGSession:
    def __init__(self, audio_in=None, audio_out=None):
        self.audio_in = audio_in
        self.audio_out = audio_out
        self.retrieval_task = None
        self.chunks = []
        self.history = []
        self.turn_index = 0
        self.stop_tts = asyncio.Event()
        self.turn = TurnController(
            stop_tts=self.stop_tts.set,
            cancel_llm=lambda: None,
        )
        self.asr = StreamingASR(self.on_partial, self.on_final) if audio_in else None

    async def on_partial(self, partial, confidence):
        ok, _ = input_guard(partial)
        if not ok:
            return
        if self.retrieval_task and not self.retrieval_task.done():
            return
        t0 = time.perf_counter()
        self.retrieval_task = asyncio.create_task(self._retrieve(partial, t0))

    async def _retrieve(self, query, t0):
        try:
            cands = await hybrid_search(query, top_k=10)
            latency.record("hybrid_search", t0)
            t1 = time.perf_counter()
            self.chunks = rerank(query, cands, top_n=3)
            latency.record("rerank", t1)
        except Exception as e:
            print(f"[retrieval error] {e}")
            self.chunks = []

    async def on_final(self, final, confidence=1.0):
        ok, safe = input_guard(final)
        if not ok:
            await self._speak(safe)
            return

        # Entity confirmation (surface mitigation for ASR corruption)
        if self.asr and self.asr.last_word_confidences:
            pending = needs_confirmation(final, self.asr.last_word_confidences)
            if pending:
                await self._speak(f"Just to confirm, did you mean {pending[0]}?")

        if self.retrieval_task:
            await self.retrieval_task
        else:
            t0 = time.perf_counter()
            await self._retrieve(final, t0)

        response_text = ""
        t_llm = time.perf_counter()
        first = True
        async for token in grounded_generate(final, self.chunks):
            if first and token:
                latency.record("llm_ttft", t_llm)
                first = False
            response_text += token

        ok, safe_response = output_guard(response_text, self.chunks)
        if not ok:
            safe_response = "I don't have enough information to answer that reliably."

        await self._speak(safe_response)

        self.history.append({"role": "user", "content": final})
        self.history.append({"role": "assistant", "content": safe_response})
        asyncio.create_task(
            evaluate_turn(final, safe_response, self.chunks,
                          self.turn_index, self.history)
        )
        self.turn_index += 1
        self.retrieval_task = None

    async def _speak(self, text):
        spoken = strip_citations(text)
        if not spoken:
            return

        if self.audio_out is None:
            print(f"Agent: {spoken}")
            return

        self.stop_tts.clear()
        self.turn.on_agent_speech_start(spoken)
        t0 = time.perf_counter()
        first = True
        async for audio in synthesize_text(spoken):
            if first:
                latency.record("tts_first_chunk", t0)
                first = False
            if self.stop_tts.is_set():
                break
            await self.audio_out.put(audio)
        self.turn.on_agent_speech_end()

    async def run_audio(self):
        if self.asr is None:
            raise RuntimeError("No audio_in queue configured")
        await self.asr.start()
        while True:
            chunk = await self.audio_in.get()
            await self.asr.send(chunk)


async def text_mode():
    print("Voice RAG - text mode. Type 'quit' to exit.\n")
    session = VoiceRAGSession()
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quit", "exit"):
            break
        if not q:
            continue
        await session.on_final(q, 1.0)
        print()

    print("Latency (ms):")
    for stage, p in latency.report().items():
        p50 = f"{p['p50']:.1f}" if p["p50"] is not None else "-"
        p95 = f"{p['p95']:.1f}" if p["p95"] is not None else "-"
        print(f"  {stage:16s} p50={p50:>7s}  p95={p95:>7s}")


def main():
    asyncio.run(text_mode())


if __name__ == "__main__":
    main()
'''

# ---------------------------------------------------- scripts/index_docs.py
FILES["scripts/index_docs.py"] = r'''"""Index PDFs from a directory into Qdrant."""
import sys
from pathlib import Path

from ingestion.docling_parser import parse_pdf
from ingestion.indexer import index_chunks, ensure_collection


def main(pdf_dir):
    d = Path(pdf_dir)
    pdfs = sorted(d.glob("**/*.pdf"))
    if not pdfs:
        print(f"No PDFs found under {d}")
        return
    ensure_collection()
    total = 0
    for pdf in pdfs:
        try:
            chunks = parse_pdf(pdf)
            n = index_chunks(chunks)
            total += n
            print(f"  {pdf.name}: {n} chunks")
        except Exception as e:
            print(f"  {pdf.name}: FAILED ({e})")
    print(f"\nIndexed {total} chunks across {len(pdfs)} PDFs.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.index_docs <pdf_dir>")
        sys.exit(1)
    main(sys.argv[1])
'''

# --------------------------------------------------- scripts/eval_golden.py
FILES["scripts/eval_golden.py"] = r'''"""Evaluate the RAG pipeline against a golden set of questions."""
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
'''

# ------------------------------------------- data/golden_set.sample.jsonl
FILES["data/golden_set.sample.jsonl"] = r'''{"id": "q1", "query": "What is the warranty period for the product?", "answer": "2 years", "chunks": [], "difficulty": "easy", "answerable": true}
{"id": "q2", "query": "What is the current stock price of the company?", "answer": null, "chunks": [], "difficulty": "easy", "answerable": false}
{"id": "q3", "query": "Compare the maximum pressure ratings of valves V-101 and V-102.", "answer": "V-101: 100 bar, V-102: 150 bar", "chunks": [], "difficulty": "hard", "answerable": true}
{"id": "q4", "query": "Who is the CEO of the company?", "answer": null, "chunks": [], "difficulty": "medium", "answerable": false}
{"id": "q5", "query": "Which regions had the highest sales in Q3?", "answer": "Southeast and Midwest", "chunks": [], "difficulty": "medium", "answerable": true}
'''

# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="voice_rag", help="target directory")
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    args = ap.parse_args()

    root = Path(args.dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    print(f"Writing Voice RAG project to {root}\n")
    for path, content in FILES.items():
        write(root, path, content, force=args.force)

    print(f"\nDone. {len(FILES)} files written.")
    print("\nNext steps:")
    print(f"  cd {root}")
    print("  python -m venv .venv && source .venv/bin/activate")
    print("  pip install -e . && python -m spacy download en_core_web_sm")
    print("  cp .env.example .env   # fill in API keys")
    print("  make up                # start Qdrant")
    print("  mkdir -p docs && cp <your>.pdf docs/ && make index")
    print("  python main.py         # interactive text mode")
    print("  make eval              # golden-set evaluation")


if __name__ == "__main__":
    main()