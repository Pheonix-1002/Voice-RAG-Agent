"""Voice RAG session orchestrator.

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
