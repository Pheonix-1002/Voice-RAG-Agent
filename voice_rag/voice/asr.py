"""Streaming ASR via Deepgram with partial-triggered retrieval.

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
