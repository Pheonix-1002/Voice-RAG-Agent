"""Streaming TTS via Cartesia.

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
