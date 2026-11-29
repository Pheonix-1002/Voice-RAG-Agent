
from __future__ import annotations

from google import genai
from google.genai import types

from config import require_gemini_key, settings


def transcribe_audio_bytes(
    audio_bytes: bytes,
    mime_type: str = "audio/wav",
) -> str:
    """Transcribe microphone audio using Gemini."""

    if not audio_bytes:
        raise ValueError("No audio was received.")

    client = genai.Client(
        api_key=require_gemini_key()
    )

    response = client.models.generate_content(
        model=settings.llm_model,
        contents=[
            "Transcribe the spoken audio accurately. "
            "Return only the transcription, without explanations.",
            types.Part.from_bytes(
                data=audio_bytes,
                mime_type=mime_type,
            ),
        ],
    )

    transcript = response.text

    if not transcript or not transcript.strip():
        raise RuntimeError(
            "Gemini could not detect any speech."
        )

    return transcript.strip()
