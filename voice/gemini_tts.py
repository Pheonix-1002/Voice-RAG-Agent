
from __future__ import annotations

import base64

from google import genai

from config import require_gemini_key, settings


def get_client() -> genai.Client:
    return genai.Client(
        api_key=require_gemini_key(),
        http_options={
            "api_version": "v1beta"
        },
    )


def generate_speech(
    text: str,
    voice: str | None = None,
) -> bytes:

    if not text or not text.strip():
        raise ValueError("TTS input text cannot be empty.")

    client = get_client()
    selected_voice = voice or settings.gemini_tts_voice

    interaction = client.interactions.create(
        model=settings.gemini_tts_model,
        input=[
            {
                "type": "user_input",
                "content": [
                    {
                        "type": "text",
                        "text": text.strip(),
                        "annotations": [
                            {
                                "type": "speech_metadata",
                                "style": "Speak naturally and clearly.",
                            }
                        ],
                    }
                ],
            }
        ],
        response_format={
            "type": "audio"
        },
        generation_config={
            "speech_config": [
                {
                    "voice": selected_voice
                }
            ]
        },
    )

    audio_data = interaction.output_audio

    if not audio_data or not audio_data.data:
        raise RuntimeError(
            "Gemini returned no audio data."
        )

    return base64.b64decode(audio_data.data)
