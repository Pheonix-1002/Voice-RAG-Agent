import os
import requests
from dotenv import load_dotenv

load_dotenv()

TTS_URL = os.getenv("DHVAANI_TTS_URL", "").rstrip("/")
TTS_API_KEY = os.getenv("DHVAANI_API_KEY", "")


def generate_speech(text: str) -> bytes:
    if not TTS_URL:
        raise RuntimeError("DhVaani URL is not configured.")

    response = requests.post(
        f"{TTS_URL}/tts",
        json={"text": text},
        headers={"X-API-Key": TTS_API_KEY},
        timeout=180
    )

    response.raise_for_status()
    return response.content