from __future__ import annotations

from pathlib import Path

from config import settings


def transcribe_audio(audio_path: str | Path) -> str:
    if not settings.enable_local_stt:
        raise RuntimeError(
            "Local STT is disabled. Set ENABLE_LOCAL_STT=true in .env."
        )

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Install optional STT dependency: pip install faster-whisper"
        ) from exc

    model = WhisperModel(settings.whisper_model, device="auto", compute_type="int8")
    segments, _info = model.transcribe(str(audio_path), vad_filter=True)
    transcript = " ".join(segment.text.strip() for segment in segments).strip()

    if not transcript:
        raise RuntimeError("No speech was detected in the audio.")
    return transcript
