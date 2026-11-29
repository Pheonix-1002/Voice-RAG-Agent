
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def get_setting(name: str, default: str = "") -> str:
    """Read a setting from environment variables or Streamlit Secrets."""

    value = os.getenv(name)

    if value is not None:
        return value

    try:
        import streamlit as st

        value = st.secrets.get(name, default)
        return str(value)
    except Exception:
        return default


@dataclass(frozen=True)
class Settings:
    # Gemini API
    gemini_api_key: str = get_setting("GEMINI_API_KEY")

    # LLM
    llm_model: str = get_setting(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite",
    )

    # Gemini Text-to-Speech
    gemini_tts_model: str = get_setting(
        "GEMINI_TTS_MODEL",
        "gemini-3.8-flash-lite-tts",
    )

    gemini_tts_voice: str = get_setting(
        "GEMINI_TTS_VOICE",
        "Kore",
    )

    # Embeddings
    embedding_model: str = get_setting(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )

    # Qdrant
    qdrant_path: str = get_setting(
        "QDRANT_PATH",
        "./qdrant_storage",
    )

    collection_name: str = get_setting(
        "COLLECTION_NAME",
        "voice_rag_documents",
    )

    # RAG configuration
    chunk_size: int = int(get_setting("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(get_setting("CHUNK_OVERLAP", "150"))
    top_k: int = int(get_setting("TOP_K", "5"))
    max_context_chars: int = int(
        get_setting("MAX_CONTEXT_CHARS", "14000")
    )

    # LLM generation
    temperature: float = float(get_setting("TEMPERATURE", "0.2"))
    max_tokens: int = int(get_setting("MAX_TOKENS", "900"))

    # Optional local speech recognition
    enable_local_stt: bool = (
        get_setting("ENABLE_LOCAL_STT", "false").lower() == "true"
    )

    whisper_model: str = get_setting("WHISPER_MODEL", "small")


settings = Settings()


def require_gemini_key() -> str:
    """Return the shared Gemini API key for LLM and TTS."""

    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. "
            "Add it to your local .env file or Streamlit Secrets."
        )

    return settings.gemini_api_key
