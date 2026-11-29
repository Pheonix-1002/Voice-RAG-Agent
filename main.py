
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from config import settings
from generation.rag_pipeline import answer_question
from ingestion.pdf_loader import extract_pdf_pages
from retrieval.indexer import index_documents
from voice.gemini_tts import generate_speech
from voice.stt import transcribe_audio


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Voice RAG Agent",
    page_icon="🎙️",
    layout="wide",
)

st.title("🎙️ Voice RAG Agent")

st.caption(
    "Ask questions about your documents. Answers are grounded in "
    "retrieved PDF passages and can be spoken aloud."
)


# --------------------------------------------------
# Session state initialization
# --------------------------------------------------

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

if "last_answer" not in st.session_state:
    st.session_state.last_answer = ""

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

if "transcribed_question" not in st.session_state:
    st.session_state.transcribed_question = ""


# --------------------------------------------------
# Sidebar: Configuration and document indexing
# --------------------------------------------------

with st.sidebar:

    st.header("Configuration")

    st.write(f"Chat model: `{settings.llm_model}`")
    st.write(f"TTS model: `{settings.gemini_tts_model}`")
    st.write(f"TTS voice: `{settings.gemini_tts_voice}`")
    st.write(f"Embedding model: `{settings.embedding_model}`")

    st.divider()

    st.subheader("Knowledge base")

    uploaded_pdfs = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button(
        "Index documents",
        type="primary",
        use_container_width=True,
    ):

        if not uploaded_pdfs:
            st.warning("Upload at least one PDF first.")

        else:

            all_chunks = []

            upload_dir = Path("data/uploads")
            upload_dir.mkdir(parents=True, exist_ok=True)

            with st.spinner(
                "Extracting and indexing PDF content..."
            ):

                for uploaded in uploaded_pdfs:

                    safe_name = Path(uploaded.name).name
                    saved_path = upload_dir / safe_name

                    saved_path.write_bytes(
                        uploaded.getvalue()
                    )

                    pages = extract_pdf_pages(saved_path)

                    all_chunks.extend(
                        {
                            "text": page["text"],
                            "source": safe_name,
                            "page": page["page"],
                        }
                        for page in pages
                        if page["text"].strip()
                    )

                if all_chunks:

                    count = index_documents(all_chunks)

                    st.session_state.indexed_files = [
                        item.name for item in uploaded_pdfs
                    ]

                    st.success(
                        f"Indexed {count} text chunks."
                    )

                else:

                    st.warning(
                        "No extractable text was found in these PDFs."
                    )

    if st.session_state.indexed_files:

        st.caption("Indexed in this session:")

        for name in st.session_state.indexed_files:
            st.write(f"• {name}")


# --------------------------------------------------
# Main area: Ask questions
# --------------------------------------------------

st.subheader("Ask your documents")

question = st.text_area(
    "Your question",
    placeholder="Ask something about the uploaded documents...",
    height=100,
)


# --------------------------------------------------
# Voice input: Speech to text
# --------------------------------------------------

audio_input = st.file_uploader(
    "Or upload a voice question (optional)",
    type=["wav", "mp3", "m4a", "webm"],
    key="question_audio",
)

if audio_input is not None:

    if not settings.enable_local_stt:

        st.info(
            "Local speech recognition is disabled. Set "
            "`ENABLE_LOCAL_STT=true` in `.env` and install faster-whisper."
        )

    elif st.button("Transcribe voice question"):

        suffix = Path(audio_input.name).suffix or ".wav"

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as tmp:

            tmp.write(audio_input.getvalue())
            audio_path = tmp.name

        try:

            with st.spinner("Transcribing audio locally..."):

                transcribed_text = transcribe_audio(
                    audio_path
                )

            st.session_state.transcribed_question = (
                transcribed_text
            )

            st.success("Transcription complete.")
            st.write(transcribed_text)

        except Exception as exc:

            st.error(
                f"Transcription failed: {exc}"
            )

        finally:

            Path(audio_path).unlink(missing_ok=True)


# --------------------------------------------------
# Generate RAG answer
# --------------------------------------------------

if st.button("Get answer", type="primary"):

    effective_question = (
        question.strip()
        or st.session_state.transcribed_question.strip()
    )

    if not effective_question:

        st.warning(
            "Enter or transcribe a question first."
        )

    else:

        try:

            with st.spinner(
                "Searching documents and generating an answer..."
            ):

                result = answer_question(
                    effective_question
                )

            st.session_state.last_answer = result["answer"]
            st.session_state.last_sources = result["sources"]

        except Exception as exc:

            st.error(
                f"Could not generate an answer: {exc}"
            )


# --------------------------------------------------
# Display answer and retrieved sources
# --------------------------------------------------

if st.session_state.last_answer:

    st.markdown("### Answer")

    st.write(
        st.session_state.last_answer
    )

    sources = st.session_state.last_sources

    if sources:

        with st.expander("Retrieved sources"):

            for source in sources:

                st.markdown(
                    f"- **{source['source']}**, "
                    f"page {source['page']}: "
                    f"{source['text'][:500]}"
                )


    # --------------------------------------------------
    # Text to speech: Gemini TTS
    # --------------------------------------------------

    st.divider()

    st.subheader("Listen to the answer")

    col1, col2 = st.columns([1, 3])

    with col1:

        speak = st.button(
            "🔊 Read answer aloud",
            use_container_width=True,
        )

    if speak:

        try:

            with st.spinner(
                "Generating speech with Gemini..."
            ):

                audio_bytes = generate_speech(
                    st.session_state.last_answer
                )

            st.success(
                "Speech generated successfully."
            )

            st.audio(
                audio_bytes,
                format="audio/wav",
            )

        except Exception as exc:

            st.error(
                f"Gemini TTS request failed: {exc}"
            )
