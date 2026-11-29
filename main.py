
from __future__ import annotations
from pathlib import Path

import hashlib
import streamlit as st

from config import settings
from generation.rag_pipeline import answer_question
from ingestion.pdf_loader import extract_pdf_pages
from retrieval.indexer import index_documents
from retrieval.vector_store import delete_document, document_exists
from voice.gemini_tts import generate_speech
from voice.stt import transcribe_audio


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Voice RAG Agent",
    page_icon="🎙️",
    layout="centered",
)

st.title("🎙️ Voice RAG Agent")

st.caption(
    "Your conversational AI assistant. Ask questions by typing "
    "or speaking, chat with your PDFs, and listen to responses."
)


# --------------------------------------------------
# Session state
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

if "selected_documents" not in st.session_state:
    st.session_state.selected_documents = []


# --------------------------------------------------
# Sidebar: Knowledge base management
# --------------------------------------------------

with st.sidebar:

    st.header("Knowledge Base")

    st.caption(
        "Upload PDFs to build your knowledge base. "
        "You can also chat without selecting any documents."
    )

    uploaded_pdfs = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_upload",
    )

    if st.button(
        "Index documents",
        type="primary",
        use_container_width=True,
    ):

        if not uploaded_pdfs:
            st.warning("Please upload at least one PDF.")

        else:

            all_chunks = []
            upload_dir = Path("data/uploads")
            upload_dir.mkdir(parents=True, exist_ok=True)

           
            try:

                with st.spinner("Processing PDF documents..."):

                    duplicate_files = []
                    new_files = []
                    all_chunks = []

                    for uploaded in uploaded_pdfs:

                        safe_name = Path(uploaded.name).name
                        file_bytes = uploaded.getvalue()

                        # Calculate SHA-256 hash.
                        file_hash = hashlib.sha256(file_bytes).hexdigest()

                        # Skip already indexed documents.
                        if document_exists(file_hash):
                            duplicate_files.append(safe_name)
                            continue

                        saved_path = upload_dir / safe_name
                        saved_path.write_bytes(file_bytes)

                        pages = extract_pdf_pages(saved_path)

                        file_chunks = [
                            {
                                "text": page["text"],
                                "source": safe_name,
                                "page": page["page"],
                                "file_hash": file_hash,
                            }
                            for page in pages
                            if page["text"].strip()
                        ]

                        if file_chunks:
                            all_chunks.extend(file_chunks)
                            new_files.append(safe_name)

                    # Index only new documents.
                    if all_chunks:

                        count = index_documents(all_chunks)

                        st.session_state.indexed_files = list(
                            dict.fromkeys(
                                st.session_state.indexed_files + new_files
                            )
                        )

                        st.success(
                            f"Successfully indexed {count} chunks."
                        )

                    # Display duplicate warnings.
                    if duplicate_files:

                        st.warning(
                            "Already indexed. Skipped: "
                            + ", ".join(duplicate_files)
                        )

                    if not all_chunks and not duplicate_files:

                        st.warning(
                            "No extractable text was found in the PDFs."
                        )

            except Exception as exc:

                st.error(f"Document indexing failed: {exc}")

    # --------------------------------------------------
    # Indexed documents and removal
    # --------------------------------------------------

    st.divider()
    st.subheader("Indexed documents")

    if st.session_state.indexed_files:

        for name in list(st.session_state.indexed_files):

            col1, col2 = st.columns([3, 1])

            with col1:
                st.caption(f"📄 {name}")

            with col2:

                if st.button(
                    "Remove",
                    key=f"remove_{name}",
                    help=f"Remove {name} from the knowledge base",
                ):

                    try:

                        with st.spinner(f"Removing {name}..."):

                            # Delete indexed chunks from Qdrant.
                            delete_document(name)

                            # Delete uploaded PDF from local storage.
                            file_path = Path("data/uploads") / name

                            if file_path.exists():
                                file_path.unlink()

                            # Update session state.
                            st.session_state.indexed_files.remove(name)

                            st.session_state.selected_documents = [
                                doc
                                for doc in st.session_state.selected_documents
                                if doc != name
                            ]

                        st.success(f"{name} removed successfully.")
                        st.rerun()

                    except Exception as exc:

                        st.error(f"Could not remove document: {exc}")

    else:

        st.info("No documents indexed yet.")

    # --------------------------------------------------
    # Select documents for retrieval
    # --------------------------------------------------

    st.divider()
    st.subheader("Document retrieval")

    if st.session_state.indexed_files:
        selected_documents = st.multiselect(
            "Choose PDFs for your questions",
            options=st.session_state.indexed_files,
            key="selected_documents",
            placeholder="No selection — use normal AI chat",
            help=(
                "Select one or more PDFs to retrieve information from them. "
                "Leave empty to chat with Gemini without PDF context."
            ),
        )

        if selected_documents:
            st.caption(
                f"Retrieval enabled for {len(selected_documents)} document(s)."
            )
        else:
            st.caption("No documents selected. Gemini will answer normally.")
    else:
        st.session_state.selected_documents = []
        selected_documents = []
        st.caption("No indexed PDFs available. You can still use normal AI chat.")

    # --------------------------------------------------
    # Model configuration
    # --------------------------------------------------

    st.divider()
    st.subheader("Model configuration")

    st.caption(f"LLM: {settings.llm_model}")
    st.caption(f"TTS: {settings.gemini_tts_model}")
    st.caption(f"Voice: {settings.gemini_tts_voice}")

    st.divider()

    if st.button(
        "🗑️ Clear conversation",
        use_container_width=True,
    ):

        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------
# Display previous conversation
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("📚 Retrieved PDF sources"):

                    for source in sources:

                        st.markdown(
                            f"- **{source['source']}**, "
                            f"page {source['page']}"
                        )

            audio_bytes = message.get("audio")

            if audio_bytes:

                st.audio(
                    audio_bytes,
                    format="audio/wav",
                )


# --------------------------------------------------
# Chat input: Text + microphone
# --------------------------------------------------

chat_input = st.chat_input(
    "Message or record a voice question...",
    accept_audio=True,
    audio_sample_rate=16000,
    key="chat_input",
)


# --------------------------------------------------
# Process incoming message
# --------------------------------------------------

if chat_input is not None:

    user_question = ""

    # Text input
    if chat_input.text and chat_input.text.strip():

        user_question = chat_input.text.strip()

    # Voice input
    elif chat_input.audio is not None:

        audio_file = chat_input.audio

        try:

            with st.spinner("Transcribing your voice..."):

                user_question = transcribe_audio(
                    audio_file.getvalue(),
                    audio_file.type or "audio/wav",
                )

        except Exception as exc:

            st.error(f"Voice transcription failed: {exc}")
            st.stop()

    if user_question:

        # Save user message.
        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_question,
            }
        )

        # Prepare conversation history.
        history = [
            {
                "role": message["role"],
                "content": message["content"],
            }
            for message in st.session_state.messages[:-1]
        ]

        # Generate answer.
        try:

            with st.spinner("Thinking..."):

                result = answer_question(
                    question=user_question,
                    history=history,
                    selected_documents=selected_documents,
                )

            answer = result["answer"]
            sources = result.get("sources", [])

        except Exception as exc:

            st.error(f"Answer generation failed: {exc}")
            st.stop()

        # Generate speech automatically.
        audio_bytes = None
        tts_error = None

        try:

            with st.spinner("Generating voice response..."):

                audio_bytes = generate_speech(answer)

        except Exception as exc:

            tts_error = str(exc)

        # Save assistant message.
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "audio": audio_bytes,
                "tts_error": tts_error,
            }
        )

        st.rerun()
