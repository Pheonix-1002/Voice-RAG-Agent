
# Voice RAG Agent

A document-grounded question-answering application that lets users upload PDF documents, ask questions about their contents, and listen to AI-generated answers.

## Features

- PDF ingestion and text extraction using PyMuPDF
- Local semantic embeddings using Sentence Transformers
- Vector storage and similarity search using Qdrant
- Context-grounded answer generation using Google Gemini
- Text-to-speech using Gemini TTS
- Configurable Gemini voice selection
- Optional local speech recognition using faster-whisper
- Source references for retrieved document passages
- Streamlit web interface

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| PDF Processing | PyMuPDF |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | Qdrant |
| LLM | Gemini 3.5 Flash Lite |
| Text-to-Speech | Gemini 3.8 Flash Lite TTS |
| Speech Voice | Kore |
| Speech Recognition | faster-whisper (optional) |
| Language | Python |

## 1. Clone the Repository

```bash
git clone https://github.com/Pheonix-1002/Voice-RAG-Agent.git
cd Voice-RAG-Agent
```

## 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux / GitHub Codespaces**
```bash
source .venv/bin/activate
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 4. Configure Gemini API

The application uses the same Google AI Studio API key for both Gemini text generation and Gemini text-to-speech.

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_google_ai_studio_api_key

GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TTS_MODEL=gemini-3.8-flash-lite-tts
GEMINI_TTS_VOICE=Kore
```

Get an API key from:

https://aistudio.google.com/apikey

**Important:** Never commit your `.env` file or expose your API key.

## 5. Run the Application

```bash
streamlit run main.py
```

Open the local URL displayed in the terminal.

### Using the Application

1. Upload one or more PDF documents.
2. Click **Index documents** to extract, chunk, embed, and store document content.
3. Enter a question about the uploaded documents.
4. The application retrieves relevant passages from Qdrant.
5. Gemini generates an answer using the retrieved context.
6. View the source passages used for the answer.
7. Generate spoken audio using Gemini TTS.

## 6. Optional Speech Recognition

The project supports optional local speech recognition using faster-whisper.

Install it:

```bash
pip install faster-whisper
```

Add the following setting to `.env`:

```env
ENABLE_LOCAL_STT=true
WHISPER_MODEL=small
```

The selected Whisper model is downloaded when first required. Speech recognition runs locally.

## 7. Streamlit Community Cloud Deployment

The application can be deployed using Streamlit Community Cloud.

1. Push the project to GitHub.
2. Visit https://share.streamlit.io/
3. Select the Voice-RAG-Agent repository.
4. Choose the `main` branch.
5. Set the main file path to `main.py`.
6. Configure the application Secrets:

```toml
GEMINI_API_KEY = "your_google_ai_studio_api_key"
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_TTS_MODEL = "gemini-3.8-flash-lite-tts"
GEMINI_TTS_VOICE = "Kore"
```

7. Deploy the application.

Do not commit API keys or Streamlit secrets to GitHub.

## 8. Project Data and Storage

- Uploaded PDFs are stored under `data/uploads/`.
- Processed document data is stored under `data/processed/`.
- Local Qdrant storage is configured through `QDRANT_PATH`.
- API keys, uploaded documents, generated audio, and local database files should not be committed to Git.

**Deployment note:** Local application storage on Streamlit Community Cloud is not guaranteed to persist across restarts or redeployments. Uploaded files and vector indexes may need to be recreated. Persistent storage requires an external storage solution.

## 9. Repository Structure

```text
Voice-RAG-Agent/
│
├── main.py
├── config.py
├── requirements.txt
├── pyproject.toml
├── README.md
├── .gitignore
│
├── generation/
│   ├── llm.py
│   └── rag_pipeline.py
│
├── ingestion/
│   ├── chunker.py
│   └── pdf_loader.py
│
├── retrieval/
│   ├── embeddings.py
│   ├── indexer.py
│   ├── search.py
│   └── vector_store.py
│
├── voice/
│   ├── gemini_tts.py
│   └── stt.py
│
├── scripts/
│   ├── test_gemini_connection.py
│   ├── test_gemini_llm.py
│   └── test_gemini_tts.py
│
├── tests/
│   └── test_chunker.py
│
└── data/
    ├── processed/
    └── uploads/
```

## 10. Push Changes to GitHub

```bash
git status
git add -A
git commit -m "Update project documentation and Gemini configuration"
git push origin main
```

Review the staged changes before committing. Ensure `.env`, API keys, uploaded documents, and generated files are not included.
